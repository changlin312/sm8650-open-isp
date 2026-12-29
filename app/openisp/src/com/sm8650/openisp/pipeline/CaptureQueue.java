package com.sm8650.openisp.pipeline;

import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.Context;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.ColorSpace;
import android.graphics.Gainmap;
import android.graphics.Paint;
import android.graphics.Rect;
import android.media.ExifInterface;
import android.net.Uri;
import android.os.Build;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.ParcelFileDescriptor;
import android.os.Process;
import android.provider.MediaStore;
import android.util.Log;

import com.sm8650.openisp.jni.RawPipeNative;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicInteger;

public final class CaptureQueue {
    private static final String TAG = "OpenISP";
    public static final int MAX_IN_FLIGHT = 2;
    private static final String DCIM_SUBDIR = "DCIM/SM8650OpenISP";

    public interface Listener {
        void onEngineReady(String selfTestReport);
        void onEngineError(String message);
        void onQueueChanged(int inFlight);
        void onShotCompleted(String summary, Uri photoUri, Bitmap thumbnail);
        void onShotFailed(String error);
    }

    private final Context appCtx;
    private final Listener listener;
    private final HandlerThread workerThread;
    private final Handler workerHandler;
    private final HandlerThread ioThread;
    private final Handler ioHandler;
    private final AtomicInteger inFlight = new AtomicInteger(0);

    private long handle = 0L;
    private volatile boolean engineReady = false;
    private volatile boolean gainmapVerifiedOnce = false;
    private volatile int jpegQuality = 92;  // P2: sweet-spot Ultra HDR JPEG quality (configurable for A/B)

    // 2-slot ping-pong output buffers so OpenISP-Engine overlaps with OpenISP-IO JPEG/DNG save
    private final Object[] slotLocks = new Object[]{new Object(), new Object()};
    private final ByteBuffer[] reusableRgbaBufs = new ByteBuffer[2];
    private final int[] reusableRgbaCaps = new int[2];
    private final ByteBuffer[] reusableGmBufs = new ByteBuffer[2];
    private final int[] reusableGmCaps = new int[2];
    private int nextSlot = 0;

    public CaptureQueue(Context context, Listener listener) {
        this.appCtx = context.getApplicationContext();
        this.listener = listener;
        // LESS_FAVORABLE (+1) keeps compute on A720 perf cores while always yielding to UI (-4) & Camera2 (-1)
        this.workerThread = new HandlerThread("OpenISP-Engine", Process.THREAD_PRIORITY_LESS_FAVORABLE);
        this.workerThread.start();
        this.workerHandler = new Handler(this.workerThread.getLooper());

        // LESS_FAVORABLE (+1) keeps JPEG/UltraHDR encode on A720 perf cores instead of LITTLE A520 background cgroup
        this.ioThread = new HandlerThread("OpenISP-IO", Process.THREAD_PRIORITY_LESS_FAVORABLE);
        this.ioThread.start();
        this.ioHandler = new Handler(this.ioThread.getLooper());
    }

    public void initAsync(boolean runSelfTest) {
        workerHandler.post(() -> {
            if (handle != 0L) {
                if (runSelfTest) {
                    String report = RawPipeNative.nativeSelfTest(handle);
                    Log.i(TAG, "DAY0_REPORT: " + report);
                    if (listener != null) listener.onEngineReady(report);
                }
                return;
            }
            try {
                File modelFile = AssetExtractor.extractModelAsset(appCtx, AssetExtractor.MODEL_NAME);
                File modelIszFile = AssetExtractor.extractModelAsset(appCtx, AssetExtractor.MODEL_ISZ_NAME);
                File profFile = AssetExtractor.extractModelAsset(appCtx, AssetExtractor.NOISE_PROFILE_NAME);
                File profIszFile = AssetExtractor.extractModelAsset(appCtx, AssetExtractor.NOISE_PROFILE_ISZ_NAME);
                File profUwFile = AssetExtractor.extractModelAsset(appCtx, AssetExtractor.NOISE_PROFILE_UW_NAME);
                String nativeLibDir = appCtx.getApplicationInfo().nativeLibraryDir;
                Log.i(TAG, "Initializing persistent engine: nativeLibDir=" + nativeLibDir);
                handle = RawPipeNative.nativeCreate(
                        nativeLibDir,
                        modelFile.getAbsolutePath(),
                        modelIszFile.getAbsolutePath(),
                        profFile.getAbsolutePath(),
                        profIszFile.getAbsolutePath(),
                        profUwFile.getAbsolutePath(),
                        true,
                        true);
                String report = RawPipeNative.nativeSelfTest(handle);
                Log.i(TAG, "DAY0_REPORT: " + report);
                engineReady = true;
                if (listener != null) listener.onEngineReady(report);
            } catch (Throwable t) {
                Log.e(TAG, "Engine init failed", t);
                if (listener != null) {
                    listener.onEngineError(t.getClass().getSimpleName() + ": " + t.getMessage());
                }
            }
        });
    }

    public void setJpegQuality(int q) {
        int newQ = Math.max(70, Math.min(100, q));
        if (newQ != this.jpegQuality) {
            this.jpegQuality = newQ;
            this.gainmapVerifiedOnce = false;
        }
    }

    public int getJpegQuality() {
        return jpegQuality;
    }

    public boolean isEngineReady() {
        return engineReady;
    }

    public int getInFlight() {
        return inFlight.get();
    }

    public boolean canAccept() {
        return engineReady && inFlight.get() < MAX_IN_FLIGHT;
    }

    public boolean enqueue(BurstJob job) {
        if (!engineReady || handle == 0L) {
            if (job != null && job.onReleaseFrameBuffers != null) {
                job.onReleaseFrameBuffers.run();
            }
            if (listener != null) listener.onShotFailed("Engine not ready");
            return false;
        }
        int cur = inFlight.get();
        if (cur >= MAX_IN_FLIGHT) {
            if (job != null && job.onReleaseFrameBuffers != null) {
                job.onReleaseFrameBuffers.run();
            }
            if (listener != null) listener.onShotFailed("Queue full (" + cur + "/" + MAX_IN_FLIGHT + ")");
            return false;
        }
        int now = inFlight.incrementAndGet();
        if (listener != null) listener.onQueueChanged(now);
        workerHandler.post(() -> processJob(job));
        return true;
    }

    private final boolean useNativeUhdr = RawPipeNative.nativeIsUhdrEncoderAvailable();
    private final ByteBuffer thumbScratchBuf = ByteBuffer.allocateDirect(192 * 192 * 4);
    private final java.util.concurrent.ConcurrentHashMap<String, float[]> lensInfoCache =
            new java.util.concurrent.ConcurrentHashMap<>();

    private float[] getLensOpticalInfo(String cameraId) {
        String key = (cameraId != null) ? cameraId : "0";
        float[] cached = lensInfoCache.get(key);
        if (cached != null) return cached;
        float[] info = new float[]{0f, 0f}; // [focalLengthMm, fNumber]
        try {
            CameraManager cm = (CameraManager) appCtx.getSystemService(Context.CAMERA_SERVICE);
            if (cm != null) {
                CameraCharacteristics cc = cm.getCameraCharacteristics(key);
                float[] fl = cc.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS);
                float[] ap = cc.get(CameraCharacteristics.LENS_INFO_AVAILABLE_APERTURES);
                if (fl != null && fl.length > 0) info[0] = fl[0];
                if (ap != null && ap.length > 0) info[1] = ap[0];
            }
        } catch (Exception ignored) {}
        lensInfoCache.put(key, info);
        return info;
    }

    private void processJob(BurstJob job) {
        final int slot = nextSlot;
        nextSlot = (nextSlot + 1) & 1;
        boolean handedToIo = false;
        final java.util.concurrent.atomic.AtomicBoolean framesReleased =
                new java.util.concurrent.atomic.AtomicBoolean(false);
        Runnable releaseFramesOnce = () -> {
            if (job.onReleaseFrameBuffers != null && framesReleased.compareAndSet(false, true)) {
                job.onReleaseFrameBuffers.run();
            }
        };
        try {
            final ByteBuffer rgbaBuf;
            final ByteBuffer gmBuf;
            final int[] outDims = new int[5];
            final float[] outGmParams = new float[8];
            final double[] outTimings = new double[10];
            final byte[] dngBytes;
            final double jniWallMs;

            synchronized (slotLocks[slot]) {
                boolean useMfsr15 = job.mfsr15x && job.frameBuffers != null && job.frameBuffers.length >= 2;
                int maxOutW = useMfsr15 ? ((job.width * 3) / 2) : job.width;
                int maxOutH = useMfsr15 ? ((job.height * 3) / 2) : job.height;
                int needBytes = useNativeUhdr
                        ? (maxOutW * maxOutH * 3 / 2)
                        : (maxOutW * maxOutH * 4);
                if (reusableRgbaBufs[slot] == null || reusableRgbaCaps[slot] < needBytes) {
                    reusableRgbaBufs[slot] = ByteBuffer.allocateDirect(needBytes);
                    reusableRgbaCaps[slot] = needBytes;
                }
                rgbaBuf = reusableRgbaBufs[slot];
                rgbaBuf.clear();

                int needGmBytes = useNativeUhdr
                        ? ((maxOutW / 4) * (maxOutH / 4))
                        : ((maxOutW / 2) * (maxOutH / 2));
                if (job.hdrHeadroomStops > 0.01f &&
                        (reusableGmBufs[slot] == null || reusableGmCaps[slot] < needGmBytes)) {
                    reusableGmBufs[slot] = ByteBuffer.allocateDirect(needGmBytes);
                    reusableGmCaps[slot] = needGmBytes;
                }
                gmBuf = (job.hdrHeadroomStops > 0.01f) ? reusableGmBufs[slot] : null;
                if (gmBuf != null) gmBuf.clear();

                long tJni0 = System.nanoTime();
                try {
                    dngBytes = RawPipeNative.nativeProcessBurst(
                            handle,
                            job.frameBuffers,
                            job.width,
                            job.height,
                            job.rowStridesBytes,
                            job.blackLevels,
                            job.whiteLevel,
                            job.noiseProfiles,
                            job.cfaId,
                            job.iso,
                            job.zoomRatio,
                            job.iszActive,
                            job.profileSlot,
                            job.digitalCropZoom,
                            job.asShotNeutral,
                            job.colorMatrix1,
                            job.colorMatrix2,
                            job.colorCorrectionTransform,
                            job.lscMapBuf,
                            job.lscW,
                            job.lscH,
                            job.orientationDeg,
                            job.alphaShadow,
                            job.alphaHighlight,
                            job.hdrHeadroomStops,
                            job.postRawBoost,
                            job.wbMode,
                            job.wbStrength,
                            job.vibrance,
                            job.exposurePolicy,
                            job.roiType,
                            job.roiRect,
                            job.sceneBv,
                            job.saveDng,
                            job.mfsr15x,
                            useNativeUhdr,
                            job.dngTemplateBytes,
                            rgbaBuf,
                            gmBuf,
                            outDims,
                            outGmParams,
                            outTimings);
                } finally {
                    // Return RAW DirectByteBuffers to Camera2Controller pool immediately
                    releaseFramesOnce.run();
                }
                jniWallMs = (System.nanoTime() - tJni0) / 1e6;
            }

            handedToIo = true;
            ioHandler.post(() -> encodeAndSaveOnIo(
                    slot, job, rgbaBuf, gmBuf, dngBytes, outDims, outGmParams, outTimings, jniWallMs));
        } catch (Throwable t) {
            Log.e(TAG, "Burst processing failed", t);
            if (job.liveCoverCallback != null) {
                job.liveCoverCallback.onCoverFailed(t.getMessage());
            } else if (listener != null) {
                listener.onShotFailed(t.getMessage());
            }
        } finally {
            releaseFramesOnce.run();
            if (!handedToIo) {
                int rem = inFlight.decrementAndGet();
                if (listener != null) listener.onQueueChanged(rem);
            }
        }
    }

    private void encodeAndSaveOnIo(
            int slot,
            BurstJob job,
            ByteBuffer rgbaBuf,
            ByteBuffer gmBuf,
            byte[] dngBytes,
            int[] outDims,
            float[] outGmParams,
            double[] outTimings,
            double jniWallMs) {
        try {
            int sdrW = outDims[0];
            int sdrH = outDims[1];
            int gmW = Math.round(outGmParams[0]);
            int gmH = Math.round(outGmParams[1]);
            float gmRatioMin = outGmParams[2];
            float gmRatioMax = outGmParams[3];
            float gmGamma = outGmParams[4];
            float gmEpsSdr = outGmParams[5];
            float gmEpsHdr = outGmParams[6];
            float gmHeadroomStops = outGmParams[7];
            boolean hasHdrGainmap = Build.VERSION.SDK_INT >= 34 && gmW > 0 && gmH > 0
                    && gmBuf != null && gmRatioMax > 1.01f;

            String stamp = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US)
                    .format(new Date(job.captureTimeMs));
            String lensTag = "3".equals(job.cameraId) ? "UW_"
                    : ("1".equals(job.cameraId) ? "FRONT_" : "");
            String baseName = String.format(Locale.US, "OPENISP_%s_%s%.1fx%s",
                    stamp, lensTag, job.displayZoom, hasHdrGainmap ? "_HDR" : "_SDR");

            long tJpg0 = System.nanoTime();
            boolean isYuv420 = outDims.length >= 5 && outDims[4] != 0;
            String exifDt = new SimpleDateFormat("yyyy:MM:dd HH:mm:ss", Locale.US)
                    .format(new Date(job.captureTimeMs));

            // Fast S2 native path: parallel 2-thread libjpeg-turbo NEON + libultrahdr ISO 21496-1 + EXIF
            // Zero 108MB Bitmap alloc, zero 108MB copyPixelsFromBuffer, zero 27MP CPU thumbnail downscale!
            if (useNativeUhdr) {
                byte[] encodedJpeg;
                Bitmap thumb;
                float[] lensInfo = getLensOpticalInfo(job.cameraId);
                float focalMm = lensInfo[0];
                float fNum = lensInfo[1];
                int base35 = "3".equals(job.cameraId) ? 15 : ("1".equals(job.cameraId) ? 25 : 23);
                int focal35 = Math.max(base35, Math.round(base35 * Math.max(1.0f, job.displayZoom)));
                String lensModel = (fNum > 0.1f)
                        ? String.format(Locale.US, "SM8650 OpenISP %dmm f/%.1f", focal35, fNum)
                        : String.format(Locale.US, "SM8650 OpenISP %dmm", focal35);
                synchronized (slotLocks[slot]) {
                    thumbScratchBuf.clear();
                    encodedJpeg = RawPipeNative.nativeEncodeUhdrJpeg(
                            rgbaBuf,
                            isYuv420,
                            sdrW,
                            sdrH,
                            jpegQuality,
                            hasHdrGainmap ? gmBuf : null,
                            hasHdrGainmap ? gmW : 0,
                            hasHdrGainmap ? gmH : 0,
                            outGmParams,
                            Build.MANUFACTURER,
                            Build.MODEL + " (SM8650 OpenISP)",
                            Math.round(job.iso),
                            job.exposureNs,
                            exifDt,
                            focalMm,
                            fNum,
                            focal35,
                            lensModel,
                            thumbScratchBuf,
                            192);
                    thumbScratchBuf.position(0);
                    thumbScratchBuf.limit(192 * 192 * 4);
                    thumb = Bitmap.createBitmap(192, 192, Bitmap.Config.ARGB_8888);
                    thumb.copyPixelsFromBuffer(thumbScratchBuf);
                }
                if (encodedJpeg == null || encodedJpeg.length < 4) {
                    thumb.recycle();
                    throw new IOException("Native libultrahdr JPEG encode returned empty");
                }

                if (job.liveCoverCallback != null) {
                    double jpgMs = (System.nanoTime() - tJpg0) / 1e6;
                    String liveBase = String.format(Locale.US, "OPENISP_LIVE_%s_%s%.1fx%s",
                            stamp, lensTag, job.displayZoom, hasHdrGainmap ? "_HDR" : "_SDR");
                    String summary = String.format(Locale.US,
                            "%.2fs | %s%.2fEV | jpg=%.0fms",
                            outTimings[8] / 1000.0, hasHdrGainmap ? "HDR " : "SDR ", gmHeadroomStops, jpgMs);
                    Log.i(TAG, "OPENISP_LIVE_COVER_DONE " + liveBase + " bytes=" + encodedJpeg.length
                            + " gm=" + gmW + "x" + gmH + " yuv=" + isYuv420 + " " + summary);
                    job.liveCoverCallback.onCoverReady(encodedJpeg, hasHdrGainmap, liveBase, thumb, summary);
                    return;
                }

                boolean[] verifiedGm = new boolean[]{false};
                float[] verifiedRatioMax = new float[]{-1.0f};
                Uri[] savedUriHolder = new Uri[1];
                String jpgName = saveJpegBytesToMediaStore(
                        baseName + ".jpg", encodedJpeg, hasHdrGainmap, verifiedGm, verifiedRatioMax, savedUriHolder);
                double jpgMs = (System.nanoTime() - tJpg0) / 1e6;

                String dngName = "none";
                double dngMs = 0.0;
                if (dngBytes != null && dngBytes.length > 0) {
                    long tDng0 = System.nanoTime();
                    dngName = saveDngToMediaStore(baseName + ".dng", dngBytes);
                    dngMs = (System.nanoTime() - tDng0) / 1e6;
                }

                String verifiedRmaxStr = (verifiedRatioMax[0] >= 0.0f)
                        ? String.format(Locale.US, "%.3f", verifiedRatioMax[0]) : "cached";
                String logMsg = String.format(
                        Locale.US,
                        "OPENISP_SHOT_DONE cam=%s slot=%d zoom=%.1fx isz=%s dz=%.2f rot=%d frames=%d iso=%.0f boost=%.2f n_eff=%.3f " +
                                "cl_alloc=%.1f upload=%.1f align=%.1f wiener=%.1f dl=%.1f " +
                                "s2_wall=%.1f s2_npu=%.1f s3_dev=%.1f engine_total=%.1f jni_wall=%.1f " +
                                "jpg_ms=%.1f jpg_q=%d yuv=%s dng_ms=%.1f out=%dx%d gm=%dx%d ratioMax=%.3f headroom=%.2fEV " +
                                "verified_gm=%s verified_rmax=%s jpg=%s dng=%s",
                        job.cameraId, job.profileSlot, job.displayZoom, job.iszActive, job.digitalCropZoom, job.orientationDeg, job.frameBuffers.length, job.iso, job.postRawBoost, outTimings[9],
                        outTimings[0], outTimings[1], outTimings[2], outTimings[3], outTimings[4],
                        outTimings[5], outTimings[6], outTimings[7], outTimings[8], jniWallMs,
                        jpgMs, jpegQuality, isYuv420, dngMs, sdrW, sdrH, gmW, gmH, gmRatioMax, gmHeadroomStops,
                        verifiedGm[0], verifiedRmaxStr, jpgName, dngName);
                Log.i(TAG, logMsg);
                if (listener != null) {
                    String uiSummary = String.format(
                            Locale.US,
                            "Saved %s%s (%.2fs, jpg=%.0fms | %s%.2fEV)",
                            jpgName,
                            dngBytes != null ? " + DNG" : "",
                            outTimings[8] / 1000.0,
                            jpgMs,
                            hasHdrGainmap ? "HDR " : "SDR ",
                            gmHeadroomStops);
                    listener.onShotCompleted(uiSummary, savedUriHolder[0], thumb);
                }
                return;
            }

            Bitmap bmp;
            Bitmap gmBmp = null;
            synchronized (slotLocks[slot]) {
                rgbaBuf.position(0);
                rgbaBuf.limit(sdrW * sdrH * 4);
                bmp = Bitmap.createBitmap(
                        sdrW, sdrH, Bitmap.Config.ARGB_8888, false,
                        ColorSpace.get(ColorSpace.Named.DISPLAY_P3));
                bmp.copyPixelsFromBuffer(rgbaBuf);

                if (hasHdrGainmap) {
                    gmBuf.position(0);
                    gmBuf.limit(gmW * gmH);
                    gmBmp = Bitmap.createBitmap(gmW, gmH, Bitmap.Config.ALPHA_8);
                    gmBmp.copyPixelsFromBuffer(gmBuf);
                }
            }

            if (hasHdrGainmap && gmBmp != null) {
                Gainmap gm = new Gainmap(gmBmp);
                gm.setRatioMin(gmRatioMin, gmRatioMin, gmRatioMin);
                gm.setRatioMax(gmRatioMax, gmRatioMax, gmRatioMax);
                gm.setGamma(gmGamma, gmGamma, gmGamma);
                gm.setEpsilonSdr(gmEpsSdr, gmEpsSdr, gmEpsSdr);
                gm.setEpsilonHdr(gmEpsHdr, gmEpsHdr, gmEpsHdr);
                gm.setMinDisplayRatioForHdrTransition(1.0f);
                gm.setDisplayRatioForFullHdr(gmRatioMax);
                bmp.setGainmap(gm);
            }

            if (job.liveCoverCallback != null) {
                java.io.ByteArrayOutputStream baos = new java.io.ByteArrayOutputStream(4 * 1024 * 1024);
                if (!bmp.compress(Bitmap.CompressFormat.JPEG, jpegQuality, baos)) {
                    bmp.recycle();
                    if (gmBmp != null) gmBmp.recycle();
                    throw new IOException("Bitmap.compress JPEG failed for Live Photo cover");
                }
                byte[] jpegBytes = baos.toByteArray();
                Bitmap thumb = makeSquareThumbnail(bmp, 192);
                bmp.recycle();
                if (gmBmp != null) gmBmp.recycle();
                double jpgMs = (System.nanoTime() - tJpg0) / 1e6;

                String liveBase = String.format(Locale.US, "OPENISP_LIVE_%s_%s%.1fx%s",
                        stamp, lensTag, job.displayZoom, hasHdrGainmap ? "_HDR" : "_SDR");
                String summary = String.format(Locale.US,
                        "%.2fs | %s%.2fEV | jpg=%.0fms",
                        outTimings[8] / 1000.0, hasHdrGainmap ? "HDR " : "SDR ", gmHeadroomStops, jpgMs);
                Log.i(TAG, "OPENISP_LIVE_COVER_DONE " + liveBase + " bytes=" + jpegBytes.length
                        + " gm=" + gmW + "x" + gmH + " " + summary);
                job.liveCoverCallback.onCoverReady(jpegBytes, hasHdrGainmap, liveBase, thumb, summary);
                return;
            }

            boolean[] verifiedGm = new boolean[]{false};
            float[] verifiedRatioMax = new float[]{-1.0f};
            Uri[] savedUriHolder = new Uri[1];
            String jpgName = saveJpegToMediaStore(
                    baseName + ".jpg", bmp, hasHdrGainmap, job, verifiedGm, verifiedRatioMax, savedUriHolder);
            Bitmap thumb = makeSquareThumbnail(bmp, 192);
            bmp.recycle();
            if (gmBmp != null) gmBmp.recycle();
            double jpgMs = (System.nanoTime() - tJpg0) / 1e6;

            String dngName = "none";
            double dngMs = 0.0;
            if (dngBytes != null && dngBytes.length > 0) {
                long tDng0 = System.nanoTime();
                dngName = saveDngToMediaStore(baseName + ".dng", dngBytes);
                dngMs = (System.nanoTime() - tDng0) / 1e6;
            }

            String verifiedRmaxStr = (verifiedRatioMax[0] >= 0.0f)
                    ? String.format(Locale.US, "%.3f", verifiedRatioMax[0]) : "cached";
            String logMsg = String.format(
                    Locale.US,
                    "OPENISP_SHOT_DONE cam=%s slot=%d zoom=%.1fx isz=%s dz=%.2f rot=%d frames=%d iso=%.0f boost=%.2f n_eff=%.3f " +
                            "cl_alloc=%.1f upload=%.1f align=%.1f wiener=%.1f dl=%.1f " +
                            "s2_wall=%.1f s2_npu=%.1f s3_dev=%.1f engine_total=%.1f jni_wall=%.1f " +
                            "jpg_ms=%.1f jpg_q=%d dng_ms=%.1f out=%dx%d gm=%dx%d ratioMax=%.3f headroom=%.2fEV " +
                            "verified_gm=%s verified_rmax=%s jpg=%s dng=%s",
                    job.cameraId, job.profileSlot, job.displayZoom, job.iszActive, job.digitalCropZoom, job.orientationDeg, job.frameBuffers.length, job.iso, job.postRawBoost, outTimings[9],
                    outTimings[0], outTimings[1], outTimings[2], outTimings[3], outTimings[4],
                    outTimings[5], outTimings[6], outTimings[7], outTimings[8], jniWallMs,
                    jpgMs, jpegQuality, dngMs, sdrW, sdrH, gmW, gmH, gmRatioMax, gmHeadroomStops,
                    verifiedGm[0], verifiedRmaxStr, jpgName, dngName);
            Log.i(TAG, logMsg);

            String uiSummary = String.format(
                    Locale.US,
                    "Saved %s (%.2fs | %s%.2fEV)",
                    jpgName, outTimings[8] / 1000.0,
                    hasHdrGainmap ? "HDR " : "SDR ", gmHeadroomStops);
            if (listener != null) listener.onShotCompleted(uiSummary, savedUriHolder[0], thumb);
        } catch (Throwable t) {
            Log.e(TAG, "Burst IO save failed", t);
            if (job.liveCoverCallback != null) {
                job.liveCoverCallback.onCoverFailed(t.getMessage());
            } else if (listener != null) {
                listener.onShotFailed(t.getMessage());
            }
        } finally {
            int rem = inFlight.decrementAndGet();
            if (listener != null) listener.onQueueChanged(rem);
        }
    }

    private static Bitmap makeSquareThumbnail(Bitmap src, int sizePx) {
        try {
            int w = src.getWidth();
            int h = src.getHeight();
            int side = Math.min(w, h);
            int x = (w - side) / 2;
            int y = (h - side) / 2;
            Bitmap thumb = Bitmap.createBitmap(sizePx, sizePx, Bitmap.Config.ARGB_8888);
            Canvas canvas = new Canvas(thumb);
            Paint paint = new Paint(Paint.FILTER_BITMAP_FLAG);
            canvas.drawBitmap(src, new Rect(x, y, x + side, y + side), new Rect(0, 0, sizePx, sizePx), paint);
            return thumb;
        } catch (Throwable t) {
            Log.w(TAG, "Thumbnail generation failed: " + t.getMessage());
            return null;
        }
    }

    private String saveJpegToMediaStore(
            String displayName,
            Bitmap bmp,
            boolean hasGainmap,
            BurstJob job,
            boolean[] outVerifiedGm,
            float[] outVerifiedRmax,
            Uri[] outUri) throws IOException {
        ContentResolver cr = appCtx.getContentResolver();
        ContentValues cv = new ContentValues();
        cv.put(MediaStore.Images.Media.DISPLAY_NAME, displayName);
        cv.put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg");
        cv.put(MediaStore.Images.Media.RELATIVE_PATH, DCIM_SUBDIR);
        cv.put(MediaStore.Images.Media.DATE_TAKEN, job.captureTimeMs);
        cv.put(MediaStore.Images.Media.IS_PENDING, 1);

        Uri uri = cr.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cv);
        if (uri == null) throw new IOException("MediaStore insert failed for " + displayName);
        try {
            try (OutputStream rawOs = cr.openOutputStream(uri)) {
                if (rawOs == null) throw new IOException("Null output stream for " + uri);
                try (java.io.BufferedOutputStream bos = new java.io.BufferedOutputStream(rawOs, 256 * 1024)) {
                    if (!bmp.compress(Bitmap.CompressFormat.JPEG, jpegQuality, bos)) {
                        throw new IOException("Bitmap.compress JPEG failed");
                    }
                    bos.flush();
                }
            }
            // CRITICAL: Do NOT call ExifInterface.saveAttributes() on Ultra HDR JPEGs!
            // Rewriting APP1 shifts MPF byte offsets pointing to the secondary Gain Map image.
            if (!hasGainmap) {
                try (ParcelFileDescriptor pfd = cr.openFileDescriptor(uri, "rw")) {
                    if (pfd != null) {
                        ExifInterface exif = new ExifInterface(pfd.getFileDescriptor());
                        exif.setAttribute(ExifInterface.TAG_MAKE, Build.MANUFACTURER);
                        exif.setAttribute(ExifInterface.TAG_MODEL, Build.MODEL + " (SM8650 OpenISP)");
                        exif.setAttribute(ExifInterface.TAG_ISO_SPEED_RATINGS,
                                String.valueOf(Math.round(job.iso)));
                        if (job.exposureNs > 0) {
                            exif.setAttribute(ExifInterface.TAG_EXPOSURE_TIME,
                                    String.format(Locale.US, "%.6f", job.exposureNs / 1e9));
                        }
                        String dt = new SimpleDateFormat("yyyy:MM:dd HH:mm:ss", Locale.US)
                                .format(new Date(job.captureTimeMs));
                        exif.setAttribute(ExifInterface.TAG_DATETIME_ORIGINAL, dt);
                        exif.setAttribute(ExifInterface.TAG_ORIENTATION,
                                String.valueOf(ExifInterface.ORIENTATION_NORMAL));
                        exif.saveAttributes();
                    }
                } catch (Exception e) {
                    Log.w(TAG, "EXIF write skipped: " + e.getMessage());
                }
            }

            ContentValues pub = new ContentValues();
            pub.put(MediaStore.Images.Media.IS_PENDING, 0);
            cr.update(uri, pub, null, null);

            if (hasGainmap && Build.VERSION.SDK_INT >= 34) {
                if (!gainmapVerifiedOnce) {
                    try (InputStream is = cr.openInputStream(uri)) {
                        if (is != null) {
                            BitmapFactory.Options opts = new BitmapFactory.Options();
                            opts.inSampleSize = 8;
                            Bitmap check = BitmapFactory.decodeStream(is, null, opts);
                            if (check != null) {
                                outVerifiedGm[0] = check.hasGainmap();
                                if (check.hasGainmap() && check.getGainmap() != null) {
                                    float[] rm = check.getGainmap().getRatioMax();
                                    if (rm != null && rm.length >= 1) outVerifiedRmax[0] = rm[0];
                                    gainmapVerifiedOnce = true;
                                }
                                check.recycle();
                            }
                        }
                    } catch (Exception e) {
                        Log.w(TAG, "Gainmap decode verify failed: " + e.getMessage());
                    }
                } else {
                    outVerifiedGm[0] = true;
                }
            }
            if (outUri != null && outUri.length > 0) outUri[0] = uri;
            return displayName;
        } catch (IOException e) {
            cr.delete(uri, null, null);
            throw e;
        }
    }

    private String saveJpegBytesToMediaStore(
            String displayName,
            byte[] jpegBytes,
            boolean hasGainmap,
            boolean[] outVerifiedGm,
            float[] outVerifiedRmax,
            Uri[] outUri) throws IOException {
        ContentResolver cr = appCtx.getContentResolver();
        ContentValues cv = new ContentValues();
        cv.put(MediaStore.Images.Media.DISPLAY_NAME, displayName);
        cv.put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg");
        cv.put(MediaStore.Images.Media.RELATIVE_PATH, DCIM_SUBDIR);
        cv.put(MediaStore.Images.Media.DATE_TAKEN, System.currentTimeMillis());
        cv.put(MediaStore.Images.Media.IS_PENDING, 1);

        Uri uri = cr.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cv);
        if (uri == null) throw new IOException("MediaStore insert failed for " + displayName);
        try {
            try (OutputStream rawOs = cr.openOutputStream(uri)) {
                if (rawOs == null) throw new IOException("Null output stream for " + uri);
                try (java.io.BufferedOutputStream bos = new java.io.BufferedOutputStream(rawOs, 256 * 1024)) {
                    bos.write(jpegBytes);
                    bos.flush();
                }
            }
            ContentValues pub = new ContentValues();
            pub.put(MediaStore.Images.Media.IS_PENDING, 0);
            cr.update(uri, pub, null, null);

            if (hasGainmap && Build.VERSION.SDK_INT >= 34) {
                if (!gainmapVerifiedOnce) {
                    try (InputStream is = cr.openInputStream(uri)) {
                        if (is != null) {
                            BitmapFactory.Options opts = new BitmapFactory.Options();
                            opts.inSampleSize = 8;
                            Bitmap check = BitmapFactory.decodeStream(is, null, opts);
                            if (check != null) {
                                outVerifiedGm[0] = check.hasGainmap();
                                if (check.hasGainmap() && check.getGainmap() != null) {
                                    float[] rm = check.getGainmap().getRatioMax();
                                    if (rm != null && rm.length >= 1) outVerifiedRmax[0] = rm[0];
                                    gainmapVerifiedOnce = true;
                                }
                                check.recycle();
                            }
                        }
                    } catch (Exception e) {
                        Log.w(TAG, "Gainmap decode verify failed: " + e.getMessage());
                    }
                } else {
                    outVerifiedGm[0] = true;
                }
            }
            if (outUri != null && outUri.length > 0) outUri[0] = uri;
            return displayName;
        } catch (IOException e) {
            cr.delete(uri, null, null);
            throw e;
        }
    }

    private String saveDngToMediaStore(String displayName, byte[] dngBytes) throws IOException {
        ContentResolver cr = appCtx.getContentResolver();
        ContentValues cv = new ContentValues();
        cv.put(MediaStore.Images.Media.DISPLAY_NAME, displayName);
        cv.put(MediaStore.Images.Media.MIME_TYPE, "image/x-adobe-dng");
        cv.put(MediaStore.Images.Media.RELATIVE_PATH, DCIM_SUBDIR);
        cv.put(MediaStore.Images.Media.IS_PENDING, 1);

        Uri uri = cr.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cv);
        if (uri == null) throw new IOException("MediaStore insert failed for " + displayName);
        try {
            try (OutputStream os = cr.openOutputStream(uri)) {
                if (os == null) throw new IOException("Null output stream for " + uri);
                os.write(dngBytes);
                os.flush();
            }
            ContentValues pub = new ContentValues();
            pub.put(MediaStore.Images.Media.IS_PENDING, 0);
            cr.update(uri, pub, null, null);
            return displayName;
        } catch (IOException e) {
            cr.delete(uri, null, null);
            throw e;
        }
    }

    public void shutdown() {
        workerHandler.post(() -> {
            if (handle != 0L) {
                RawPipeNative.nativeDestroy(handle);
                handle = 0L;
            }
            engineReady = false;
            for (int s = 0; s < 2; s++) {
                synchronized (slotLocks[s]) {
                    reusableRgbaBufs[s] = null;
                    reusableRgbaCaps[s] = 0;
                    reusableGmBufs[s] = null;
                    reusableGmCaps[s] = 0;
                }
            }
        });
        workerThread.quitSafely();
        ioThread.quitSafely();
        try {
            workerThread.join(2000);
        } catch (InterruptedException ignored) {}
        try {
            ioThread.join(2000);
        } catch (InterruptedException ignored) {}
    }
}
