package com.sm8650.openisp.pipeline;

import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.ColorSpace;
import android.graphics.Gainmap;
import android.media.ExifInterface;
import android.net.Uri;
import android.os.Build;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.ParcelFileDescriptor;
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
    private final AtomicInteger inFlight = new AtomicInteger(0);

    private long handle = 0L;
    private volatile boolean engineReady = false;
    private ByteBuffer reusableRgbaBuf = null;
    private int reusableRgbaCap = 0;
    private ByteBuffer reusableGmBuf = null;
    private int reusableGmCap = 0;

    public CaptureQueue(Context context, Listener listener) {
        this.appCtx = context.getApplicationContext();
        this.listener = listener;
        this.workerThread = new HandlerThread("OpenISP-Engine");
        this.workerThread.start();
        this.workerHandler = new Handler(this.workerThread.getLooper());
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
            if (listener != null) listener.onShotFailed("Engine not ready");
            return false;
        }
        int cur = inFlight.get();
        if (cur >= MAX_IN_FLIGHT) {
            if (listener != null) listener.onShotFailed("Queue full (" + cur + "/" + MAX_IN_FLIGHT + ")");
            return false;
        }
        int now = inFlight.incrementAndGet();
        if (listener != null) listener.onQueueChanged(now);
        workerHandler.post(() -> processJob(job));
        return true;
    }

    private void processJob(BurstJob job) {
        try {
            int needBytes = job.width * job.height * 4;
            if (reusableRgbaBuf == null || reusableRgbaCap < needBytes) {
                reusableRgbaBuf = ByteBuffer.allocateDirect(needBytes);
                reusableRgbaCap = needBytes;
            }
            reusableRgbaBuf.clear();

            int needGmBytes = (job.width / 2) * (job.height / 2);
            if (job.hdrHeadroomStops > 0.01f && (reusableGmBuf == null || reusableGmCap < needGmBytes)) {
                reusableGmBuf = ByteBuffer.allocateDirect(needGmBytes);
                reusableGmCap = needGmBytes;
            }
            if (reusableGmBuf != null) reusableGmBuf.clear();

            int[] outDims = new int[4];
            float[] outGmParams = new float[8];
            double[] outTimings = new double[10];

            long tJni0 = System.nanoTime();
            byte[] dngBytes = RawPipeNative.nativeProcessBurst(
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
                    job.saveDng,
                    job.dngTemplateBytes,
                    reusableRgbaBuf,
                    job.hdrHeadroomStops > 0.01f ? reusableGmBuf : null,
                    outDims,
                    outGmParams,
                    outTimings);
            double jniWallMs = (System.nanoTime() - tJni0) / 1e6;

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
                    && reusableGmBuf != null && gmRatioMax > 1.01f;

            String stamp = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US)
                    .format(new Date(job.captureTimeMs));
            String lensTag = "3".equals(job.cameraId) ? "UW_"
                    : ("1".equals(job.cameraId) ? "FRONT_" : "");
            String baseName = String.format(Locale.US, "OPENISP_%s_%s%.1fx%s",
                    stamp, lensTag, job.displayZoom, hasHdrGainmap ? "_HDR" : "_SDR");

            long tJpg0 = System.nanoTime();
            reusableRgbaBuf.position(0);
            reusableRgbaBuf.limit(sdrW * sdrH * 4);
            Bitmap bmp = Bitmap.createBitmap(
                    sdrW, sdrH, Bitmap.Config.ARGB_8888, false,
                    ColorSpace.get(ColorSpace.Named.DISPLAY_P3));
            bmp.copyPixelsFromBuffer(reusableRgbaBuf);

            Bitmap gmBmp = null;
            if (hasHdrGainmap) {
                reusableGmBuf.position(0);
                reusableGmBuf.limit(gmW * gmH);
                gmBmp = Bitmap.createBitmap(gmW, gmH, Bitmap.Config.ALPHA_8);
                gmBmp.copyPixelsFromBuffer(reusableGmBuf);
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

            boolean[] verifiedGm = new boolean[]{false};
            float[] verifiedRatioMax = new float[]{1.0f};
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

            String logMsg = String.format(
                    Locale.US,
                    "OPENISP_SHOT_DONE cam=%s slot=%d zoom=%.1fx isz=%s dz=%.2f rot=%d frames=%d iso=%.0f boost=%.2f n_eff=%.3f " +
                            "cl_alloc=%.1f upload=%.1f align=%.1f wiener=%.1f dl=%.1f " +
                            "s2_wall=%.1f s2_npu=%.1f s3_dev=%.1f engine_total=%.1f jni_wall=%.1f " +
                            "jpg_ms=%.1f dng_ms=%.1f out=%dx%d gm=%dx%d ratioMax=%.3f headroom=%.2fEV " +
                            "verified_gm=%s verified_rmax=%.3f jpg=%s dng=%s",
                    job.cameraId, job.profileSlot, job.displayZoom, job.iszActive, job.digitalCropZoom, job.orientationDeg, job.frameBuffers.length, job.iso, job.postRawBoost, outTimings[9],
                    outTimings[0], outTimings[1], outTimings[2], outTimings[3], outTimings[4],
                    outTimings[5], outTimings[6], outTimings[7], outTimings[8], jniWallMs,
                    jpgMs, dngMs, sdrW, sdrH, gmW, gmH, gmRatioMax, gmHeadroomStops,
                    verifiedGm[0], verifiedRatioMax[0], jpgName, dngName);
            Log.i(TAG, logMsg);

            String uiSummary = String.format(
                    Locale.US,
                    "Saved %s (%.2fs | %s%.2fEV)",
                    jpgName, outTimings[8] / 1000.0,
                    hasHdrGainmap ? "HDR " : "SDR ", gmHeadroomStops);
            if (listener != null) listener.onShotCompleted(uiSummary, savedUriHolder[0], thumb);
        } catch (Throwable t) {
            Log.e(TAG, "Burst processing failed", t);
            if (listener != null) listener.onShotFailed(t.getMessage());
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
            Bitmap cropped = Bitmap.createBitmap(src, x, y, side, side);
            Bitmap scaled = Bitmap.createScaledBitmap(cropped, sizePx, sizePx, true);
            if (scaled != cropped) cropped.recycle();
            return scaled;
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
            try (OutputStream os = cr.openOutputStream(uri)) {
                if (os == null) throw new IOException("Null output stream for " + uri);
                if (!bmp.compress(Bitmap.CompressFormat.JPEG, 95, os)) {
                    throw new IOException("Bitmap.compress JPEG failed");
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
                try (InputStream is = cr.openInputStream(uri)) {
                    if (is != null) {
                        BitmapFactory.Options opts = new BitmapFactory.Options();
                        opts.inSampleSize = 4;
                        Bitmap check = BitmapFactory.decodeStream(is, null, opts);
                        if (check != null) {
                            outVerifiedGm[0] = check.hasGainmap();
                            if (check.hasGainmap() && check.getGainmap() != null) {
                                float[] rm = check.getGainmap().getRatioMax();
                                if (rm != null && rm.length >= 1) outVerifiedRmax[0] = rm[0];
                            }
                            check.recycle();
                        }
                    }
                } catch (Exception e) {
                    Log.w(TAG, "Gainmap decode verify failed: " + e.getMessage());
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
            reusableRgbaBuf = null;
            reusableRgbaCap = 0;
            reusableGmBuf = null;
            reusableGmCap = 0;
        });
        workerThread.quitSafely();
        try {
            workerThread.join(2000);
        } catch (InterruptedException ignored) {}
    }
}
