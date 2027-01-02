package com.sm8650.openisp.livephoto;

import android.Manifest;
import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.Context;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;
import android.hardware.camera2.TotalCaptureResult;
import android.hardware.camera2.params.BlackLevelPattern;
import android.hardware.camera2.params.ColorSpaceTransform;
import android.hardware.camera2.params.LensShadingMap;
import android.hardware.camera2.params.MeteringRectangle;
import android.hardware.camera2.params.OutputConfiguration;
import android.hardware.camera2.params.RggbChannelVector;
import android.hardware.camera2.params.SessionConfiguration;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.Image;
import android.media.ImageReader;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaFormat;
import android.media.MediaRecorder;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.Process;
import android.os.SystemClock;
import android.provider.MediaStore;
import android.util.Log;
import android.util.Pair;
import android.util.Range;
import android.util.Rational;
import android.util.Size;
import android.view.Gravity;
import android.view.Surface;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.view.View;
import android.widget.FrameLayout;

import com.sm8650.openisp.audio.StereoDeadChannelGuard;
import com.sm8650.openisp.camera.ExposureControlState;
import com.sm8650.openisp.jni.RawPipeNative;
import com.sm8650.openisp.pipeline.AssetExtractor;
import com.sm8650.openisp.pipeline.BurstJob;
import com.sm8650.openisp.pipeline.CaptureQueue;
import com.sm8650.openisp.rawvideo.RawColorScience;
import com.sm8650.openisp.settings.OpenIspSettings;

import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.Iterator;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executor;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Mode 3 Controller: 4:3 Open Gate RAW10 Live Photo (Android Motion Photo v2 + Ultra HDR).
 *
 * Architecture:
 *   - Continuous Cam 0 RAW10 (4000x3000 @ 30fps) + 640x480 YUV 3A stats stream.
 *   - LiveVideoGlPipeline renders full-FOV 4:3 preview + 1920x1440 H.264 High 8-bit BT.709
 *     continuous encoder surface (0.5s IDR cadence) into EncodedRingBuffer (+ 48kHz Stereo AAC).
 *   - Raw10RingPool keeps 10 ref-counted RAW10 frames (~150 MB).
 *   - On shutter press: pins 4 frames [T, T-1, T-2, T-3], unpacks via JNI NEON to uint16,
 *     dispatches to CaptureQueue (OpenCL HDR+ + HTP v75 PMRID + Stage-3 HNCS Ultra HDR),
 *     and registers a 3-second [T-1.5s, T+1.5s] slice on EncodedRingBuffer.
 *   - Supports rapid overlapping shutter presses within 1.5s with zero conflict & zero-copy
 *     packet sharing.
 */
public final class LivePhotoController {
    private static final String TAG = "OpenISP_LivePhoto";
    private static final String DCIM_SUBDIR = "DCIM/SM8650OpenISP";

    private static final int LIVE_VIDEO_W = 2560;
    private static final int LIVE_VIDEO_H = 1920;
    private static final int LIVE_VIDEO_FPS = 30;
    private static final int LIVE_VIDEO_BITRATE = 12_000_000; // 12 Mbps HEVC Main10 HLG10 (~4.8MB/3s -> total <10MB)
    private static final int LIVE_IDR_INTERVAL_FRAMES = 15;   // 0.5s GOP for crisp pre-roll slicing
    private static final long PRE_ROLL_US = 1_500_000L;
    private static final long POST_ROLL_US = 1_500_000L;

    private static final int PREV_PORTRAIT_43_W = 1080;
    private static final int PREV_PORTRAIT_43_H = 1440;

    private static final int AUDIO_SAMPLE_RATE = 48000;
    private static final int AUDIO_CHANNELS = 2;
    private static final int AUDIO_BITRATE = 192_000;

    private static final int RAW_RING_SLOTS = 6;
    private static final int LIVE_BURST_FRAMES = 4;

    public interface Listener {
        void onLiveStatus(String status);
        void onLiveCapabilities(String cameraId, int minIso, int maxIso, long minExpNs, long maxExpNs,
                                int minAeComp, int maxAeComp, float aeStepEv);
        void onLiveMetrics(int iso, long expNs, float focusDist, double measuredFps, double gpuMs, int activePostRolls);
        void onLiveFocusLocked(boolean success);
        void onLiveShotStarted(long shotId, int activePostRolls);
        void onLiveShotSaved(String summary, Uri photoUri, Bitmap thumbnail, int activePostRolls);
        void onLiveShotFailed(String reason, int activePostRolls);
    }

    private static final class PendingLiveShot {
        final long shotId;
        final long captureTimeMs;
        BurstJob deferredBurstJob = null;
        CaptureQueue targetQueue = null;
        boolean burstDispatched = false;

        boolean coverReady = false;
        boolean coverFailed = false;
        byte[] coverJpegBytes;
        boolean coverHasGainmap;
        String coverBaseName;
        Bitmap coverThumb;
        String coverSummary;

        boolean mp4Ready = false;
        boolean mp4Failed = false;
        File mp4File;
        long presentationTsUs = 1_500_000L;
        int mp4Frames = 0;
        long mp4DurationUs = 0L;

        boolean finalized = false;

        PendingLiveShot(long shotId, long captureTimeMs) {
            this.shotId = shotId;
            this.captureTimeMs = captureTimeMs;
        }
    }

    private final Context context;
    private final CameraManager cameraManager;
    private final SurfaceView surfaceView;
    private final Listener listener;
    private final RawColorScience colorScience = new RawColorScience();
    private final RawColorScience.FrameColorParams colorParams = new RawColorScience.FrameColorParams();

    private final String cameraId = "0";
    private int wbMode = RawColorScience.WB_MODE_ATMOSPHERE;
    private float wbNaturalStrength = 0.50f;
    private volatile float vibrance = 0.0f;
    private volatile float currentZoom = 1.0f;
    private float hdrHeadroomStops = 2.3f;
    private boolean mfsr15xEnabled = false;
    private boolean fullAiAlpha = false;
    private int exposurePolicy = 0;
    private int deviceOrientationDeg = 0;
    private int sensorOrientationDeg = 90;
    private boolean isFrontCamera = false;
    private int targetPrevBufW = PREV_PORTRAIT_43_W;
    private int targetPrevBufH = PREV_PORTRAIT_43_H;

    // Sensor static calibration
    private Rect activeArrayRect = new Rect(0, 0, 4000, 3000);
    private int cfaId = 0; // GBRG
    private float whiteLevel = 1023f;
    private final float[] staticBlackLevelRaw2x2 = {64f, 64f, 64f, 64f};
    private final float[] staticBlackLevelRggb = {64f, 64f, 64f, 64f};
    private final float[] colorMatrix1 = new float[9];
    private final float[] colorMatrix2 = new float[9];
    private float apertureF = 1.7f;
    private int minIso = 100;
    private int maxIso = 12800;
    private long minExpNs = 100_000L;
    private long maxExpNs = 33_333_333L;
    private int minAeComp = -12;
    private int maxAeComp = 12;
    private float aeStepEv = 1f / 6f;
    private boolean hasAutoFocus = true;

    private int rawFormat = ImageFormat.RAW10;
    private int rawW = 4000;
    private int rawH = 3000;
    private final Range<Integer> activeFpsRange = new Range<>(LIVE_VIDEO_FPS, LIVE_VIDEO_FPS);

    // Pro exposure & tap focus
    private final Object expLock = new Object();
    private ExposureControlState expState = new ExposureControlState();
    private volatile int lastAutoIso = 100;
    private volatile long lastAutoExpNs = 10_000_000L;
    private MeteringRectangle[] activeMeteringAreas = null;
    private boolean tapAfActive = false;
    private boolean pendingAfTrigger = false;
    private final Runnable clearTapAfRunnable = () -> {
        tapAfActive = false;
        activeMeteringAreas = null;
        if (LivePhotoController.this.started && LivePhotoController.this.captureSession != null) {
            updateRepeatingRequest();
        }
    };

    // Threads & Camera2
    private HandlerThread camThread;
    private Handler camHandler;
    private HandlerThread rawImgThread;
    private Handler rawImgHandler;
    private Executor camExecutor;

    private CameraDevice cameraDevice;
    private CameraCaptureSession captureSession;
    private CameraCharacteristics characteristics;
    private ImageReader rawReader;
    private ImageReader yuvStatsReader;
    private LiveVideoGlPipeline glPipeline;
    private Raw10RingPool rawRingPool;

    // Continuous encoder + ring buffer
    private EncodedRingBuffer encodedRing;
    private MediaCodec videoEncoder;
    private Surface encoderSurface;
    private MediaCodec audioEncoder;
    private AudioRecord audioRecord;
    private Thread videoDrainThread;
    private Thread audioCaptureThread;
    private Thread audioDrainThread;
    private volatile boolean encoderStopRequested = false;
    private boolean audioEnabled = false;
    private int framesSinceSyncReq = 0;

    // Timestamp pairing
    private final Object dispatchLock = new Object();
    private final Map<Long, Image> pendingImages = new ConcurrentHashMap<>();
    private final Map<Long, TotalCaptureResult> pendingResults = new ConcurrentHashMap<>();
    private final FloatBuffer[] lscPingPong = new FloatBuffer[2];
    private int lscPingPongIdx = 0;
    private int reusableLscCap = 0;
    private float[] frameLscTmp = null;
    private final float[] frameBlRaw2x2 = new float[4];
    private final float[] frameBlRggb = new float[4];
    private final float[] frameAsn = new float[3];
    private final float[] frameDynCct = new float[9];
    private final float[] frameNp6 = new float[6];

    // Unpacked uint16 DirectByteBuffer pool for BurstJob (up to 8 frames = 2 concurrent shots)
    private final Object u16PoolLock = new Object();
    private final ArrayDeque<ByteBuffer> u16Pool = new ArrayDeque<>();
    private int u16PoolCap = 0;

    // Pending Live Photo assembly join map
    private final AtomicLong nextShotId = new AtomicLong(1L);
    private final AtomicInteger activePostRolls = new AtomicInteger(0);
    private final ConcurrentHashMap<Long, PendingLiveShot> pendingShots = new ConcurrentHashMap<>();
    private final ExecutorService unpackExecutor = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "OpenISP-LiveUnpack");
        t.setPriority(Thread.NORM_PRIORITY);
        return t;
    });
    private final ExecutorService saveExecutor = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "OpenISP-LiveSave");
        t.setPriority(Thread.NORM_PRIORITY - 1);
        return t;
    });

    private volatile boolean started = false;
    private volatile boolean surfaceReady = false;
    private volatile int surfaceWidth = 0;
    private volatile int surfaceHeight = 0;
    private volatile boolean gainmapVerifiedOnce = false;

    // Telemetry
    private int liveFrameCount = 0;
    private long liveWindowStartNs = -1;
    private int liveWindowFrames = 0;
    private double liveMeasuredFps = 0.0;

    private final View.OnLayoutChangeListener parentLayoutListener =
            (v, l, t, r, b, ol, ot, or_, ob) -> {
                if (!started) return;
                if ((r - l) != (or_ - ol) || (b - t) != (ob - ot)) {
                    applySurfaceLayout();
                }
            };

    private final SurfaceHolder.Callback holderCallback = new SurfaceHolder.Callback() {
        @Override
        public void surfaceCreated(SurfaceHolder holder) {
            surfaceReady = true;
            if (started && cameraDevice != null && camHandler != null) {
                camHandler.post(() -> {
                    applySurfaceLayout();
                    if (captureSession == null && surfaceWidth == targetPrevBufW && surfaceHeight == targetPrevBufH) {
                        initPipelineAndOpenSession();
                    }
                });
            }
        }

        @Override
        public void surfaceChanged(SurfaceHolder holder, int format, int width, int height) {
            surfaceReady = true;
            surfaceWidth = width;
            surfaceHeight = height;
            if (!started) return;
            if (glPipeline != null) {
                glPipeline.updatePreviewSurface(holder.getSurface(), width, height);
            }
            if (cameraDevice != null && camHandler != null && captureSession == null
                    && width == targetPrevBufW && height == targetPrevBufH) {
                camHandler.post(LivePhotoController.this::initPipelineAndOpenSession);
            }
        }

        @Override
        public void surfaceDestroyed(SurfaceHolder holder) {
            surfaceReady = false;
            surfaceWidth = 0;
            surfaceHeight = 0;
        }
    };

    public LivePhotoController(Context ctx, SurfaceView sv, Listener l) {
        this.context = ctx.getApplicationContext();
        this.cameraManager = (CameraManager) ctx.getSystemService(Context.CAMERA_SERVICE);
        this.surfaceView = sv;
        this.listener = l;
    }

    public void setWbSettings(int mode, float strength) {
        this.wbMode = (mode == RawColorScience.WB_MODE_RESTORE)
                ? RawColorScience.WB_MODE_RESTORE : RawColorScience.WB_MODE_ATMOSPHERE;
        this.wbNaturalStrength = Math.max(0f, Math.min(1f, strength));
    }

    public void setVibrance(float v) {
        this.vibrance = Math.max(0f, Math.min(1f, v));
        if (glPipeline != null) glPipeline.setVibrance(this.vibrance);
    }

    public void setZoom(float z) {
        float snapped = (z >= 1.5f) ? 2.0f : 1.0f;
        if (Math.abs(snapped - this.currentZoom) < 0.01f) return;
        this.currentZoom = snapped;
        if (glPipeline != null) glPipeline.resetNpuTemporal();
        Log.i(TAG, "OPENISP_LIVE_ZOOM zoom=" + snapped + " isz=" + (snapped >= 1.99f));
        if (camHandler != null) camHandler.post(this::updateRepeatingRequest);
    }

    public void setHdrHeadroom(float stops) {
        this.hdrHeadroomStops = Math.max(0f, Math.min(3.0f, stops));
    }

    public void setMfsr15x(boolean enabled) {
        this.mfsr15xEnabled = enabled;
    }

    public void setFullAiAlpha(boolean fullAi) {
        this.fullAiAlpha = fullAi;
    }

    public void setExposurePolicy(int policy) {
        this.exposurePolicy = policy;
    }

    public void setDeviceOrientationDeg(int deg) {
        this.deviceOrientationDeg = deg;
    }

    public int getActivePostRolls() {
        return activePostRolls.get();
    }

    public void applyExposureState(ExposureControlState state) {
        synchronized (expLock) {
            this.expState = (state != null) ? state.copy() : new ExposureControlState();
        }
        if (started && captureSession != null && camHandler != null) {
            camHandler.post(this::updateRepeatingRequest);
        }
    }

    public void triggerTapToFocus(float x, float y, int viewW, int viewH) {
        if (!started || camHandler == null || captureSession == null || viewW <= 0 || viewH <= 0) return;
        final float u = Math.max(0.05f, Math.min(0.95f, x / (float) viewW));
        final float v = Math.max(0.05f, Math.min(0.95f, y / (float) viewH));
        camHandler.post(() -> {
            float sx, sy;
            if (sensorOrientationDeg == 90) { sx = v; sy = 1.0f - u; }
            else if (sensorOrientationDeg == 270) { sx = 1.0f - v; sy = isFrontCamera ? (1.0f - u) : u; }
            else if (sensorOrientationDeg == 180) { sx = 1.0f - u; sy = 1.0f - v; }
            else { sx = u; sy = v; }
            int aw = activeArrayRect.width();
            int ah = activeArrayRect.height();
            int cx = activeArrayRect.left + Math.round(sx * aw);
            int cy = activeArrayRect.top + Math.round(sy * ah);
            int halfW = Math.max(80, Math.round(aw * 0.08f));
            int halfH = Math.max(80, Math.round(ah * 0.08f));
            Rect r = new Rect(
                    Math.max(activeArrayRect.left, cx - halfW),
                    Math.max(activeArrayRect.top, cy - halfH),
                    Math.min(activeArrayRect.right, cx + halfW),
                    Math.min(activeArrayRect.bottom, cy + halfH));
            activeMeteringAreas = new MeteringRectangle[]{
                    new MeteringRectangle(r, MeteringRectangle.METERING_WEIGHT_MAX - 1)
            };
            tapAfActive = true;
            pendingAfTrigger = true;
            camHandler.removeCallbacks(clearTapAfRunnable);
            camHandler.postDelayed(clearTapAfRunnable, 4500L);
            triggerAfPulse();
        });
    }

    public void start() {
        if (started) return;
        started = true;
        encoderStopRequested = false;
        colorScience.resetTemporalState();

        camThread = new HandlerThread("OpenISP-LiveCam", Process.THREAD_PRIORITY_URGENT_DISPLAY);
        camThread.start();
        camHandler = new Handler(camThread.getLooper());
        camExecutor = r -> { if (camHandler != null) camHandler.post(r); };

        rawImgThread = new HandlerThread("OpenISP-LiveImg", Process.THREAD_PRIORITY_URGENT_DISPLAY);
        rawImgThread.start();
        rawImgHandler = new Handler(rawImgThread.getLooper());

        surfaceView.getHolder().addCallback(holderCallback);
        surfaceView.post(() -> {
            View p = (View) surfaceView.getParent();
            if (p != null) p.addOnLayoutChangeListener(parentLayoutListener);
        });
        Surface s = surfaceView.getHolder().getSurface();
        if (s != null && s.isValid()) {
            surfaceReady = true;
            Rect frame = surfaceView.getHolder().getSurfaceFrame();
            if (frame != null && frame.width() > 0 && frame.height() > 0) {
                surfaceWidth = frame.width();
                surfaceHeight = frame.height();
            }
        }

        camHandler.post(this::openCameraInternal);
    }

    public void stop() {
        if (!started) return;
        started = false;
        surfaceView.getHolder().removeCallback(holderCallback);
        surfaceView.post(() -> {
            View p = (View) surfaceView.getParent();
            if (p != null) p.removeOnLayoutChangeListener(parentLayoutListener);
        });
        if (camHandler != null) {
            camHandler.removeCallbacks(clearTapAfRunnable);
            CountDownLatch latch = new CountDownLatch(1);
            camHandler.post(() -> {
                try {
                    stopContinuousEncoder();
                    closeCameraInternal();
                } finally {
                    latch.countDown();
                }
            });
            try { latch.await(2500, TimeUnit.MILLISECONDS); } catch (InterruptedException ignored) {}
        }
        if (rawImgThread != null) {
            rawImgThread.quitSafely();
            try { rawImgThread.join(1000); } catch (InterruptedException ignored) {}
            rawImgThread = null;
            rawImgHandler = null;
        }
        if (camThread != null) {
            camThread.quitSafely();
            try { camThread.join(1500); } catch (InterruptedException ignored) {}
            camThread = null;
            camHandler = null;
            camExecutor = null;
        }
    }

    /**
     * Trigger a 4:3 Open Gate Live Photo shot (zero shutter lag, overlapping-safe).
     */
    public boolean triggerLiveShot(CaptureQueue queue) {
        if (!started || rawRingPool == null || encodedRing == null || queue == null) return false;
        int totalPending = queue.getInFlight() + pendingShots.size();
        if (!queue.canAccept() || totalPending >= CaptureQueue.MAX_IN_FLIGHT) {
            listener.onLiveStatus("处理队列繁忙 (Q:" + totalPending + "/" + CaptureQueue.MAX_IN_FLIGHT + ")");
            return false;
        }

        final List<Raw10RingPool.FrameSlot> pinned = rawRingPool.acquireLatestBurst(LIVE_BURST_FRAMES);
        if (pinned.isEmpty()) {
            listener.onLiveStatus("正在预热实况缓存...");
            return false;
        }

        final long shotId = nextShotId.getAndIncrement();
        final long nowMs = System.currentTimeMillis();
        final Raw10RingPool.FrameSlot anchor = pinned.get(0);
        final long shutterPtsUs = anchor.sensorTsNs / 1000L;
        final int captureOrientDeg = (sensorOrientationDeg + deviceOrientationDeg) % 360;

        final PendingLiveShot pending = new PendingLiveShot(shotId, nowMs);
        pendingShots.put(shotId, pending);
        int postCount = activePostRolls.incrementAndGet();
        listener.onLiveShotStarted(shotId, postCount);

        // 1. Register 3-second [T-1.5s, T+1.5s] video+audio slice on shared ring buffer
        final File tempMp4 = new File(context.getCacheDir(), "live_slice_" + shotId + ".mp4");
        encodedRing.requestSlice(
                shotId, shutterPtsUs, PRE_ROLL_US, POST_ROLL_US, captureOrientDeg, tempMp4,
                new EncodedRingBuffer.SliceCallback() {
                    @Override
                    public void onMp4Ready(long id, File mp4File, long presentationTsUs, int frames, long durUs) {
                        int rem = Math.max(0, activePostRolls.decrementAndGet());
                        Log.i(TAG, String.format(Locale.US,
                                "OPENISP_LIVE_MP4_READY id=%d frames=%d dur=%.2fs ptsUs=%d bytes=%d activePost=%d",
                                id, frames, durUs / 1e6, presentationTsUs, mp4File.length(), rem));
                        PendingLiveShot ps = pendingShots.get(id);
                        if (ps == null) {
                            //noinspection ResultOfMethodCallIgnored
                            mp4File.delete();
                            return;
                        }
                        synchronized (ps) {
                            ps.mp4Ready = true;
                            ps.mp4File = mp4File;
                            ps.presentationTsUs = presentationTsUs;
                            ps.mp4Frames = frames;
                            ps.mp4DurationUs = durUs;
                        }
                        if (rem == 0) {
                            drainDeferredCoverJobs();
                        }
                        tryFinalizeLiveShot(ps);
                    }

                    @Override
                    public void onMp4Failed(long id, String reason) {
                        int rem = Math.max(0, activePostRolls.decrementAndGet());
                        Log.w(TAG, "OPENISP_LIVE_MP4_FAIL id=" + id + " reason=" + reason + " activePost=" + rem);
                        PendingLiveShot ps = pendingShots.get(id);
                        if (ps == null) return;
                        synchronized (ps) {
                            ps.mp4Failed = true;
                        }
                        if (rem == 0) {
                            drainDeferredCoverJobs();
                        }
                        tryFinalizeLiveShot(ps);
                    }
                });

        // 2. Unpack pinned 4x RAW10 frames on CPU (zero GPU contention!), defer OpenCL cover
        //    enqueue until post-roll finishes so Adreno 750 renders buttery-smooth 30fps video.
        final float snapHdr = hdrHeadroomStops;
        final boolean snapMfsr = false; // Live Photo cover locked to 12MP (4000x3000) for speed & <10MB budget
        final float snapAlphaSh = fullAiAlpha ? 1.0f : 0.85f;
        final float snapAlphaHi = fullAiAlpha ? 1.0f : 0.15f;
        final int snapWbMode = wbMode;
        final float snapWbStrength = wbNaturalStrength;
        final int snapExpPolicy = exposurePolicy;
        final Raw10RingPool ringRef = rawRingPool;

        unpackExecutor.execute(() -> {
            ByteBuffer[] u16Bufs = null;
            try {
                int n = pinned.size();
                int w = anchor.width;
                int h = anchor.height;
                int tightU16Row = w * 2;
                int tightU16Total = tightU16Row * h;

                u16Bufs = new ByteBuffer[n];
                int[] strides = new int[n];
                float[] bls = new float[n * 4];
                float[] nps = new float[n * 6];

                long tUnpack0 = System.nanoTime();
                for (int i = 0; i < n; i++) {
                    Raw10RingPool.FrameSlot s = pinned.get(i);
                    ByteBuffer dst = acquireU16Buffer(tightU16Total);
                    boolean ok = RawPipeNative.nativeUnpackRaw10ToU16(
                            s.raw10Buf, s.tightRowBytes, dst, w, h);
                    if (!ok) {
                        throw new IllegalStateException("nativeUnpackRaw10ToU16 failed for frame " + i);
                    }
                    dst.position(0);
                    dst.limit(tightU16Total);
                    u16Bufs[i] = dst;
                    strides[i] = tightU16Row;
                    System.arraycopy(s.blackLevel4, 0, bls, i * 4, 4);
                    System.arraycopy(s.noiseProfile6, 0, nps, i * 6, 6);
                }
                double unpackMs = (System.nanoTime() - tUnpack0) / 1e6;

                // Copy anchor LSC into DirectByteBuffer if present
                ByteBuffer lscBuf = null;
                int lscW = 0, lscH = 0;
                if (anchor.lscGains != null && anchor.lscW >= 2 && anchor.lscH >= 2) {
                    lscBuf = ByteBuffer.allocateDirect(anchor.lscGains.length * 4)
                            .order(ByteOrder.nativeOrder());
                    lscBuf.asFloatBuffer().put(anchor.lscGains);
                    lscW = anchor.lscW;
                    lscH = anchor.lscH;
                }

                float[] asnCopy = anchor.asShotNeutral3.clone();
                float[] cctCopy = anchor.colorCorrectionTransform9.clone();
                float isoVal = (float) anchor.iso;
                long expVal = anchor.expNs;
                float boostVal = anchor.postRawBoost;
                float bvVal = anchor.sceneBv;

                // Release RAW10 ring slots immediately so ring buffer can reuse them!
                if (ringRef != null) ringRef.releasePinned(pinned);

                Log.i(TAG, String.format(Locale.US,
                        "OPENISP_LIVE_BURST_ENQUEUE id=%d frames=%d unpack=%.1fms iso=%.0f exp=%.2fms orient=%d",
                        shotId, n, unpackMs, isoVal, expVal / 1e6, captureOrientDeg));

                final ByteBuffer[] bufsForRelease = u16Bufs;
                final float snapVib = vibrance;
                final boolean snapIsz = anchor.iszActive;
                final float snapZoom = snapIsz ? 2.0f : 1.0f;
                final int snapSensorMode = snapIsz ? 1 : 0;
                BurstJob job = new BurstJob(
                        u16Bufs, w, h, strides, bls, whiteLevel, nps, cfaId,
                        isoVal, expVal, snapZoom, 1.0f, snapIsz, snapSensorMode, cameraId, 1.0f,
                        asnCopy, colorMatrix1.clone(), colorMatrix2.clone(), cctCopy,
                        lscBuf, lscW, lscH, captureOrientDeg,
                        snapAlphaSh, snapAlphaHi, snapHdr, boostVal,
                        snapWbMode, snapWbStrength, snapExpPolicy,
                        0, new float[]{0.325f, 0.325f, 0.675f, 0.675f}, bvVal,
                        false, snapMfsr, null, nowMs,
                        () -> releaseU16Buffers(bufsForRelease));
                job.vibrance = snapVib;

                job.liveCoverCallback = new BurstJob.LiveCoverCallback() {
                    @Override
                    public void onCoverReady(byte[] jpegBytes, boolean hasGainmap, String baseName,
                                             Bitmap thumbnail, String engineLogSummary) {
                        synchronized (pending) {
                            pending.coverReady = true;
                            pending.coverJpegBytes = jpegBytes;
                            pending.coverHasGainmap = hasGainmap;
                            pending.coverBaseName = baseName;
                            pending.coverThumb = thumbnail;
                            pending.coverSummary = engineLogSummary;
                        }
                        tryFinalizeLiveShot(pending);
                    }

                    @Override
                    public void onCoverFailed(String error) {
                        Log.w(TAG, "OPENISP_LIVE_COVER_FAIL id=" + shotId + " error=" + error);
                        synchronized (pending) {
                            pending.coverFailed = true;
                        }
                        tryFinalizeLiveShot(pending);
                    }
                };

                synchronized (pending) {
                    pending.deferredBurstJob = job;
                    pending.targetQueue = queue;
                }
                if (activePostRolls.get() == 0) {
                    drainDeferredCoverJobs();
                }
            } catch (Throwable t) {
                if (ringRef != null) ringRef.releasePinned(pinned);
                if (u16Bufs != null) releaseU16Buffers(u16Bufs);
                Log.e(TAG, "Unpack/enqueue Live Photo failed id=" + shotId, t);
                synchronized (pending) { pending.coverFailed = true; }
                tryFinalizeLiveShot(pending);
            }
        });

        return true;
    }

    private void drainDeferredCoverJobs() {
        for (PendingLiveShot ps : pendingShots.values()) {
            BurstJob jobToRun = null;
            CaptureQueue q = null;
            synchronized (ps) {
                if (!ps.burstDispatched && ps.deferredBurstJob != null && ps.targetQueue != null) {
                    ps.burstDispatched = true;
                    jobToRun = ps.deferredBurstJob;
                    q = ps.targetQueue;
                    ps.deferredBurstJob = null;
                }
            }
            if (jobToRun != null && q != null) {
                if (!q.enqueue(jobToRun)) {
                    Log.w(TAG, "OPENISP_LIVE_ENQUEUE_REJECTED id=" + ps.shotId);
                    synchronized (ps) { ps.coverFailed = true; }
                    tryFinalizeLiveShot(ps);
                }
            }
        }
    }

    private void tryFinalizeLiveShot(PendingLiveShot ps) {
        synchronized (ps) {
            if (ps.finalized) return;
            boolean coverDone = ps.coverReady || ps.coverFailed;
            boolean mp4Done = ps.mp4Ready || ps.mp4Failed;
            if (!coverDone || !mp4Done) return;
            ps.finalized = true;
        }
        pendingShots.remove(ps.shotId);

        saveExecutor.execute(() -> {
            try {
                if (ps.coverFailed || ps.coverJpegBytes == null) {
                    if (ps.mp4File != null && ps.mp4File.exists()) {
                        //noinspection ResultOfMethodCallIgnored
                        ps.mp4File.delete();
                    }
                    listener.onLiveShotFailed("实况封面合成失败", activePostRolls.get());
                    return;
                }

                String displayName = ps.coverBaseName + ".jpg";
                boolean isMotionPhoto = ps.mp4Ready && ps.mp4File != null && ps.mp4File.exists()
                        && ps.mp4File.length() > 0;
                Uri savedUri = saveLiveJpegToMediaStore(
                        displayName, ps.coverJpegBytes, ps.coverHasGainmap,
                        isMotionPhoto ? ps.mp4File : null, ps.presentationTsUs, ps.captureTimeMs);

                long mp4Len = isMotionPhoto ? ps.mp4File.length() : 0L;
                if (ps.mp4File != null && ps.mp4File.exists()) {
                    //noinspection ResultOfMethodCallIgnored
                    ps.mp4File.delete();
                }

                String summary = String.format(Locale.US,
                        "Saved %s (%s | %s%.1fs %df)",
                        displayName, ps.coverSummary,
                        isMotionPhoto ? "LIVE " : "STILL ",
                        ps.mp4DurationUs / 1e6, ps.mp4Frames);
                Log.i(TAG, "OPENISP_LIVE_SAVED id=" + ps.shotId + " motion=" + isMotionPhoto
                        + " mp4Bytes=" + mp4Len + " " + summary);
                listener.onLiveShotSaved(summary, savedUri, ps.coverThumb, activePostRolls.get());
            } catch (Throwable t) {
                Log.e(TAG, "Save Live Photo failed id=" + ps.shotId, t);
                if (ps.mp4File != null && ps.mp4File.exists()) {
                    //noinspection ResultOfMethodCallIgnored
                    ps.mp4File.delete();
                }
                listener.onLiveShotFailed("实况保存失败: " + t.getMessage(), activePostRolls.get());
            }
        });
    }

    private Uri saveLiveJpegToMediaStore(
            String displayName,
            byte[] coverJpegBytes,
            boolean hasGainmap,
            File mp4File,
            long presentationTsUs,
            long captureTimeMs) throws IOException {
        ContentResolver cr = context.getContentResolver();
        ContentValues cv = new ContentValues();
        cv.put(MediaStore.Images.Media.DISPLAY_NAME, displayName);
        cv.put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg");
        cv.put(MediaStore.Images.Media.RELATIVE_PATH, DCIM_SUBDIR);
        cv.put(MediaStore.Images.Media.DATE_TAKEN, captureTimeMs);
        cv.put(MediaStore.Images.Media.IS_PENDING, 1);

        Uri uri = cr.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cv);
        if (uri == null) throw new IOException("MediaStore insert failed for " + displayName);
        try {
            try (OutputStream os = cr.openOutputStream(uri)) {
                if (os == null) throw new IOException("Null output stream for " + uri);
                if (mp4File != null) {
                    try (InputStream mp4In = new FileInputStream(mp4File)) {
                        MotionPhotoMuxer.mux(coverJpegBytes, mp4In, mp4File.length(), presentationTsUs, os);
                    }
                } else {
                    os.write(coverJpegBytes);
                    os.flush();
                }
            }
            ContentValues pub = new ContentValues();
            pub.put(MediaStore.Images.Media.IS_PENDING, 0);
            cr.update(uri, pub, null, null);

            if (hasGainmap && Build.VERSION.SDK_INT >= 34 && !gainmapVerifiedOnce) {
                try (InputStream is = cr.openInputStream(uri)) {
                    if (is != null) {
                        BitmapFactory.Options opts = new BitmapFactory.Options();
                        opts.inSampleSize = 4;
                        Bitmap check = BitmapFactory.decodeStream(is, null, opts);
                        if (check != null) {
                            boolean gmOk = check.hasGainmap();
                            Log.i(TAG, "OPENISP_LIVE_VERIFY_GAINMAP uri=" + uri + " hasGainmap=" + gmOk);
                            if (gmOk) gainmapVerifiedOnce = true;
                            check.recycle();
                        }
                    }
                } catch (Exception e) {
                    Log.w(TAG, "Live GainMap verify failed: " + e.getMessage());
                }
            }
            return uri;
        } catch (IOException e) {
            cr.delete(uri, null, null);
            throw e;
        }
    }

    // ==================== Camera2 & Continuous Encoder Setup ====================

    private void applySurfaceLayout() {
        surfaceView.post(() -> {
            if (!started) return;
            View parent = (View) surfaceView.getParent();
            int pw = parent != null ? parent.getWidth() : 0;
            int ph = parent != null ? parent.getHeight() : 0;
            surfaceView.getHolder().setFixedSize(targetPrevBufW, targetPrevBufH);
            if (pw <= 0 || ph <= 0) return;
            float targetAspect = (float) targetPrevBufW / (float) targetPrevBufH;
            float viewAspect = (float) pw / (float) ph;
            int targetW, targetH;
            if (viewAspect > targetAspect) {
                targetH = ph;
                targetW = Math.round(ph * targetAspect);
            } else {
                targetW = pw;
                targetH = Math.round(pw / targetAspect);
            }
            surfaceView.setLayoutParams(new FrameLayout.LayoutParams(targetW, targetH, Gravity.CENTER));
        });
    }

    private void openCameraInternal() {
        try {
            characteristics = cameraManager.getCameraCharacteristics(cameraId);
            Integer orient = characteristics.get(CameraCharacteristics.SENSOR_ORIENTATION);
            sensorOrientationDeg = orient != null ? orient : 90;
            Integer facing = characteristics.get(CameraCharacteristics.LENS_FACING);
            isFrontCamera = (facing != null && facing == CameraCharacteristics.LENS_FACING_FRONT);
            boolean swapAxes = (sensorOrientationDeg == 90 || sensorOrientationDeg == 270);
            targetPrevBufW = swapAxes ? PREV_PORTRAIT_43_W : PREV_PORTRAIT_43_H;
            targetPrevBufH = swapAxes ? PREV_PORTRAIT_43_H : PREV_PORTRAIT_43_W;

            Rect aa = characteristics.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE);
            if (aa != null) activeArrayRect = aa;

            Integer cfa = characteristics.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT);
            cfaId = mapAndroidCfaToId(cfa != null ? cfa : CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GBRG);

            Integer wl = characteristics.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL);
            whiteLevel = (wl != null && wl > 0) ? wl.floatValue() : 1023f;

            BlackLevelPattern blp = characteristics.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN);
            if (blp != null) {
                for (int r = 0; r < 2; r++) {
                    for (int c = 0; c < 2; c++) {
                        staticBlackLevelRaw2x2[r * 2 + c] = blp.getOffsetForIndex(c, r);
                    }
                }
                mapRaw2x2ToRggb(staticBlackLevelRaw2x2, cfaId, staticBlackLevelRggb);
            }

            extractColorTransform(characteristics.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM1), colorMatrix1);
            extractColorTransform(characteristics.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM2), colorMatrix2);

            float[] apertures = characteristics.get(CameraCharacteristics.LENS_INFO_AVAILABLE_APERTURES);
            if (apertures != null && apertures.length > 0 && apertures[0] > 0.5f) apertureF = apertures[0];

            Range<Integer> isoRange = characteristics.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE);
            if (isoRange != null) {
                minIso = Math.max(50, isoRange.getLower());
                maxIso = Math.max(minIso, isoRange.getUpper());
            }
            Range<Long> expRange = characteristics.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE);
            if (expRange != null) {
                minExpNs = Math.max(20_000L, expRange.getLower());
                maxExpNs = Math.min(33_333_333L, expRange.getUpper());
            }
            Range<Integer> aeRange = characteristics.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE);
            Rational aeStep = characteristics.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP);
            if (aeRange != null) {
                minAeComp = aeRange.getLower();
                maxAeComp = aeRange.getUpper();
            }
            if (aeStep != null && aeStep.floatValue() > 0f) aeStepEv = aeStep.floatValue();
            Float minFocus = characteristics.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE);
            hasAutoFocus = (minFocus != null && minFocus > 0f);

            StreamConfigurationMap map = characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
            if (map != null) {
                Size[] sizes = map.getOutputSizes(ImageFormat.RAW10);
                if (sizes != null && sizes.length > 0) {
                    Size best = sizes[0];
                    for (Size s : sizes) {
                        if (s.getWidth() == 4000 && s.getHeight() == 3000) { best = s; break; }
                        if ((long) s.getWidth() * s.getHeight() > (long) best.getWidth() * best.getHeight()) best = s;
                    }
                    rawFormat = ImageFormat.RAW10;
                    rawW = best.getWidth();
                    rawH = best.getHeight();
                }
            }

            listener.onLiveCapabilities(cameraId, minIso, maxIso, minExpNs, maxExpNs, minAeComp, maxAeComp, aeStepEv);
            applySurfaceLayout();

            cameraManager.openCamera(cameraId, new CameraDevice.StateCallback() {
                @Override
                public void onOpened(CameraDevice camera) {
                    cameraDevice = camera;
                    if (!started) { camera.close(); cameraDevice = null; return; }
                    if (surfaceReady && surfaceWidth == targetPrevBufW && surfaceHeight == targetPrevBufH) {
                        initPipelineAndOpenSession();
                    } else {
                        applySurfaceLayout();
                    }
                }

                @Override
                public void onDisconnected(CameraDevice camera) {
                    camera.close();
                    cameraDevice = null;
                }

                @Override
                public void onError(CameraDevice camera, int error) {
                    Log.e(TAG, "LivePhoto CameraDevice onError=" + error);
                    camera.close();
                    cameraDevice = null;
                    listener.onLiveStatus("实况相机错误: " + error);
                }
            }, camHandler);
        } catch (SecurityException se) {
            listener.onLiveStatus("缺少相机权限");
        } catch (Exception e) {
            Log.e(TAG, "openCameraInternal failed", e);
            listener.onLiveStatus("实况启动失败: " + e.getMessage());
        }
    }

    private void initPipelineAndOpenSession() {
        if (cameraDevice == null || !surfaceReady || camExecutor == null) return;
        Surface displaySurface = surfaceView.getHolder().getSurface();
        if (displaySurface == null || !displaySurface.isValid()) return;

        stopContinuousEncoder();
        closeSessionInternal();
        if (glPipeline != null) { glPipeline.release(); glPipeline = null; }
        if (rawRingPool != null) { rawRingPool.release(); rawRingPool = null; }

        try {
            rawRingPool = new Raw10RingPool(RAW_RING_SLOTS, rawW, rawH);

            glPipeline = new LiveVideoGlPipeline(
                    LIVE_VIDEO_W, LIVE_VIDEO_H, rawW, rawH,
                    rawFormat == ImageFormat.RAW10, cfaId,
                    sensorOrientationDeg, isFrontCamera);
            int pw = surfaceWidth > 0 ? surfaceWidth : targetPrevBufW;
            int ph = surfaceHeight > 0 ? surfaceHeight : targetPrevBufH;
            if (!glPipeline.init(displaySurface, pw, ph)) {
                throw new IllegalStateException("LiveVideoGlPipeline init failed");
            }
            glPipeline.setVibrance(vibrance);
            // Stop-loss: Live Photo NPU video denoising disabled by default (see reports/video_denoise_phase2_train.md §5).

            startContinuousEncoder();

            rawReader = ImageReader.newInstance(rawW, rawH, rawFormat, 8);
            rawReader.setOnImageAvailableListener(this::onRawImageAvailable, rawImgHandler);

            yuvStatsReader = ImageReader.newInstance(640, 480, ImageFormat.YUV_420_888, 2);
            yuvStatsReader.setOnImageAvailableListener(reader -> {
                Image img = reader.acquireLatestImage();
                if (img != null) img.close();
            }, rawImgHandler);

            List<OutputConfiguration> outputs = Arrays.asList(
                    new OutputConfiguration(rawReader.getSurface()),
                    new OutputConfiguration(yuvStatsReader.getSurface()));

            CaptureRequest.Builder sessionParams = cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_RECORD);
            applyRawControls(sessionParams);

            SessionConfiguration sc = new SessionConfiguration(
                    SessionConfiguration.SESSION_REGULAR,
                    outputs,
                    camExecutor,
                    new CameraCaptureSession.StateCallback() {
                        @Override
                        public void onConfigured(CameraCaptureSession session) {
                            captureSession = session;
                            liveFrameCount = 0;
                            liveWindowStartNs = -1;
                            liveWindowFrames = 0;
                            Log.i(TAG, "OPENISP_LIVE_SESSION_OK raw=" + rawW + "x" + rawH
                                    + " live=" + LIVE_VIDEO_W + "x" + LIVE_VIDEO_H + "@30fps audio=" + audioEnabled);
                            updateRepeatingRequest();
                            listener.onLiveStatus("4:3 实况 · HLG10 2560×1920 · 3s 环形缓存");
                        }

                        @Override
                        public void onConfigureFailed(CameraCaptureSession session) {
                            Log.e(TAG, "OPENISP_LIVE_SESSION_FAIL");
                            listener.onLiveStatus("实况会话配置失败");
                        }
                    });
            sc.setSessionParameters(sessionParams.build());
            cameraDevice.createCaptureSession(sc);
        } catch (Exception e) {
            Log.e(TAG, "initPipelineAndOpenSession failed", e);
            listener.onLiveStatus("实况初始化失败: " + e.getMessage());
        }
    }

    private void startContinuousEncoder() throws IOException {
        encoderStopRequested = false;
        framesSinceSyncReq = 0;
        encodedRing = new EncodedRingBuffer();

        MediaFormat vFmt = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_HEVC, LIVE_VIDEO_W, LIVE_VIDEO_H);
        vFmt.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface);
        vFmt.setInteger(MediaFormat.KEY_BIT_RATE, LIVE_VIDEO_BITRATE);
        vFmt.setInteger(MediaFormat.KEY_FRAME_RATE, LIVE_VIDEO_FPS);
        vFmt.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1);
        vFmt.setInteger(MediaFormat.KEY_PROFILE, MediaCodecInfo.CodecProfileLevel.HEVCProfileMain10);
        vFmt.setInteger(MediaFormat.KEY_COLOR_STANDARD, MediaFormat.COLOR_STANDARD_BT2020);
        vFmt.setInteger(MediaFormat.KEY_COLOR_TRANSFER, MediaFormat.COLOR_TRANSFER_HLG);
        vFmt.setInteger(MediaFormat.KEY_COLOR_RANGE, MediaFormat.COLOR_RANGE_LIMITED);

        videoEncoder = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_HEVC);
        videoEncoder.configure(vFmt, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
        encoderSurface = videoEncoder.createInputSurface();
        videoEncoder.start();

        videoDrainThread = new Thread(this::videoDrainLoop, "OpenISP-LiveVideoDrain");
        videoDrainThread.start();

        audioEnabled = (context.checkSelfPermission(Manifest.permission.RECORD_AUDIO)
                == PackageManager.PERMISSION_GRANTED);
        if (audioEnabled) {
            try {
                int minBuf = AudioRecord.getMinBufferSize(
                        AUDIO_SAMPLE_RATE, AudioFormat.CHANNEL_IN_STEREO, AudioFormat.ENCODING_PCM_16BIT);
                int recBufSize = Math.max(minBuf * 4, 16384);
                audioRecord = new AudioRecord(
                        MediaRecorder.AudioSource.CAMCORDER,
                        AUDIO_SAMPLE_RATE,
                        AudioFormat.CHANNEL_IN_STEREO,
                        AudioFormat.ENCODING_PCM_16BIT,
                        recBufSize);
                if (audioRecord.getState() != AudioRecord.STATE_INITIALIZED) {
                    throw new IllegalStateException("AudioRecord init failed");
                }
                MediaFormat aFmt = MediaFormat.createAudioFormat(
                        MediaFormat.MIMETYPE_AUDIO_AAC, AUDIO_SAMPLE_RATE, AUDIO_CHANNELS);
                aFmt.setInteger(MediaFormat.KEY_AAC_PROFILE, MediaCodecInfo.CodecProfileLevel.AACObjectLC);
                aFmt.setInteger(MediaFormat.KEY_BIT_RATE, AUDIO_BITRATE);
                aFmt.setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, recBufSize);
                audioEncoder = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_AUDIO_AAC);
                audioEncoder.configure(aFmt, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
                audioEncoder.start();
                audioRecord.startRecording();
                audioCaptureThread = new Thread(this::audioCaptureLoop, "OpenISP-LiveAudioCap");
                audioDrainThread = new Thread(this::audioDrainLoop, "OpenISP-LiveAudioDrain");
                audioCaptureThread.start();
                audioDrainThread.start();
            } catch (Exception ae) {
                Log.w(TAG, "Live audio setup failed, continuing video-only: " + ae.getMessage());
                releaseAudioResources();
                audioEnabled = false;
            }
        }

        if (glPipeline != null) {
            glPipeline.setEncoderSurface(encoderSurface);
        }
    }

    private void stopContinuousEncoder() {
        encoderStopRequested = true;
        if (glPipeline != null) {
            glPipeline.setEncoderSurface(null);
        }
        try { if (videoEncoder != null) videoEncoder.signalEndOfInputStream(); } catch (Exception ignored) {}
        if (audioCaptureThread != null) {
            try { audioCaptureThread.join(1500); } catch (InterruptedException ignored) {}
            audioCaptureThread = null;
        }
        if (audioDrainThread != null) {
            try { audioDrainThread.join(1500); } catch (InterruptedException ignored) {}
            audioDrainThread = null;
        }
        if (videoDrainThread != null) {
            try { videoDrainThread.join(2000); } catch (InterruptedException ignored) {}
            videoDrainThread = null;
        }
        releaseAudioResources();
        if (videoEncoder != null) {
            try { videoEncoder.stop(); } catch (Exception ignored) {}
            try { videoEncoder.release(); } catch (Exception ignored) {}
            videoEncoder = null;
        }
        if (encoderSurface != null) {
            try { encoderSurface.release(); } catch (Exception ignored) {}
            encoderSurface = null;
        }
        if (encodedRing != null) {
            encodedRing.release();
            encodedRing = null;
        }
    }

    private void releaseAudioResources() {
        if (audioRecord != null) {
            try { audioRecord.stop(); } catch (Exception ignored) {}
            try { audioRecord.release(); } catch (Exception ignored) {}
            audioRecord = null;
        }
        if (audioEncoder != null) {
            try { audioEncoder.stop(); } catch (Exception ignored) {}
            try { audioEncoder.release(); } catch (Exception ignored) {}
            audioEncoder = null;
        }
    }

    private void videoDrainLoop() {
        MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
        while (true) {
            int idx;
            try { idx = videoEncoder.dequeueOutputBuffer(info, 25_000); } catch (Exception e) { break; }
            if (idx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                MediaFormat fmt = videoEncoder.getOutputFormat();
                Log.i(TAG, "OPENISP_LIVE_VIDEO_FORMAT " + fmt);
                if (encodedRing != null) encodedRing.setVideoFormat(fmt);
            } else if (idx >= 0) {
                ByteBuffer buf = videoEncoder.getOutputBuffer(idx);
                if (buf != null && info.size > 0 && encodedRing != null) {
                    encodedRing.pushVideoPacket(buf, info);
                }
                videoEncoder.releaseOutputBuffer(idx, false);
                if ((info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) break;
            }
        }
    }

    private void audioCaptureLoop() {
        final int bytesPerFrame = AUDIO_CHANNELS * 2;
        final byte[] pcmBuf = new byte[4096];
        final StereoDeadChannelGuard channelGuard = new StereoDeadChannelGuard();
        long anchorPtsUs = -1L;
        long totalSamples = 0L;
        while (!encoderStopRequested) {
            int read;
            try { read = audioRecord.read(pcmBuf, 0, pcmBuf.length); } catch (Exception e) { break; }
            if (read <= 0) continue;
            long nowBootUs = SystemClock.elapsedRealtimeNanos() / 1000L;
            if (anchorPtsUs < 0) {
                long chunkDurUs = ((read / bytesPerFrame) * 1_000_000L) / AUDIO_SAMPLE_RATE;
                anchorPtsUs = nowBootUs - chunkDurUs;
            }
            int inIdx;
            try { inIdx = audioEncoder.dequeueInputBuffer(10_000); } catch (Exception e) { break; }
            if (inIdx >= 0) {
                ByteBuffer inBuf = audioEncoder.getInputBuffer(inIdx);
                if (inBuf != null) {
                    inBuf.clear();
                    int toCopy = Math.min(read, inBuf.remaining());
                    channelGuard.processPcm16Stereo(pcmBuf, toCopy);
                    inBuf.put(pcmBuf, 0, toCopy);
                    long ptsUs = anchorPtsUs + (totalSamples * 1_000_000L) / AUDIO_SAMPLE_RATE;
                    totalSamples += toCopy / bytesPerFrame;
                    audioEncoder.queueInputBuffer(inIdx, 0, toCopy, ptsUs, 0);
                }
            }
        }
        try {
            int inIdx = audioEncoder.dequeueInputBuffer(50_000);
            if (inIdx >= 0) {
                long ptsUs = (anchorPtsUs >= 0 ? anchorPtsUs : SystemClock.elapsedRealtimeNanos() / 1000L)
                        + (totalSamples * 1_000_000L) / AUDIO_SAMPLE_RATE;
                audioEncoder.queueInputBuffer(inIdx, 0, 0, ptsUs, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
            }
        } catch (Exception ignored) {}
    }

    private void audioDrainLoop() {
        MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
        while (true) {
            int idx;
            try { idx = audioEncoder.dequeueOutputBuffer(info, 20_000); } catch (Exception e) { break; }
            if (idx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                if (encodedRing != null) encodedRing.setAudioFormat(audioEncoder.getOutputFormat());
            } else if (idx >= 0) {
                ByteBuffer buf = audioEncoder.getOutputBuffer(idx);
                if (buf != null && info.size > 0 && encodedRing != null) {
                    encodedRing.pushAudioPacket(buf, info);
                }
                audioEncoder.releaseOutputBuffer(idx, false);
                if ((info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) break;
            }
        }
    }

    // ==================== Camera2 Controls & Frame Dispatch ====================

    private void applyRawControls(CaptureRequest.Builder b) {
        b.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO);
        b.set(CaptureRequest.CONTROL_ZOOM_RATIO, currentZoom);
        b.set(CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.CONTROL_AWB_MODE_AUTO);
        b.set(CaptureRequest.CONTROL_AF_MODE,
                !hasAutoFocus ? CaptureRequest.CONTROL_AF_MODE_OFF
                        : (tapAfActive ? CaptureRequest.CONTROL_AF_MODE_AUTO
                        : CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO));
        b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, activeFpsRange);

        if (activeMeteringAreas != null) {
            b.set(CaptureRequest.CONTROL_AF_REGIONS, activeMeteringAreas);
            b.set(CaptureRequest.CONTROL_AE_REGIONS, activeMeteringAreas);
        }

        b.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF);
        b.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_ON);
        b.set(CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE, CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE_ON);

        b.set(CaptureRequest.EDGE_MODE, CaptureRequest.EDGE_MODE_OFF);
        b.set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_OFF);
        b.set(CaptureRequest.HOT_PIXEL_MODE, CaptureRequest.HOT_PIXEL_MODE_OFF);
        b.set(CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE, CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE_OFF);

        ExposureControlState st;
        synchronized (expLock) { st = expState.copy(); }
        if (st.isoLocked || st.shutterLocked) {
            b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF);
            int targetIso = Math.max(minIso, Math.min(maxIso, st.isoLocked ? st.manualIso : lastAutoIso));
            long frameDurNs = 1_000_000_000L / LIVE_VIDEO_FPS;
            long targetExp = Math.max(minExpNs, Math.min(Math.min(maxExpNs, frameDurNs),
                    st.shutterLocked ? st.manualExpNs : lastAutoExpNs));
            b.set(CaptureRequest.SENSOR_SENSITIVITY, targetIso);
            b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, targetExp);
            b.set(CaptureRequest.SENSOR_FRAME_DURATION, frameDurNs);
        } else {
            b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON);
            int aeComp = st.evLocked
                    ? Math.max(minAeComp, Math.min(maxAeComp, Math.round(st.manualEv / aeStepEv))) : 0;
            b.set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, aeComp);
        }
    }

    private void updateRepeatingRequest() {
        if (cameraDevice == null || captureSession == null || rawReader == null) return;
        try {
            CaptureRequest.Builder b = cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_RECORD);
            b.addTarget(rawReader.getSurface());
            if (yuvStatsReader != null) b.addTarget(yuvStatsReader.getSurface());
            applyRawControls(b);
            captureSession.setRepeatingRequest(b.build(), captureCallback, camHandler);
        } catch (Exception e) {
            Log.e(TAG, "updateRepeatingRequest failed", e);
        }
    }

    private void triggerAfPulse() {
        if (cameraDevice == null || captureSession == null || rawReader == null) return;
        try {
            CaptureRequest.Builder b = cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_RECORD);
            b.addTarget(rawReader.getSurface());
            if (yuvStatsReader != null) b.addTarget(yuvStatsReader.getSurface());
            applyRawControls(b);
            if (hasAutoFocus) b.set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_START);
            captureSession.capture(b.build(), captureCallback, camHandler);
            updateRepeatingRequest();
        } catch (Exception e) {
            Log.w(TAG, "triggerAfPulse failed", e);
        }
    }

    private void onRawImageAvailable(ImageReader reader) {
        Image img;
        try {
            img = reader.acquireNextImage();
        } catch (IllegalStateException e) {
            // ImageReader maxImages momentarily full during heavy GPU/OpenCL burst: evict oldest pending safely
            evictOldestPendingImage();
            return;
        } catch (Throwable t) {
            return;
        }
        if (img == null) return;
        if (!started || glPipeline == null) { img.close(); return; }
        long ts = img.getTimestamp();
        TotalCaptureResult res = pendingResults.remove(ts);
        if (res != null) {
            dispatchPairedFrame(img, res);
        } else {
            pendingImages.put(ts, img);
            evictStalePending();
        }
    }

    private final CameraCaptureSession.CaptureCallback captureCallback = new CameraCaptureSession.CaptureCallback() {
        @Override
        public void onCaptureCompleted(CameraCaptureSession session, CaptureRequest request, TotalCaptureResult result) {
            Long ts = result.get(CaptureResult.SENSOR_TIMESTAMP);
            Integer iso = result.get(CaptureResult.SENSOR_SENSITIVITY);
            Long exp = result.get(CaptureResult.SENSOR_EXPOSURE_TIME);
            Float fd = result.get(CaptureResult.LENS_FOCUS_DISTANCE);
            Integer afState = result.get(CaptureResult.CONTROL_AF_STATE);

            int curIso = iso != null ? iso : 100;
            long curExp = exp != null ? exp : 10_000_000L;
            float curFd = fd != null ? fd : 0f;

            synchronized (expLock) {
                if (!expState.isoLocked && !expState.shutterLocked) {
                    lastAutoIso = curIso;
                    lastAutoExpNs = curExp;
                }
            }

            if (pendingAfTrigger && afState != null) {
                if (afState == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED
                        || afState == CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED) {
                    pendingAfTrigger = false;
                    listener.onLiveFocusLocked(true);
                } else if (afState == CaptureResult.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED) {
                    pendingAfTrigger = false;
                    listener.onLiveFocusLocked(false);
                }
            }

            if (ts != null) {
                Image img = pendingImages.remove(ts);
                if (img != null) {
                    dispatchPairedFrame(img, result);
                } else {
                    pendingResults.put(ts, result);
                    evictStalePending();
                }

                liveFrameCount++;
                if (liveWindowStartNs < 0) liveWindowStartNs = ts;
                liveWindowFrames++;
                long dt = ts - liveWindowStartNs;
                if (dt >= 500_000_000L) {
                    liveMeasuredFps = (liveWindowFrames * 1e9) / (double) dt;
                    liveWindowStartNs = ts;
                    liveWindowFrames = 0;
                    double gpuMs = glPipeline != null ? glPipeline.getLastGpuMs() : 0.0;
                    listener.onLiveMetrics(curIso, curExp, curFd, liveMeasuredFps, gpuMs, activePostRolls.get());
                }
            }
        }
    };

    private void dispatchPairedFrame(Image img, TotalCaptureResult res) {
        synchronized (dispatchLock) {
            if (glPipeline == null || !started) { img.close(); return; }
            Image.Plane[] planes = img.getPlanes();
            if (planes == null || planes.length == 0) { img.close(); return; }

            // 1. Dynamic black level (both raw 2x2 for BurstJob and canonical [R,Gr,Gb,B] for GL)
            System.arraycopy(staticBlackLevelRaw2x2, 0, frameBlRaw2x2, 0, 4);
            float[] dynBl = res.get(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL);
            if (dynBl != null && dynBl.length >= 4) {
                System.arraycopy(dynBl, 0, frameBlRaw2x2, 0, 4);
            }
            mapRaw2x2ToRggb(frameBlRaw2x2, cfaId, frameBlRggb);

            // 2. As-shot neutral
            frameAsn[0] = 0.5f; frameAsn[1] = 1.0f; frameAsn[2] = 0.6f;
            Rational[] ncp = res.get(CaptureResult.SENSOR_NEUTRAL_COLOR_POINT);
            if (ncp != null && ncp.length >= 3) {
                for (int c = 0; c < 3; c++) {
                    frameAsn[c] = (ncp[c] != null && ncp[c].getDenominator() != 0) ? ncp[c].floatValue() : 1.0f;
                }
            } else {
                RggbChannelVector gains = res.get(CaptureResult.COLOR_CORRECTION_GAINS);
                if (gains != null) {
                    float gr = Math.max(0.1f, gains.getRed());
                    float gg = Math.max(0.1f, 0.5f * (gains.getGreenEven() + gains.getGreenOdd()));
                    float gb = Math.max(0.1f, gains.getBlue());
                    frameAsn[0] = gg / gr; frameAsn[1] = 1.0f; frameAsn[2] = gg / gb;
                }
            }

            // 3. Dynamic CCT
            extractColorTransform(res.get(CaptureResult.COLOR_CORRECTION_TRANSFORM), frameDynCct);

            // 4. Noise profile & exposure metadata
            frameNp6[0] = 1e-4f; frameNp6[1] = 1e-6f; frameNp6[2] = 1e-4f;
            frameNp6[3] = 1e-6f; frameNp6[4] = 1e-4f; frameNp6[5] = 1e-6f;
            Pair<Double, Double>[] np = res.get(CaptureResult.SENSOR_NOISE_PROFILE);
            if (np != null && np.length >= 3) {
                for (int c = 0; c < 3; c++) {
                    frameNp6[c * 2] = np[c].first.floatValue();
                    frameNp6[c * 2 + 1] = np[c].second.floatValue();
                }
            }
            Integer isoObj = res.get(CaptureResult.SENSOR_SENSITIVITY);
            Long expObj = res.get(CaptureResult.SENSOR_EXPOSURE_TIME);
            Integer prbObj = res.get(CaptureResult.CONTROL_POST_RAW_SENSITIVITY_BOOST);
            int iso = isoObj != null ? isoObj : 100;
            long expNs = expObj != null ? expObj : 10_000_000L;
            float postRawBoost = (prbObj != null && prbObj > 0) ? (prbObj / 100.0f) : 1.0f;
            double expSec = Math.max(1e-6, expNs / 1e9);
            float sceneBv = (float) (Math.log((apertureF * apertureF) / expSec) / Math.log(2.0)
                    - Math.log(Math.max(1.0, iso / 100.0)) / Math.log(2.0));

            // 5. Color science (Atmosphere WB + EMA)
            colorScience.resolveFrameColor(frameAsn, colorMatrix1, colorMatrix2, frameDynCct,
                    wbMode, wbNaturalStrength, sceneBv, 0.14f, colorParams);

            // 6. Optional 17x13 LSC GainMap (zero per-frame alloc)
            LensShadingMap lscMap = res.get(CaptureResult.STATISTICS_LENS_SHADING_CORRECTION_MAP);
            int lscW = 0, lscH = 0;
            float[] lscArr = null;
            FloatBuffer lscBuf = null;
            if (lscMap != null && lscMap.getColumnCount() >= 2 && lscMap.getRowCount() >= 2) {
                lscW = lscMap.getColumnCount();
                lscH = lscMap.getRowCount();
                int count = lscW * lscH * 4;
                if (reusableLscCap < count) {
                    lscPingPong[0] = ByteBuffer.allocateDirect(count * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
                    lscPingPong[1] = ByteBuffer.allocateDirect(count * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
                    reusableLscCap = count;
                }
                if (frameLscTmp == null || frameLscTmp.length != count) {
                    frameLscTmp = new float[count];
                }
                lscArr = frameLscTmp;
                lscMap.copyGainFactors(lscArr, 0);
                FloatBuffer dst = lscPingPong[lscPingPongIdx];
                lscPingPongIdx = (lscPingPongIdx + 1) & 1;
                dst.position(0);
                dst.put(lscArr, 0, count);
                dst.position(0);
                lscBuf = dst;
            }

            // 7. Push RAW10 frame into 6-slot ref-counted ring pool (~0.6ms memcpy)
            ByteBuffer rawPlaneBuf = planes[0].getBuffer();
            int rawRowStride = planes[0].getRowStride();
            Float resZoom = res.get(CaptureResult.CONTROL_ZOOM_RATIO);
            boolean iszActive = (currentZoom >= 1.99f && resZoom != null && resZoom <= currentZoom * 0.65f);
            if (rawRingPool != null) {
                rawRingPool.pushFrame(
                        rawPlaneBuf, rawRowStride, img.getTimestamp(),
                        iso, expNs, postRawBoost, sceneBv,
                        frameBlRaw2x2, frameNp6, frameAsn, frameDynCct, lscArr, lscW, lscH, iszActive);
            }

            // 8. Request IDR keyframe every 15 frames (0.5s) for tight ring-buffer slicing
            if (videoEncoder != null && (++framesSinceSyncReq >= LIVE_IDR_INTERVAL_FRAMES)) {
                framesSinceSyncReq = 0;
                try {
                    Bundle p = new Bundle();
                    p.putInt(MediaCodec.PARAMETER_KEY_REQUEST_SYNC_FRAME, 0);
                    videoEncoder.setParameters(p);
                } catch (Exception ignored) {}
            }

            // 9. Submit RAW10 to LiveVideoGlPipeline (10-bit HLG10 BT.2408 calibrated preview + HEVC Main10)
            // Align dynamic video exposure to the static cover's spotlight-immune GLOBAL_ROI metering!
            float isoLog = (float) (Math.log(Math.max(100.0, iso) / 100.0) / Math.log(2.0));
            float chromaNr = Math.max(0.20f, Math.min(0.75f, 0.20f + 0.11f * isoLog));
            if (currentZoom >= 1.99f) {
                // Slightly stronger chroma NR for HP3 4-in-1 Remosaic noise under 2.0x ISZ
                chromaNr = Math.min(0.85f, chromaNr + 0.10f);
            }
            float globalScale = (exposurePolicy == 0)
                    ? colorScience.resolveGlobalRoiExposureScaleRaw10(
                            rawPlaneBuf, rawRowStride, img.getWidth(), img.getHeight(), cfaId,
                            frameBlRggb, whiteLevel, colorParams.wbGains, colorParams.camToBt2020,
                            postRawBoost, sceneBv, hdrHeadroomStops > 0.01f, 0.14f)
                    : Math.max(0.5f, postRawBoost);
            // Frozen ColorOS Gallery HLG10-to-UltraHDR midtone calibration (0.38x)
            float exposureGain = 0.38f * globalScale;
            float satScale = 1.00f;

            boolean accepted = glPipeline.submitRawFrame(
                    rawPlaneBuf, rawRowStride, img.getTimestamp(),
                    frameBlRggb, whiteLevel,
                    colorParams.wbGains, colorParams.camToBt2020,
                    lscBuf, lscW, lscH,
                    exposureGain, chromaNr, satScale,
                    img::close);
            if (!accepted) {
                img.close();
            }
        }
    }

    private void evictOldestPendingImage() {
        if (pendingImages.isEmpty()) return;
        long oldest = Long.MAX_VALUE;
        for (Long k : pendingImages.keySet()) if (k < oldest) oldest = k;
        Image old = pendingImages.remove(oldest);
        if (old != null) {
            try { old.close(); } catch (Exception ignored) {}
        }
    }

    private void evictStalePending() {
        while (pendingImages.size() > 3) {
            evictOldestPendingImage();
        }
        if (pendingResults.size() > 8) {
            long oldest = Long.MAX_VALUE;
            for (Long k : pendingResults.keySet()) if (k < oldest) oldest = k;
            pendingResults.remove(oldest);
        }
    }

    private void clearPendingFrames() {
        Iterator<Map.Entry<Long, Image>> it = pendingImages.entrySet().iterator();
        while (it.hasNext()) {
            Image img = it.next().getValue();
            it.remove();
            if (img != null) { try { img.close(); } catch (Exception ignored) {} }
        }
        pendingResults.clear();
    }

    private void closeSessionInternal() {
        if (captureSession != null) {
            try { captureSession.stopRepeating(); } catch (Exception ignored) {}
            try { captureSession.close(); } catch (Exception ignored) {}
            captureSession = null;
        }
        clearPendingFrames();
        if (rawReader != null) { try { rawReader.close(); } catch (Exception ignored) {} rawReader = null; }
        if (yuvStatsReader != null) { try { yuvStatsReader.close(); } catch (Exception ignored) {} yuvStatsReader = null; }
    }

    private void closeCameraInternal() {
        closeSessionInternal();
        if (glPipeline != null) { glPipeline.release(); glPipeline = null; }
        final Raw10RingPool poolToRelease = rawRingPool;
        rawRingPool = null;
        try {
            unpackExecutor.submit(() -> {
                if (poolToRelease != null) poolToRelease.release();
                clearU16Pool();
            }).get(1500, TimeUnit.MILLISECONDS);
        } catch (Throwable t) {
            Log.w(TAG, "Wait for unpackExecutor barrier failed: " + t.getMessage());
            if (poolToRelease != null) poolToRelease.release();
            clearU16Pool();
        }
        if (cameraDevice != null) { try { cameraDevice.close(); } catch (Exception ignored) {} cameraDevice = null; }
    }

    private void clearU16Pool() {
        synchronized (u16PoolLock) {
            while (!u16Pool.isEmpty()) {
                RawPipeNative.nativeFreeDirect(u16Pool.pollFirst());
            }
            u16PoolCap = 0;
        }
    }

    private ByteBuffer acquireU16Buffer(int totalBytes) {
        synchronized (u16PoolLock) {
            if (u16PoolCap != totalBytes) {
                while (!u16Pool.isEmpty()) {
                    RawPipeNative.nativeFreeDirect(u16Pool.pollFirst());
                }
                u16PoolCap = totalBytes;
            }
            ByteBuffer b = u16Pool.pollFirst();
            if (b != null) { b.clear(); return b; }
        }
        ByteBuffer nb = RawPipeNative.nativeAllocDirect(totalBytes);
        return (nb != null) ? nb : ByteBuffer.allocateDirect(totalBytes);
    }

    private void releaseU16Buffers(ByteBuffer[] bufs) {
        if (bufs == null) return;
        synchronized (u16PoolLock) {
            for (ByteBuffer b : bufs) {
                if (b == null) continue;
                if (started && b.capacity() == u16PoolCap && u16Pool.size() < 8) {
                    b.clear();
                    u16Pool.offerLast(b);
                } else {
                    RawPipeNative.nativeFreeDirect(b);
                }
            }
        }
    }

    private static int mapAndroidCfaToId(int cfa) {
        switch (cfa) {
            case CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_RGGB: return 1;
            case CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GRBG: return 2;
            case CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_BGGR: return 3;
            case CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GBRG:
            default: return 0;
        }
    }

    private static void mapRaw2x2ToRggb(float[] raw2x2, int cfaId, float[] outRggb) {
        switch (cfaId & 3) {
            case 0: outRggb[0] = raw2x2[2]; outRggb[1] = raw2x2[3]; outRggb[2] = raw2x2[0]; outRggb[3] = raw2x2[1]; break;
            case 1: outRggb[0] = raw2x2[0]; outRggb[1] = raw2x2[1]; outRggb[2] = raw2x2[2]; outRggb[3] = raw2x2[3]; break;
            case 2: outRggb[0] = raw2x2[1]; outRggb[1] = raw2x2[0]; outRggb[2] = raw2x2[3]; outRggb[3] = raw2x2[2]; break;
            default: outRggb[0] = raw2x2[3]; outRggb[1] = raw2x2[2]; outRggb[2] = raw2x2[1]; outRggb[3] = raw2x2[0]; break;
        }
    }

    private static void extractColorTransform(ColorSpaceTransform cst, float[] out9) {
        Arrays.fill(out9, 0f);
        if (cst == null) return;
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                Rational rat = cst.getElement(c, r);
                out9[r * 3 + c] = (rat != null && rat.getDenominator() != 0) ? rat.floatValue() : 0f;
            }
        }
    }
}
