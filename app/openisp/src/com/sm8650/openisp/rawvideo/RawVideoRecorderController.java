package com.sm8650.openisp.rawvideo;

import android.Manifest;
import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.Context;
import android.content.pm.PackageManager;
import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CameraMetadata;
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
import android.media.MediaMuxer;
import android.media.MediaRecorder;
import android.net.Uri;
import android.os.Environment;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.ParcelFileDescriptor;
import android.os.Process;
import android.provider.MediaStore;
import android.util.Log;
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
import com.sm8650.openisp.pipeline.AssetExtractor;
import com.sm8650.openisp.settings.OpenIspSettings;

import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.text.SimpleDateFormat;
import java.util.Arrays;
import java.util.Collections;
import java.util.Date;
import java.util.Iterator;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executor;
import java.util.concurrent.TimeUnit;

/**
 * Mode 2 Controller: Clean-room RAW-to-GPU 4K 30fps / 24fps 10-bit HLG10 Video Pipeline.
 * Completely isolated from Photo (Camera2Controller) and Native Video (VideoRecorderController).
 *
 * Camera2 Cam 0 (4000x3000 RAW10/RAW_SENSOR + tiny 640x480 YUV 3A stats stream, OIS=ON, EDGE=OFF, NR=OFF)
 *   -> Timestamp-matched TotalCaptureResult (dynamic BLC, LSC 17x13, WB, CCT/CM1-CM2)
 *   -> RawColorScience (Photo-mode HNCS Atmosphere WB + WB_Cam -> Linear BT.2020 + EMA)
 *   -> RawVideoGlPipeline (Adreno 750 GLES 3.2 Full-FP16 Malvar 5x5 + Highlight Recovery + HNCS HLG10)
 *   -> MediaCodec HEVC Main10 (60..240 Mbps) + 48kHz Stereo AAC 256kbps -> MediaMuxer MP4.
 */
public final class RawVideoRecorderController {
    private static final String TAG = "OpenISP_RawVideo";

    private static final int VIDEO_W = 3840;
    private static final int VIDEO_H = 2160;
    private static final int OPEN_GATE_W = 3840;
    private static final int OPEN_GATE_H = 2880;
    private static final int PREV_PORTRAIT_W = 1080;
    private static final int PREV_PORTRAIT_H = 1920;
    private static final int PREV_PORTRAIT_43_W = 1080;
    private static final int PREV_PORTRAIT_43_H = 1440;

    private static final int AUDIO_SAMPLE_RATE = 48000;
    private static final int AUDIO_CHANNELS = 2;
    private static final int AUDIO_BITRATE = 256_000;

    public interface Listener {
        void onRawVideoStatus(String status);
        void onRawVideoStateChanged(boolean recording, String badge);
        void onRawVideoCapabilities(String cameraId, int minIso, int maxIso, long minExpNs, long maxExpNs,
                                    float minZoom, float maxZoom, int minAeComp, int maxAeComp, float aeStepEv);
        void onRawVideoMetrics(int iso, long expNs, float focusDist, double measuredFps,
                               double gpuMs, long elapsedMs, boolean recording);
        void onRawVideoFocusLocked(boolean success);
        void onRawVideoSaved(String summary, Uri uri, String displayName);
    }

    private final Context context;
    private final CameraManager cameraManager;
    private final SurfaceView surfaceView;
    private final Listener listener;
    private final RawColorScience colorScience = new RawColorScience();
    private final RawColorScience.FrameColorParams colorParams = new RawColorScience.FrameColorParams();

    private String cameraId = "0";
    private int requestedFps = 30; // 30
    private int activeFps = 30;
    private boolean openGate = true; // true=4:3 Open Gate (3840x2880, default), false=16:9 (3840x2160)
    private int bitrateMbps = 180;
    private int wbMode = RawColorScience.WB_MODE_ATMOSPHERE;
    private float wbNaturalStrength = 0.50f;
    private volatile float vibrance = 0.0f;
    private volatile float currentZoom = 1.0f;
    private int deviceOrientationDeg = 0;
    private int sensorOrientationDeg = 90;
    private boolean isFrontCamera = false;
    private int targetPrevBufW = PREV_PORTRAIT_W;
    private int targetPrevBufH = PREV_PORTRAIT_H;

    // Sensor static calibration
    private Rect activeArrayRect = new Rect(0, 0, 4000, 3000);
    private int cfaId = 0; // 0=GBRG, 1=RGGB, 2=GRBG, 3=BGGR
    private float whiteLevel = 1023f;
    private final float[] staticBlackLevel = {64f, 64f, 64f, 64f}; // [R, Gr, Gb, B]
    private final float[] colorMatrix1 = new float[9];
    private final float[] colorMatrix2 = new float[9];
    private float apertureF = 1.7f;
    private int minIso = 100;
    private int maxIso = 12800;
    private long minExpNs = 100_000L;
    private long maxExpNs = 41_666_667L;
    private int minAeComp = -12;
    private int maxAeComp = 12;
    private float aeStepEv = 1f / 6f;
    private boolean hasAutoFocus = true;
    private boolean hasOis = false;

    // Selected RAW stream format & size
    private int rawFormat = ImageFormat.RAW10;
    private int rawW = 4000;
    private int rawH = 3000;
    private Range<Integer> activeFpsRange = new Range<>(30, 30);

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
        if (RawVideoRecorderController.this.started && RawVideoRecorderController.this.captureSession != null) {
            updateRepeatingRequest();
        }
    };

    // Threads & Camera2 objects
    private HandlerThread camThread;
    private Handler camHandler;
    private HandlerThread rawImgThread;
    private Handler rawImgHandler;
    private HandlerThread recThread;
    private Handler recHandler;
    private Executor camExecutor;

    private CameraDevice cameraDevice;
    private CameraCaptureSession captureSession;
    private CameraCharacteristics characteristics;
    private ImageReader rawReader;
    private ImageReader yuvStatsReader; // tiny 640x480 YUV keeps Qualcomm CamX 3A/LSC/AWB healthy
    private RawVideoGlPipeline glPipeline;

    // Timestamp pairing between RAW Image & TotalCaptureResult
    private final Object dispatchLock = new Object();
    private final Map<Long, Image> pendingImages = new ConcurrentHashMap<>();
    private final Map<Long, TotalCaptureResult> pendingResults = new ConcurrentHashMap<>();
    private final FloatBuffer[] lscPingPong = new FloatBuffer[4];
    private int lscPingPongIdx = 0;
    private int reusableLscCap = 0;
    private float[] frameLscTmp = null;
    private final float[] frameBl = new float[4];
    private final float[] frameAsn = new float[3];
    private final float[] frameDynCct = new float[9];

    private volatile boolean started = false;
    private volatile boolean surfaceReady = false;
    private volatile int surfaceWidth = 0;
    private volatile int surfaceHeight = 0;
    private volatile boolean isRecording = false;
    private volatile boolean stopRequested = false;
    private volatile int pendingAutoRecordSec = 0;

    // Encoder / Audio / Muxer
    private final Object muxerLock = new Object();
    private MediaCodec videoEncoder;
    private Surface encoderSurface;
    private MediaCodec audioEncoder;
    private AudioRecord audioRecord;
    private MediaMuxer muxer;
    private ParcelFileDescriptor outputPfd;
    private Uri outputUri;
    private String outputDisplayName;

    private Thread videoDrainThread;
    private Thread audioCaptureThread;
    private Thread audioDrainThread;
    private boolean audioEnabled = false;
    private int videoTrackIndex = -1;
    private int audioTrackIndex = -1;
    private boolean muxerStarted = false;

    private volatile int encodedFrameCount = 0;
    private volatile long encodedBytes = 0;
    private volatile long firstVideoPtsUs = -1;
    private volatile long lastVideoPtsUs = -1;
    private volatile long firstAudioPtsUs = -1;
    private volatile long recordStartWallMs = 0;
    private volatile boolean isStartingRecording = false;

    // Telemetry
    private int liveFrameCount = 0;
    private int droppedFrames = 0;
    private long liveWindowStartNs = -1;
    private int liveWindowFrames = 0;
    private double liveMeasuredFps = 0.0;
    private int recCaptureCount = 0;
    private long recFirstSensorTsNs = -1;
    private long recLastSensorTsNs = -1;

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
                        initGlAndOpenSession();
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
                camHandler.post(RawVideoRecorderController.this::initGlAndOpenSession);
            }
        }

        @Override
        public void surfaceDestroyed(SurfaceHolder holder) {
            surfaceReady = false;
            surfaceWidth = 0;
            surfaceHeight = 0;
        }
    };

    public RawVideoRecorderController(Context ctx, SurfaceView sv, Listener l) {
        this.context = ctx.getApplicationContext();
        this.cameraManager = (CameraManager) ctx.getSystemService(Context.CAMERA_SERVICE);
        this.surfaceView = sv;
        this.listener = l;
    }

    public void setCameraId(String camId) {
        this.cameraId = (camId == null || camId.isEmpty()) ? "0" : camId;
    }

    public void setRequestedFps(int fps) {
        // Meizu 21 CamX HAL crashes (onError=4) if [24,24] or [14,24] is requested on RAW10 4000x3000.
        // Lock RAW10 stream to native rock-solid 30fps.
        this.requestedFps = 30;
        this.activeFps = 30;
    }

    public int getRequestedFps() { return requestedFps; }

    public void setOpenGate(boolean enabled) {
        if (isRecording) return;
        boolean changed = (this.openGate != enabled);
        this.openGate = enabled;
        if (changed && started && camHandler != null) {
            camHandler.post(() -> {
                // Camera2 RAW10 4000x3000 stream stays untouched -> zero CamX HAL onError=4!
                // Only swap the GPU crop pipeline and update SurfaceView aspect ratio.
                updateTargetPreviewSize();
                applySurfaceLayout();
                Surface displaySurface = surfaceView.getHolder().getSurface();
                if (displaySurface == null || !displaySurface.isValid()) return;
                synchronized (dispatchLock) {
                    if (glPipeline != null) {
                        glPipeline.release();
                        glPipeline = null;
                    }
                    int outW = getTargetOutW();
                    int outH = getTargetOutH();
                    RawVideoGlPipeline nextPipe = new RawVideoGlPipeline(
                            outW, outH, rawW, rawH,
                            rawFormat == ImageFormat.RAW10, cfaId,
                            sensorOrientationDeg, isFrontCamera);
                    int pw = surfaceWidth > 0 ? surfaceWidth : targetPrevBufW;
                    int ph = surfaceHeight > 0 ? surfaceHeight : targetPrevBufH;
                    if (nextPipe.init(displaySurface, pw, ph)) {
                        nextPipe.setVibrance(vibrance);
                        glPipeline = nextPipe;
                        String fmtTag = (rawFormat == ImageFormat.RAW10) ? "RAW10" : "RAW16";
                        String resTag = openGate ? ("OG " + outW + "x" + outH) : ("4K" + activeFps);
                        String dynTag = hdrHlg ? "HLG10" : "SDR H264";
                        listener.onRawVideoStateChanged(false, resTag + " " + dynTag + " · " + bitrateMbps + "M");
                        listener.onRawVideoStatus(fmtTag + " " + resTag + " " + dynTag + " · " + bitrateMbps + "Mbps");
                    } else {
                        Log.e(TAG, "setOpenGate: failed to re-init RawVideoGlPipeline");
                    }
                }
            });
        }
    }

    public boolean isOpenGate() { return openGate; }

    private volatile boolean hdrHlg = true;

    public boolean isHdrHlg() { return hdrHlg; }

    public void setHdrHlg(boolean enabled) {
        if (this.hdrHlg == enabled) return;
        if (isRecording || isStartingRecording) return;
        this.hdrHlg = enabled;
        if (started && listener != null) {
            int outW = getTargetOutW();
            int outH = getTargetOutH();
            String fmtTag = (rawFormat == ImageFormat.RAW10) ? "RAW10" : "RAW16";
            String resTag = openGate ? ("OG " + outW + "x" + outH) : ("4K" + activeFps);
            String dynTag = hdrHlg ? "HLG10" : "SDR H264";
            listener.onRawVideoStateChanged(false, resTag + " " + dynTag + " · " + bitrateMbps + "M");
            listener.onRawVideoStatus(fmtTag + " " + resTag + " " + dynTag + " · " + bitrateMbps + "Mbps");
        }
    }

    private void updateTargetPreviewSize() {
        boolean swapAxes = (sensorOrientationDeg == 90 || sensorOrientationDeg == 270);
        int pw = openGate ? PREV_PORTRAIT_43_W : PREV_PORTRAIT_W;
        int ph = openGate ? PREV_PORTRAIT_43_H : PREV_PORTRAIT_H;
        targetPrevBufW = swapAxes ? pw : ph;
        targetPrevBufH = swapAxes ? ph : pw;
    }

    private int getTargetOutW() {
        int want = openGate ? OPEN_GATE_W : VIDEO_W;
        return Math.min(want, rawW & ~15);
    }

    private int getTargetOutH() {
        int want = openGate ? OPEN_GATE_H : VIDEO_H;
        return Math.min(want, rawH & ~15);
    }

    public void setBitrateMbps(int mbps) {
        this.bitrateMbps = Math.max(20, Math.min(240, mbps));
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
        if ("3".equals(cameraId)) {
            this.currentZoom = 1.0f;
            return;
        }
        float snapped = (z >= 1.5f) ? 2.0f : 1.0f;
        if (Math.abs(snapped - this.currentZoom) < 0.01f) return;
        this.currentZoom = snapped;
        if (glPipeline != null) glPipeline.resetNpuTemporal();
        Log.i(TAG, "OPENISP_RAWVIDEO_ZOOM zoom=" + snapped + " isz=" + (snapped >= 1.99f));
        if (camHandler != null) camHandler.post(this::updateRepeatingRequest);
    }

    public void switchCamera(String targetCamId, float zoom) {
        if (isRecording || isStartingRecording) return;
        String nextId = (targetCamId == null || targetCamId.isEmpty()) ? "0" : targetCamId;
        if (nextId.equals(this.cameraId)) {
            setZoom(zoom);
            return;
        }
        this.cameraId = nextId;
        this.currentZoom = "3".equals(nextId) ? 1.0f : (zoom >= 1.5f ? 2.0f : 1.0f);
        Log.i(TAG, "OPENISP_RAWVIDEO_SWITCH cam=" + nextId + " zoom=" + this.currentZoom);
        if (started && camHandler != null) {
            camHandler.post(() -> {
                colorScience.resetTemporalState();
                closeCameraInternal();
                openCameraInternal();
            });
        }
    }

    public void setDeviceOrientationDeg(int deg) {
        this.deviceOrientationDeg = deg;
    }

    public void setPendingAutoRecordSec(int sec) {
        this.pendingAutoRecordSec = Math.max(0, Math.min(30, sec));
    }

    public boolean isRecording() { return isRecording; }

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
            if (sensorOrientationDeg == 90) {
                sx = v; sy = 1.0f - u;
            } else if (sensorOrientationDeg == 270) {
                sx = 1.0f - v; sy = isFrontCamera ? (1.0f - u) : u;
            } else if (sensorOrientationDeg == 180) {
                sx = 1.0f - u; sy = 1.0f - v;
            } else {
                sx = u; sy = v;
            }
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
        stopRequested = false;
        colorScience.resetTemporalState();

        camThread = new HandlerThread("OpenISP-RawVideoCam", Process.THREAD_PRIORITY_URGENT_DISPLAY);
        camThread.start();
        camHandler = new Handler(camThread.getLooper());
        camExecutor = r -> { if (camHandler != null) camHandler.post(r); };

        rawImgThread = new HandlerThread("OpenISP-RawVideoImg", Process.THREAD_PRIORITY_URGENT_DISPLAY);
        rawImgThread.start();
        rawImgHandler = new Handler(rawImgThread.getLooper());

        recThread = new HandlerThread("OpenISP-RawVideoRec", Process.THREAD_PRIORITY_DEFAULT);
        recThread.start();
        recHandler = new Handler(recThread.getLooper());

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
        if (isRecording || isStartingRecording) {
            if (recHandler != null) {
                CountDownLatch recLatch = new CountDownLatch(1);
                recHandler.post(() -> {
                    try { stopRecordingInternal(); } finally { recLatch.countDown(); }
                });
                try { recLatch.await(3000, TimeUnit.MILLISECONDS); } catch (InterruptedException ignored) {}
            } else {
                stopRecordingInternal();
            }
        }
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
                    closeCameraInternal();
                } finally {
                    latch.countDown();
                }
            });
            try { latch.await(2000, TimeUnit.MILLISECONDS); } catch (InterruptedException ignored) {}
        }
        if (recThread != null) {
            recThread.quitSafely();
            try { recThread.join(1500); } catch (InterruptedException ignored) {}
            recThread = null;
            recHandler = null;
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

    public void toggleRecording() {
        if (recHandler == null) return;
        if (isRecording) recHandler.post(this::stopRecordingInternal);
        else if (!isStartingRecording) recHandler.post(this::startRecordingInternal);
    }

    public void stopRecording() {
        if (recHandler == null || (!isRecording && !isStartingRecording)) return;
        recHandler.post(this::stopRecordingInternal);
    }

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
            updateTargetPreviewSize();

            Rect aa = characteristics.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE);
            if (aa != null) activeArrayRect = aa;

            Integer cfa = characteristics.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT);
            cfaId = mapAndroidCfaToId(cfa != null ? cfa : CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GBRG);

            Integer wl = characteristics.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL);
            whiteLevel = (wl != null && wl > 0) ? wl.floatValue() : 1023f;

            BlackLevelPattern blp = characteristics.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN);
            if (blp != null) {
                float[] rawBl = new float[4];
                for (int r = 0; r < 2; r++) {
                    for (int c = 0; c < 2; c++) {
                        rawBl[r * 2 + c] = blp.getOffsetForIndex(c, r);
                    }
                }
                mapRaw2x2ToRggb(rawBl, cfaId, staticBlackLevel);
            }

            extractColorTransform(characteristics.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM1), colorMatrix1);
            extractColorTransform(characteristics.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM2), colorMatrix2);

            float[] apertures = characteristics.get(CameraCharacteristics.LENS_INFO_AVAILABLE_APERTURES);
            if (apertures != null && apertures.length > 0 && apertures[0] > 0.5f) {
                apertureF = apertures[0];
            }

            Range<Integer> isoRange = characteristics.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE);
            if (isoRange != null) {
                minIso = Math.max(50, isoRange.getLower());
                maxIso = Math.max(minIso, isoRange.getUpper());
            }
            Range<Long> expRange = characteristics.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE);
            if (expRange != null) {
                minExpNs = Math.max(20_000L, expRange.getLower());
                maxExpNs = Math.min(41_666_667L, expRange.getUpper());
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
            int[] oisModes = characteristics.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION);
            hasOis = false;
            if (oisModes != null) {
                for (int m : oisModes) {
                    if (m == CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_ON) {
                        hasOis = true;
                        break;
                    }
                }
            }

            selectRawFormatAndSize();
            resolveFpsRange();

            float maxZ = "3".equals(cameraId) ? 1.0f : 2.0f;
            listener.onRawVideoCapabilities(cameraId, minIso, maxIso, minExpNs, maxExpNs,
                    1.0f, maxZ, minAeComp, maxAeComp, aeStepEv);

            applySurfaceLayout();

            cameraManager.openCamera(cameraId, new CameraDevice.StateCallback() {
                @Override
                public void onOpened(CameraDevice camera) {
                    cameraDevice = camera;
                    if (!started) {
                        camera.close();
                        cameraDevice = null;
                        return;
                    }
                    if (surfaceReady && surfaceWidth == targetPrevBufW && surfaceHeight == targetPrevBufH) {
                        initGlAndOpenSession();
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
                    Log.e(TAG, "RAW CameraDevice onError=" + error + " activeFps=" + activeFps);
                    camera.close();
                    cameraDevice = null;
                    if (started && activeFps != 30) {
                        Log.w(TAG, "Falling back RAW video from " + activeFps + "fps to 30fps after HAL error " + error);
                        requestedFps = 30;
                        activeFps = 30;
                        listener.onRawVideoStatus("CamX 24fps RAW unsupported -> 4K30");
                        camHandler.postDelayed(() -> {
                            if (started) openCameraInternal();
                        }, 300L);
                    } else {
                        listener.onRawVideoStatus("RAW camera error: " + error);
                    }
                }
            }, camHandler);
        } catch (SecurityException se) {
            listener.onRawVideoStatus("CAMERA permission missing");
        } catch (Exception e) {
            Log.e(TAG, "openCameraInternal failed", e);
            listener.onRawVideoStatus("Open RAW camera failed: " + e.getMessage());
        }
    }

    private void selectRawFormatAndSize() {
        StreamConfigurationMap map = characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
        if (map == null) return;

        Size bestRaw10 = pickBestRawSize(map, ImageFormat.RAW10);
        long durRaw10 = bestRaw10 != null ? map.getOutputMinFrameDuration(ImageFormat.RAW10, bestRaw10) : -1;
        long stallRaw10 = bestRaw10 != null ? map.getOutputStallDuration(ImageFormat.RAW10, bestRaw10) : -1;

        Size bestRaw16 = pickBestRawSize(map, ImageFormat.RAW_SENSOR);
        long durRaw16 = bestRaw16 != null ? map.getOutputMinFrameDuration(ImageFormat.RAW_SENSOR, bestRaw16) : -1;
        long stallRaw16 = bestRaw16 != null ? map.getOutputStallDuration(ImageFormat.RAW_SENSOR, bestRaw16) : -1;

        Log.i(TAG, String.format(Locale.US,
                "OPENISP_RAW_VIDEO_PROBE cam=%s cfa=%d wl=%.0f bl=[%.1f,%.1f,%.1f,%.1f] "
                        + "RAW10=%s(minDur=%.2fms,stall=%.2fms) RAW16=%s(minDur=%.2fms,stall=%.2fms)",
                cameraId, cfaId, whiteLevel,
                staticBlackLevel[0], staticBlackLevel[1], staticBlackLevel[2], staticBlackLevel[3],
                bestRaw10 != null ? bestRaw10.toString() : "none", durRaw10 / 1e6, stallRaw10 / 1e6,
                bestRaw16 != null ? bestRaw16.toString() : "none", durRaw16 / 1e6, stallRaw16 / 1e6));

        // Prefer RAW10 (37.5% less bandwidth than RAW16) when >= 3840x2160 and zero stall
        if (bestRaw10 != null && bestRaw10.getWidth() >= VIDEO_W && bestRaw10.getHeight() >= VIDEO_H
                && stallRaw10 == 0) {
            rawFormat = ImageFormat.RAW10;
            rawW = bestRaw10.getWidth();
            rawH = bestRaw10.getHeight();
        } else if (bestRaw16 != null) {
            rawFormat = ImageFormat.RAW_SENSOR;
            rawW = bestRaw16.getWidth();
            rawH = bestRaw16.getHeight();
        } else if (bestRaw10 != null) {
            rawFormat = ImageFormat.RAW10;
            rawW = bestRaw10.getWidth();
            rawH = bestRaw10.getHeight();
        }
    }

    private static Size pickBestRawSize(StreamConfigurationMap map, int fmt) {
        Size[] sizes = map.getOutputSizes(fmt);
        if (sizes == null || sizes.length == 0) return null;
        Size best = null;
        for (Size s : sizes) {
            if (s.getWidth() >= VIDEO_W && s.getHeight() >= VIDEO_H) {
                // Pick smallest RAW size >= 3840x2160 (typically 4000x3000)
                if (best == null || (long) s.getWidth() * s.getHeight() < (long) best.getWidth() * best.getHeight()) {
                    best = s;
                }
            }
        }
        return best != null ? best : sizes[0];
    }

    private void resolveFpsRange() {
        Range<Integer>[] ranges = characteristics != null
                ? characteristics.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
                : null;
        Range<Integer> exact = new Range<>(requestedFps, requestedFps);
        Range<Integer> fallback = new Range<>(30, 30);
        boolean foundExact = false;
        if (ranges != null) {
            if (requestedFps == 24) {
                // CamX HAL rejects fixed [24,24] on RAW10; prefer variable [*,24] (e.g. [14,24])
                for (Range<Integer> r : ranges) {
                    if (r.getUpper() == 24 && r.getLower() < 24) {
                        exact = r;
                        foundExact = true;
                        break;
                    }
                }
            }
            if (!foundExact) {
                for (Range<Integer> r : ranges) {
                    if (r.getLower() == requestedFps && r.getUpper() == requestedFps) {
                        exact = r;
                        foundExact = true;
                        break;
                    }
                }
            }
            if (!foundExact) {
                for (Range<Integer> r : ranges) {
                    if (r.getUpper() == requestedFps) {
                        fallback = r;
                        break;
                    }
                }
            }
        }
        activeFpsRange = foundExact ? exact : fallback;
        activeFps = activeFpsRange.getUpper();
        Log.i(TAG, "OPENISP_RAW_VIDEO_FPS req=" + requestedFps + " activeRange=" + activeFpsRange
                + " exact=" + foundExact);
    }

    private void initGlAndOpenSession() {
        if (cameraDevice == null || !surfaceReady || camExecutor == null) return;
        Surface displaySurface = surfaceView.getHolder().getSurface();
        if (displaySurface == null || !displaySurface.isValid()) return;

        closeSessionInternal();
        if (glPipeline != null) {
            glPipeline.release();
            glPipeline = null;
        }

        try {
            int outW = getTargetOutW();
            int outH = getTargetOutH();
            glPipeline = new RawVideoGlPipeline(
                    outW, outH, rawW, rawH,
                    rawFormat == ImageFormat.RAW10, cfaId,
                    sensorOrientationDeg, isFrontCamera);
            int pw = surfaceWidth > 0 ? surfaceWidth : targetPrevBufW;
            int ph = surfaceHeight > 0 ? surfaceHeight : targetPrevBufH;
            if (!glPipeline.init(displaySurface, pw, ph)) {
                throw new IllegalStateException("RawVideoGlPipeline init failed");
            }
            glPipeline.setVibrance(vibrance);
            // Stop-loss: Open Gate NPU video denoising disabled by default (see reports/video_denoise_phase2_train.md §5).

            rawReader = ImageReader.newInstance(rawW, rawH, rawFormat, 10);
            rawReader.setOnImageAvailableListener(this::onRawImageAvailable, rawImgHandler);

            // Lightweight 640x480 YUV stream keeps Qualcomm CamX 3A/AWB/LSC running smoothly at 30/24fps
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
                            droppedFrames = 0;
                            liveWindowStartNs = -1;
                            liveWindowFrames = 0;
                            Log.i(TAG, "OPENISP_RAW_VIDEO_SESSION_OK cam=" + cameraId
                                    + " fmt=" + (rawFormat == ImageFormat.RAW10 ? "RAW10" : "RAW16")
                                    + " " + rawW + "x" + rawH + " fps=" + activeFpsRange
                                    + " 10bitGL=" + glPipeline.isTenBitActive()
                                    + " hlgExt=" + glPipeline.hasHlgColorspace());
                            updateRepeatingRequest();
                            String fmtTag = (rawFormat == ImageFormat.RAW10) ? "RAW10" : "RAW16";
                            String resTag = openGate ? ("OG " + outW + "x" + outH) : ("4K" + activeFps);
                            String dynTag = hdrHlg ? "HLG10" : "SDR H264";
                            listener.onRawVideoStateChanged(false,
                                    resTag + " " + dynTag + " · " + bitrateMbps + "M");
                            listener.onRawVideoStatus(fmtTag + " " + resTag + " " + dynTag + " · " + bitrateMbps + "Mbps");

                            if (pendingAutoRecordSec > 0) {
                                int sec = pendingAutoRecordSec;
                                pendingAutoRecordSec = 0;
                                Handler rh = recHandler;
                                if (rh != null) {
                                    rh.postDelayed(() -> {
                                        if (started && !isRecording && !isStartingRecording) {
                                            Log.i(TAG, "AUTO_RAW_RECORD starting for " + sec + "s");
                                            startRecordingInternal();
                                            rh.postDelayed(() -> {
                                                if (isRecording) {
                                                    Log.i(TAG, "AUTO_RAW_RECORD stopping after " + sec + "s");
                                                    stopRecordingInternal();
                                                }
                                            }, sec * 1000L);
                                        }
                                    }, 1800L);
                                }
                            }
                        }

                        @Override
                        public void onConfigureFailed(CameraCaptureSession session) {
                            Log.e(TAG, "OPENISP_RAW_VIDEO_SESSION_FAIL cam=" + cameraId);
                            listener.onRawVideoStatus("RAW video session configure failed");
                        }
                    });
            sc.setSessionParameters(sessionParams.build());
            cameraDevice.createCaptureSession(sc);
        } catch (Exception e) {
            Log.e(TAG, "initGlAndOpenSession failed", e);
            listener.onRawVideoStatus("RAW video init failed: " + e.getMessage());
        }
    }

    private void applyRawControls(CaptureRequest.Builder b) {
        b.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO);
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

        // Pure optical OIS (zero crop, works on RAW); request 17x13 LSC GainMap every frame
        b.set(CaptureRequest.CONTROL_ZOOM_RATIO, "3".equals(cameraId) ? 1.0f : currentZoom);
        b.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF);
        b.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE,
                hasOis ? CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_ON
                       : CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_OFF);
        b.set(CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE, CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE_ON);

        // Disable all OEM ISP processing
        b.set(CaptureRequest.EDGE_MODE, CaptureRequest.EDGE_MODE_OFF);
        b.set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_OFF);
        b.set(CaptureRequest.HOT_PIXEL_MODE, CaptureRequest.HOT_PIXEL_MODE_OFF);
        b.set(CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE, CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE_OFF);

        ExposureControlState st;
        synchronized (expLock) {
            st = expState.copy();
        }
        if (st.isoLocked || st.shutterLocked) {
            b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF);
            int targetIso = st.isoLocked ? st.manualIso : lastAutoIso;
            long targetExp = st.shutterLocked ? st.manualExpNs : lastAutoExpNs;
            long frameDurNs = 1_000_000_000L / Math.max(1, activeFps);
            targetExp = Math.max(minExpNs, Math.min(Math.min(maxExpNs, frameDurNs), targetExp));
            targetIso = Math.max(minIso, Math.min(maxIso, targetIso));
            b.set(CaptureRequest.SENSOR_SENSITIVITY, targetIso);
            b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, targetExp);
            b.set(CaptureRequest.SENSOR_FRAME_DURATION, frameDurNs);
        } else {
            b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON);
            int aeComp = st.evLocked ? Math.max(minAeComp, Math.min(maxAeComp, Math.round(st.manualEv / aeStepEv))) : 0;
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
            if (hasAutoFocus) {
                b.set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_START);
            }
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
            evictStalePending();
            if (!pendingImages.isEmpty()) {
                Long oldestTs = pendingImages.keySet().iterator().next();
                Image old = pendingImages.remove(oldestTs);
                if (old != null) {
                    try { old.close(); } catch (Exception ignored) {}
                }
            }
            return;
        } catch (Throwable t) {
            return;
        }
        if (img == null) return;
        if (!started || glPipeline == null) {
            img.close();
            return;
        }
        long ts = img.getTimestamp();
        TotalCaptureResult res = pendingResults.remove(ts);
        if (res != null) {
            dispatchPairedFrame(img, res);
        } else {
            pendingImages.put(ts, img);
            evictStalePending();
        }
    }

    private final CameraCaptureSession.CaptureCallback captureCallback =
            new CameraCaptureSession.CaptureCallback() {
        @Override
        public void onCaptureCompleted(CameraCaptureSession session,
                                       CaptureRequest request,
                                       TotalCaptureResult result) {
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
                    listener.onRawVideoFocusLocked(true);
                } else if (afState == CaptureResult.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED) {
                    pendingAfTrigger = false;
                    listener.onRawVideoFocusLocked(false);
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

                // Live FPS telemetry
                liveFrameCount++;
                if (liveWindowStartNs < 0) liveWindowStartNs = ts;
                liveWindowFrames++;
                long dt = ts - liveWindowStartNs;
                if (dt >= 500_000_000L) {
                    liveMeasuredFps = (liveWindowFrames * 1e9) / (double) dt;
                    liveWindowStartNs = ts;
                    liveWindowFrames = 0;
                    double gpuMs = glPipeline != null ? glPipeline.getLastGpuMs() : 0.0;
                    long elapsedMs = isRecording ? (System.currentTimeMillis() - recordStartWallMs) : 0L;
                    listener.onRawVideoMetrics(curIso, curExp, curFd, liveMeasuredFps, gpuMs, elapsedMs, isRecording);
                }

                if (isRecording) {
                    recCaptureCount++;
                    if (recFirstSensorTsNs < 0) recFirstSensorTsNs = ts;
                    recLastSensorTsNs = ts;
                }

                if (liveFrameCount == 1 || liveFrameCount % 60 == 0) {
                    double gpuMs = glPipeline != null ? glPipeline.getLastGpuMs() : 0.0;
                    double npuMs = glPipeline != null ? glPipeline.getLastNpuMs() : 0.0;
                    String npuMode = glPipeline != null ? glPipeline.getNpuMemInfo() : "DISABLED";
                    Log.i(TAG, String.format(Locale.US,
                            "OPENISP_RAW_VIDEO_FRAME #%d fps=%.2f gpu=%.2fms npu=%.2fms[%s] drop=%d iso=%d exp=%.2fms cct=%.0fK->%.0fK matSrc=%d enc=%d",
                            liveFrameCount, liveMeasuredFps, gpuMs, npuMs, npuMode, droppedFrames, curIso, curExp / 1e6,
                            colorParams.awbCctK, colorParams.finalCctK, colorParams.matrixSource, encodedFrameCount));
                }
            }
        }
    };

    private void dispatchPairedFrame(Image img, TotalCaptureResult res) {
        synchronized (dispatchLock) {
            if (glPipeline == null || !started) {
                img.close();
                return;
            }
            Image.Plane[] planes = img.getPlanes();
            if (planes == null || planes.length == 0) {
                img.close();
                return;
            }

            // 1. Dynamic black level -> [R, Gr, Gb, B] (zero per-frame alloc)
            System.arraycopy(staticBlackLevel, 0, frameBl, 0, 4);
            float[] dynBl = res.get(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL);
            if (dynBl != null && dynBl.length >= 4) {
                mapRaw2x2ToRggb(dynBl, cfaId, frameBl);
            }

            // 2. As-shot neutral from COLOR_CORRECTION_GAINS
            frameAsn[0] = 0.5f; frameAsn[1] = 1.0f; frameAsn[2] = 0.6f;
            RggbChannelVector gains = res.get(CaptureResult.COLOR_CORRECTION_GAINS);
            if (gains != null) {
                float gr = Math.max(0.1f, gains.getRed());
                float gg = Math.max(0.1f, 0.5f * (gains.getGreenEven() + gains.getGreenOdd()));
                float gb = Math.max(0.1f, gains.getBlue());
                frameAsn[0] = gg / gr;
                frameAsn[1] = 1.0f;
                frameAsn[2] = gg / gb;
            }

            // 3. Dynamic COLOR_CORRECTION_TRANSFORM
            extractColorTransform(res.get(CaptureResult.COLOR_CORRECTION_TRANSFORM), frameDynCct);

            // 4. Scene BV & ISO-adaptive chroma-only NR
            Integer isoObj = res.get(CaptureResult.SENSOR_SENSITIVITY);
            Long expObj = res.get(CaptureResult.SENSOR_EXPOSURE_TIME);
            int iso = isoObj != null ? isoObj : 100;
            long expNs = expObj != null ? expObj : 10_000_000L;
            double expSec = Math.max(1e-6, expNs / 1e9);
            float sceneBv = (float) (Math.log((apertureF * apertureF) / expSec) / Math.log(2.0)
                    - Math.log(Math.max(1.0, iso / 100.0)) / Math.log(2.0));

            // 5. Resolve HNCS Atmosphere WB + WB_Cam -> Linear BT.2020 with EMA smoothing
            colorScience.resolveFrameColor(frameAsn, colorMatrix1, colorMatrix2, frameDynCct,
                    wbMode, wbNaturalStrength, sceneBv, 0.14f, colorParams);

            // 6. Optional 17x13 LSC GainMap (2-slot ping-pong buffer safe for 2 in-flight frames)
            LensShadingMap lscMap = res.get(CaptureResult.STATISTICS_LENS_SHADING_CORRECTION_MAP);
            int lscW = 0, lscH = 0;
            FloatBuffer lscBuf = null;
            if (lscMap != null && lscMap.getColumnCount() >= 2 && lscMap.getRowCount() >= 2) {
                lscW = lscMap.getColumnCount();
                lscH = lscMap.getRowCount();
                int count = lscW * lscH * 4;
                if (reusableLscCap < count) {
                    for (int i = 0; i < lscPingPong.length; i++) {
                        lscPingPong[i] = ByteBuffer.allocateDirect(count * 4)
                                .order(ByteOrder.nativeOrder()).asFloatBuffer();
                    }
                    reusableLscCap = count;
                }
                if (frameLscTmp == null || frameLscTmp.length < count) {
                    frameLscTmp = new float[count];
                }
                FloatBuffer dst = lscPingPong[lscPingPongIdx];
                lscPingPongIdx = (lscPingPongIdx + 1) & (lscPingPong.length - 1);
                lscMap.copyGainFactors(frameLscTmp, 0);
                dst.position(0);
                dst.put(frameLscTmp, 0, count);
                dst.position(0);
                lscBuf = dst;
            }

            // ISO-adaptive chroma-only bilateral NR (luma 100% untouched)
            float isoLog = (float) (Math.log(Math.max(100.0, iso) / 100.0) / Math.log(2.0));
            float chromaNr = Math.max(0.20f, Math.min(0.75f, 0.20f + 0.11f * isoLog));
            if (currentZoom >= 1.99f) {
                // Slightly stronger chroma NR for HP3 4-in-1 Remosaic noise under 2.0x ISZ
                chromaNr = Math.min(0.85f, chromaNr + 0.10f);
            }
            // BT.2408 HLG10 OLED-tuned anchor: 18% mid-gray -> ~0.084 linear (HLG 50%), diffuse white -> ~0.30 (HLG 77%)
            float exposureGain = 0.56f;
            float satScale = 1.00f;

            boolean accepted = glPipeline.submitRawFrame(
                    planes[0].getBuffer(),
                    planes[0].getRowStride(),
                    img.getTimestamp(),
                    frameBl, whiteLevel,
                    colorParams.wbGains,
                    colorParams.camToBt2020,
                    lscBuf, lscW, lscH,
                    exposureGain, chromaNr, satScale,
                    img::close);
            if (!accepted) {
                droppedFrames++;
                img.close();
            }
        }
    }

    private void evictStalePending() {
        if (pendingImages.size() > 6) {
            long oldest = Long.MAX_VALUE;
            for (Long k : pendingImages.keySet()) if (k < oldest) oldest = k;
            Image old = pendingImages.remove(oldest);
            if (old != null) {
                droppedFrames++;
                old.close();
            }
        }
        if (pendingResults.size() > 10) {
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
            if (img != null) {
                try { img.close(); } catch (Exception ignored) {}
            }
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
        if (rawReader != null) {
            try { rawReader.close(); } catch (Exception ignored) {}
            rawReader = null;
        }
        if (yuvStatsReader != null) {
            try { yuvStatsReader.close(); } catch (Exception ignored) {}
            yuvStatsReader = null;
        }
    }

    private void closeCameraInternal() {
        closeSessionInternal();
        if (glPipeline != null) {
            glPipeline.release();
            glPipeline = null;
        }
        if (cameraDevice != null) {
            try { cameraDevice.close(); } catch (Exception ignored) {}
            cameraDevice = null;
        }
    }

    // ==================== HEVC Main10 + 48kHz Stereo AAC Recording ====================

    private void startRecordingInternal() {
        if (isRecording || isStartingRecording || glPipeline == null || captureSession == null) return;
        isStartingRecording = true;
        stopRequested = false;
        recCaptureCount = 0;
        recFirstSensorTsNs = -1;
        recLastSensorTsNs = -1;
        encodedFrameCount = 0;
        encodedBytes = 0;
        firstVideoPtsUs = -1;
        lastVideoPtsUs = -1;
        firstAudioPtsUs = -1;
        synchronized (muxerLock) {
            videoTrackIndex = -1;
            audioTrackIndex = -1;
            muxerStarted = false;
        }
        releaseEncoderResources();

        try {
            int outW = getTargetOutW();
            int outH = getTargetOutH();
            final boolean useHdrHlg = hdrHlg;
            final String mime = useHdrHlg ? MediaFormat.MIMETYPE_VIDEO_HEVC : MediaFormat.MIMETYPE_VIDEO_AVC;
            MediaFormat vFmt = MediaFormat.createVideoFormat(mime, outW, outH);
            vFmt.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface);
            vFmt.setInteger(MediaFormat.KEY_BIT_RATE, bitrateMbps * 1_000_000);
            vFmt.setInteger(MediaFormat.KEY_FRAME_RATE, activeFps);
            vFmt.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1);
            if (useHdrHlg) {
                vFmt.setInteger(MediaFormat.KEY_PROFILE, MediaCodecInfo.CodecProfileLevel.HEVCProfileMain10);
                vFmt.setInteger(MediaFormat.KEY_COLOR_STANDARD, MediaFormat.COLOR_STANDARD_BT2020);
                vFmt.setInteger(MediaFormat.KEY_COLOR_TRANSFER, MediaFormat.COLOR_TRANSFER_HLG);
                vFmt.setInteger(MediaFormat.KEY_COLOR_RANGE, MediaFormat.COLOR_RANGE_LIMITED);
            } else {
                vFmt.setInteger(MediaFormat.KEY_PROFILE, MediaCodecInfo.CodecProfileLevel.AVCProfileHigh);
                vFmt.setInteger(MediaFormat.KEY_COLOR_STANDARD, MediaFormat.COLOR_STANDARD_BT709);
                vFmt.setInteger(MediaFormat.KEY_COLOR_TRANSFER, MediaFormat.COLOR_TRANSFER_SDR_VIDEO);
                vFmt.setInteger(MediaFormat.KEY_COLOR_RANGE, MediaFormat.COLOR_RANGE_LIMITED);
            }
            // Realtime priority + 2x operating rate hint so Qualcomm Venus VPU & DDR clocks boost from frame 1
            vFmt.setInteger(MediaFormat.KEY_PRIORITY, 0);
            vFmt.setInteger(MediaFormat.KEY_OPERATING_RATE, activeFps * 2);

            videoEncoder = MediaCodec.createEncoderByType(mime);
            videoEncoder.configure(vFmt, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
            encoderSurface = videoEncoder.createInputSurface();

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
                } catch (Exception ae) {
                    Log.w(TAG, "Audio setup failed, recording video-only: " + ae.getMessage());
                    releaseAudioResources();
                    audioEnabled = false;
                }
            }

            String ts = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
            String fileDynTag = useHdrHlg ? "HLG" : "SDR_H264";
            String lensTag = "3".equals(cameraId) ? "UW_" : "";
            outputDisplayName = openGate
                    ? String.format(Locale.US, "OPENISP_%sOG43_%dfps_%s_%dM_%s.mp4", lensTag, activeFps, fileDynTag, bitrateMbps, ts)
                    : String.format(Locale.US, "OPENISP_%sRAW_4K%d_%s_%dM_%s.mp4", lensTag, activeFps, fileDynTag, bitrateMbps, ts);
            ContentValues cv = new ContentValues();
            cv.put(MediaStore.Video.Media.DISPLAY_NAME, outputDisplayName);
            cv.put(MediaStore.Video.Media.MIME_TYPE, "video/mp4");
            cv.put(MediaStore.Video.Media.RELATIVE_PATH, Environment.DIRECTORY_MOVIES + "/OpenISP");
            cv.put(MediaStore.Video.Media.IS_PENDING, 1);
            ContentResolver cr = context.getContentResolver();
            outputUri = cr.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, cv);
            if (outputUri == null) throw new IllegalStateException("MediaStore insert returned null");
            outputPfd = cr.openFileDescriptor(outputUri, "rw");
            if (outputPfd == null) throw new IllegalStateException("openFileDescriptor returned null");

            muxer = new MediaMuxer(outputPfd.getFileDescriptor(), MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
            muxer.setOrientationHint((sensorOrientationDeg + deviceOrientationDeg) % 360);

            if (audioEnabled && audioEncoder != null && audioRecord != null) {
                audioEncoder.start();
                audioRecord.startRecording();
                audioCaptureThread = new Thread(this::audioCaptureLoop, "OpenISP-RawAudioCap");
                audioDrainThread = new Thread(this::audioDrainLoop, "OpenISP-RawAudioDrain");
                audioCaptureThread.start();
                audioDrainThread.start();
                // Wait briefly (off camHandler) for AAC track format so MediaMuxer starts immediately
                // on the very first video keyframe without stalling videoDrainLoop / VPU backpressure.
                synchronized (muxerLock) {
                    long deadline = System.currentTimeMillis() + 250L;
                    while (audioTrackIndex < 0 && !stopRequested && System.currentTimeMillis() < deadline) {
                        try { muxerLock.wait(20); } catch (InterruptedException ignored) { break; }
                    }
                }
            }

            videoEncoder.start();
            videoDrainThread = new Thread(this::videoDrainLoop, "OpenISP-RawVideoDrain");
            videoDrainThread.start();

            isRecording = true;
            isStartingRecording = false;
            recordStartWallMs = System.currentTimeMillis();

            glPipeline.setEncoderSurface(encoderSurface, useHdrHlg);

            String modeLabel = openGate ? ("OG " + outW + "x" + outH) : ("RAW 4K" + activeFps);
            String dynTag = useHdrHlg ? "HLG10" : "SDR H264";
            listener.onRawVideoStateChanged(true, "REC " + modeLabel + " " + dynTag + " · " + bitrateMbps + "M");
            listener.onRawVideoStatus("REC " + modeLabel + " " + dynTag + " (" + bitrateMbps + "M"
                    + (audioEnabled ? "+AAC" : "") + ")");
        } catch (Exception e) {
            Log.e(TAG, "startRecordingInternal failed", e);
            isRecording = false;
            isStartingRecording = false;
            cleanupFailedOutput();
            releaseEncoderResources();
            listener.onRawVideoStatus("RAW record start failed: " + e.getMessage());
        }
    }

    private void tryStartMuxerLocked() {
        if (muxerStarted || muxer == null) return;
        if (videoTrackIndex >= 0 && (!audioEnabled || audioTrackIndex >= 0)) {
            muxer.start();
            muxerStarted = true;
            muxerLock.notifyAll();
        }
    }

    private void waitForMuxerStarted() {
        synchronized (muxerLock) {
            long deadline = System.currentTimeMillis() + 1500L;
            while (!muxerStarted && !stopRequested && System.currentTimeMillis() < deadline) {
                try { muxerLock.wait(50); } catch (InterruptedException ignored) { break; }
            }
        }
    }

    private void audioCaptureLoop() {
        final int bytesPerFrame = AUDIO_CHANNELS * 2;
        final byte[] pcmBuf = new byte[4096];
        final StereoDeadChannelGuard channelGuard = new StereoDeadChannelGuard();
        long totalSamples = 0;
        while (!stopRequested) {
            int read;
            try { read = audioRecord.read(pcmBuf, 0, pcmBuf.length); } catch (Exception e) { break; }
            if (read <= 0) continue;
            int inIdx;
            try { inIdx = audioEncoder.dequeueInputBuffer(10_000); } catch (Exception e) { break; }
            if (inIdx >= 0) {
                ByteBuffer inBuf = audioEncoder.getInputBuffer(inIdx);
                if (inBuf != null) {
                    inBuf.clear();
                    int toCopy = Math.min(read, inBuf.remaining());
                    channelGuard.processPcm16Stereo(pcmBuf, toCopy);
                    inBuf.put(pcmBuf, 0, toCopy);
                    long ptsUs = (totalSamples * 1_000_000L) / AUDIO_SAMPLE_RATE;
                    totalSamples += toCopy / bytesPerFrame;
                    audioEncoder.queueInputBuffer(inIdx, 0, toCopy, ptsUs, 0);
                }
            }
        }
        try {
            int inIdx = audioEncoder.dequeueInputBuffer(50_000);
            if (inIdx >= 0) {
                long ptsUs = (totalSamples * 1_000_000L) / AUDIO_SAMPLE_RATE;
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
                synchronized (muxerLock) {
                    audioTrackIndex = muxer.addTrack(audioEncoder.getOutputFormat());
                    muxerLock.notifyAll();
                    tryStartMuxerLocked();
                }
            } else if (idx >= 0) {
                ByteBuffer buf = audioEncoder.getOutputBuffer(idx);
                if ((info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0) info.size = 0;
                if (info.size > 0 && buf != null) {
                    synchronized (muxerLock) {
                        if (muxerStarted && audioTrackIndex >= 0) {
                            if (firstAudioPtsUs < 0) firstAudioPtsUs = info.presentationTimeUs;
                            long relPtsUs = Math.max(0L, info.presentationTimeUs - firstAudioPtsUs);
                            MediaCodec.BufferInfo adj = new MediaCodec.BufferInfo();
                            adj.set(info.offset, info.size, relPtsUs, info.flags);
                            buf.position(adj.offset);
                            buf.limit(adj.offset + adj.size);
                            muxer.writeSampleData(audioTrackIndex, buf, adj);
                        }
                    }
                }
                audioEncoder.releaseOutputBuffer(idx, false);
                if ((info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) break;
            }
        }
    }

    private void videoDrainLoop() {
        MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
        while (true) {
            int idx;
            try { idx = videoEncoder.dequeueOutputBuffer(info, 25_000); } catch (Exception e) { break; }
            if (idx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                MediaFormat outFmt = videoEncoder.getOutputFormat();
                Log.i(TAG, "OPENISP_RAW_VIDEO_OUT_FORMAT " + outFmt);
                synchronized (muxerLock) {
                    videoTrackIndex = muxer.addTrack(outFmt);
                    tryStartMuxerLocked();
                }
            } else if (idx >= 0) {
                ByteBuffer buf = videoEncoder.getOutputBuffer(idx);
                if ((info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0) info.size = 0;
                if (info.size > 0 && buf != null) {
                    waitForMuxerStarted();
                    if (firstVideoPtsUs < 0) firstVideoPtsUs = info.presentationTimeUs;
                    long relPtsUs = Math.max(0L, info.presentationTimeUs - firstVideoPtsUs);
                    lastVideoPtsUs = info.presentationTimeUs;
                    MediaCodec.BufferInfo adj = new MediaCodec.BufferInfo();
                    adj.set(info.offset, info.size, relPtsUs, info.flags);
                    synchronized (muxerLock) {
                        if (muxerStarted && videoTrackIndex >= 0) {
                            buf.position(adj.offset);
                            buf.limit(adj.offset + adj.size);
                            muxer.writeSampleData(videoTrackIndex, buf, adj);
                            encodedFrameCount++;
                            encodedBytes += adj.size;
                        }
                    }
                }
                videoEncoder.releaseOutputBuffer(idx, false);
                if ((info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) break;
            }
        }
    }

    private void stopRecordingInternal() {
        if (!isRecording) return;
        isRecording = false;
        stopRequested = true;

        if (glPipeline != null) glPipeline.stopEncoderOutput();
        synchronized (muxerLock) { muxerLock.notifyAll(); }
        try { if (videoEncoder != null) videoEncoder.signalEndOfInputStream(); } catch (Exception ignored) {}

        if (audioCaptureThread != null) {
            try { audioCaptureThread.join(2000); } catch (InterruptedException ignored) {}
            audioCaptureThread = null;
        }
        if (audioDrainThread != null) {
            try { audioDrainThread.join(2000); } catch (InterruptedException ignored) {}
            audioDrainThread = null;
        }
        if (videoDrainThread != null) {
            try { videoDrainThread.join(4000); } catch (InterruptedException ignored) {}
            videoDrainThread = null;
        }

        Uri savedUri = outputUri;
        String savedName = outputDisplayName;
        int frames = encodedFrameCount;
        long bytes = encodedBytes;
        double durSec = (lastVideoPtsUs > firstVideoPtsUs && firstVideoPtsUs >= 0)
                ? (lastVideoPtsUs - firstVideoPtsUs) / 1e6
                : Math.max(0.001, (System.currentTimeMillis() - recordStartWallMs) / 1000.0);
        double realFps = (frames > 1 && durSec > 0.01) ? (frames - 1) / durSec : 0.0;
        double mbps = (bytes * 8.0) / Math.max(0.001, durSec) / 1e6;
        boolean hadAudio = audioEnabled && audioTrackIndex >= 0;

        releaseEncoderResources();

        if (savedUri != null) {
            if (frames > 0) {
                ContentValues cv = new ContentValues();
                cv.put(MediaStore.Video.Media.IS_PENDING, 0);
                try { context.getContentResolver().update(savedUri, cv, null, null); } catch (Exception ignored) {}
                String summary = String.format(Locale.US,
                        "Saved %s | %.1fs | %df (%.1ffps) | %.1fMbps%s",
                        savedName, durSec, frames, realFps, mbps, hadAudio ? " +AAC" : "");
                Log.i(TAG, "OPENISP_RAW_VIDEO_DONE " + summary);
                listener.onRawVideoSaved(summary, savedUri, savedName);
            } else {
                try { context.getContentResolver().delete(savedUri, null, null); } catch (Exception ignored) {}
                listener.onRawVideoStatus("RAW recording produced 0 frames");
            }
        }
        String modeLabel = openGate ? ("OG " + getTargetOutW() + "x" + getTargetOutH()) : ("RAW 4K" + activeFps);
        String dynTag = hdrHlg ? "HLG10" : "SDR H264";
        listener.onRawVideoStateChanged(false, modeLabel + " " + dynTag + " · " + bitrateMbps + "M");
    }

    private void cleanupFailedOutput() {
        if (outputUri != null) {
            try { context.getContentResolver().delete(outputUri, null, null); } catch (Exception ignored) {}
            outputUri = null;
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

    private void releaseEncoderResources() {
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
        synchronized (muxerLock) {
            if (muxer != null) {
                if (muxerStarted) { try { muxer.stop(); } catch (Exception ignored) {} }
                try { muxer.release(); } catch (Exception ignored) {}
                muxer = null;
                muxerStarted = false;
                videoTrackIndex = -1;
                audioTrackIndex = -1;
            }
        }
        if (outputPfd != null) {
            try { outputPfd.close(); } catch (Exception ignored) {}
            outputPfd = null;
        }
        outputUri = null;
    }

    // ==================== Helpers ====================

    private static int mapAndroidCfaToId(int cfa) {
        switch (cfa) {
            case CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_RGGB: return 1;
            case CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GRBG: return 2;
            case CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_BGGR: return 3;
            case CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GBRG:
            default: return 0;
        }
    }

    // Map 2x2 sensor layout [p00, p01, p10, p11] -> canonical [R, Gr, Gb, B]
    private static void mapRaw2x2ToRggb(float[] raw2x2, int cfaId, float[] outRggb) {
        switch (cfaId & 3) {
            case 0: // GBRG: p00=Gb, p01=B, p10=R, p11=Gr
                outRggb[0] = raw2x2[2]; outRggb[1] = raw2x2[3]; outRggb[2] = raw2x2[0]; outRggb[3] = raw2x2[1];
                break;
            case 1: // RGGB: p00=R, p01=Gr, p10=Gb, p11=B
                outRggb[0] = raw2x2[0]; outRggb[1] = raw2x2[1]; outRggb[2] = raw2x2[2]; outRggb[3] = raw2x2[3];
                break;
            case 2: // GRBG: p00=Gr, p01=R, p10=B, p11=Gb
                outRggb[0] = raw2x2[1]; outRggb[1] = raw2x2[0]; outRggb[2] = raw2x2[3]; outRggb[3] = raw2x2[2];
                break;
            default: // BGGR: p00=B, p01=Gb, p10=Gr, p11=R
                outRggb[0] = raw2x2[3]; outRggb[1] = raw2x2[2]; outRggb[2] = raw2x2[1]; outRggb[3] = raw2x2[0];
                break;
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
