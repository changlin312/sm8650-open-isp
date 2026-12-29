package com.sm8650.openisp.camera;

import android.content.Context;
import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CameraMetadata;
import android.hardware.camera2.CaptureFailure;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;
import android.hardware.camera2.DngCreator;
import android.hardware.camera2.TotalCaptureResult;
import android.hardware.camera2.params.BlackLevelPattern;
import android.hardware.camera2.params.ColorSpaceTransform;
import android.hardware.camera2.params.DynamicRangeProfiles;
import android.hardware.camera2.params.Face;
import android.hardware.camera2.params.LensShadingMap;
import android.hardware.camera2.params.MeteringRectangle;
import android.hardware.camera2.params.OutputConfiguration;
import android.hardware.camera2.params.RggbChannelVector;
import android.hardware.camera2.params.SessionConfiguration;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.ExifInterface;
import android.media.Image;
import android.media.ImageReader;
import android.os.Build;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.Process;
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
import android.view.ViewGroup;
import android.widget.FrameLayout;

import com.sm8650.openisp.jni.RawPipeNative;
import com.sm8650.openisp.livephoto.LiveVideoGlPipeline;
import com.sm8650.openisp.pipeline.BurstJob;
import com.sm8650.openisp.rawvideo.RawColorScience;

import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Iterator;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.Executor;

public final class Camera2Controller {
    private static final String TAG = "OpenISP";
    public static final String CAM_MAIN = "0";
    public static final String CAM_FRONT = "1";
    public static final String CAM_UW = "3";
    public static final float UW_BASE_ZOOM = 0.7f;

    public interface Listener {
        void onStatus(String status);
        void onPreviewModeChanged(String modeBadge);
        void onCameraCapabilities(String cameraId, int minIso, int maxIso, long minExpNs, long maxExpNs,
                                  float minZoom, float maxZoom,
                                  int minAeComp, int maxAeComp, float aeStepEv);
        void onLiveMetrics(float zoom, boolean iszActive, int iso, long expNs,
                           float ev, float focusDist, int afState);
        void onFocusLockResult(boolean success);
        void onAeConvergedForAutoCapture(TotalCaptureResult res);
        void onBurstReady(BurstJob job);
        void onBurstCaptureFailed(String reason);
    }

    private final CameraManager cameraManager;
    private final SurfaceView surfaceView;
    private final Listener listener;
    private volatile String cameraId = CAM_MAIN;

    private CameraCharacteristics characteristics;
    private CameraDevice cameraDevice;
    private CameraCaptureSession captureSession;
    private ImageReader rawReader;
    private ImageReader yuvStatsReader;
    private LiveVideoGlPipeline previewGl;
    private final RawColorScience previewColorScience = new RawColorScience();
    private final RawColorScience.FrameColorParams previewColorParams = new RawColorScience.FrameColorParams();
    private final Object previewDispatchLock = new Object();
    private final Map<Long, Image> pendingPreviewImages = new ConcurrentHashMap<>();
    private final Map<Long, TotalCaptureResult> pendingPreviewResults = new ConcurrentHashMap<>();
    private final FloatBuffer[] previewLscPingPong = new FloatBuffer[2];
    private int previewLscIdx = 0;
    private int previewLscCap = 0;
    private float[] previewLscTmp = null;
    private final float[] previewBlRaw = new float[4];
    private final float[] previewBlRggb = new float[4];
    private final float[] previewAsn = new float[3];
    private final float[] previewDynCct = new float[9];
    private volatile int previewWbMode = RawColorScience.WB_MODE_ATMOSPHERE;
    private volatile float previewWbStrength = 0.50f;
    private volatile float globalVibrance = 0.0f;
    private float apertureF = 1.7f;
    private Size rawSize;
    private Size previewSize;

    private HandlerThread camThread;
    private Handler camHandler;
    private HandlerThread copyThread;
    private Handler copyHandler;
    private Executor camExecutor;

    private volatile boolean surfaceReady = false;
    private volatile int surfaceWidth = 0;
    private volatile int surfaceHeight = 0;
    private volatile float currentZoom = 1.0f;
    private volatile float displayZoom = 1.0f;
    private volatile boolean isSwitchingCamera = false;
    private volatile boolean isOpeningCamera = false;
    private volatile boolean isStarted = false;
    private volatile boolean isCapturingBurst = false;
    private volatile boolean wantAutoCapture = false;
    private volatile TotalCaptureResult lastPreviewResult;
    private int previewFrameCount = 0;

    private boolean hwIsoPriority = false;
    private boolean hwShutterPriority = false;
    private boolean hasAutoFocus = true;
    private int faceDetectMode = CameraMetadata.STATISTICS_FACE_DETECT_MODE_OFF;

    // Sensor static ranges/meta
    private int staticCfaId = 0; // OpenCL: 0=GBRG, 1=RGGB, 2=GRBG, 3=BGGR
    private float staticWhiteLevel = 1023.0f;
    private final float[] staticBlackLevel = {64f, 64f, 64f, 64f};
    private final float[] colorMatrix1 = new float[9];
    private final float[] colorMatrix2 = new float[9];
    private int sensorOrientationDeg = 90;
    private int lensFacing = CameraCharacteristics.LENS_FACING_BACK;
    private volatile int deviceOrientationDeg = 0;
    private int minIso = 100;
    private int maxIso = 12800;
    private long minExpNs = 85_040L;
    private long maxExpNs = 34_460_701_200L;
    private float minZoom = 1.0f;
    private float maxZoom = 8.0f;
    private int minAeComp = -12;
    private int maxAeComp = 12;
    private float aeStepEv = 1.0f / 6.0f;

    // Exposure state (Pro manual + software priority fallback)
    private final Object expLock = new Object();
    private ExposureControlState expState = new ExposureControlState();
    private double refExposureProduct = 100.0 * 10_000_000.0;
    private int lastAutoIso = 100;
    private long lastAutoExpNs = 10_000_000L;
    private float lastAppliedAeCompEv = 0.0f;
    private int remeterPulseFramesLeft = 0;

    // Focus & metering state
    private MeteringRectangle[] activeMeteringAreas = null;
    private boolean tapAfActive = false;
    private boolean waitingForAfLock = false;
    private int afFramesSinceTap = 0;
    private volatile boolean hasActiveTapRoi = false;
    private volatile float lastTapNormX = 0.5f;
    private volatile float lastTapNormY = 0.5f;
    private volatile long lastTapMs = 0L;
    private volatile Face[] lastDetectedFaces = null;
    private volatile long lastFacesMs = 0L;
    private final Runnable returnToCafRunnable = () -> {
        tapAfActive = false;
        waitingForAfLock = false;
        hasActiveTapRoi = false;
        if (!isCapturingBurst && captureSession != null) {
            startPreviewRepeating();
        }
    };

    // Zoom / ISZ telemetry
    private float pendingLogZoom = 1.0f;
    private float lastLoggedZoom = -1.0f;
    private int zoomSettleFrames = 0;

    // Active burst synchronization
    private final Object burstLock = new Object();
    private int expectedFrames = 0;
    private int dispatchedFrames = 0;
    private int copiedFrames = 0;
    private int failedFrames = 0;
    private long burstStartMs = 0L;
    private long lockedExpNs = 0L;
    private int lockedIso = 100;
    private float lockedZoom = 1.0f;
    private float burstDisplayZoom = 1.0f;
    private String burstCameraId = CAM_MAIN;
    private int burstProfileSlot = 0;
    private int burstOrientationDeg = 90;
    private boolean burstIszActive = false;
    private float burstDigitalCropZoom = 1.0f;
    private float burstAlphaShadow = 0.85f;
    private float burstAlphaHighlight = 0.15f;
    private float burstHdrHeadroomStops = 1.8f;
    private float burstPostRawBoost = 1.0f;
    private float burstEttrGain = 1.0f;
    private double burstMeteredProduct = 0.0;
    private int burstWbMode = 0;
    private float burstWbStrength = 0.50f;
    private int burstExposurePolicy = 0;
    private int burstRoiType = 0;
    private float[] burstRoiRect = new float[]{0.325f, 0.325f, 0.675f, 0.675f};
    private float burstSceneBv = 6.0f;
    private boolean burstSaveDng = false;
    private boolean burstMfsr15x = true;

    private ByteBuffer[] burstBuffers;
    private int[] burstRowStrides;
    private float[] burstBlackLevels;
    private float[] burstNoiseProfiles;
    private float[] burstAsShotNeutral;
    private float[] burstCct;
    private ByteBuffer burstLscBuf;
    private int burstLscW = 0;
    private int burstLscH = 0;
    private byte[] burstDngTemplate;

    private final Map<Long, Image> pendingImages = new ConcurrentHashMap<>();
    private final Map<Long, TotalCaptureResult> pendingResults = new ConcurrentHashMap<>();

    // Reusable native off-heap DirectByteBuffer pool for burst RAW frames (eliminates 192 MB alloc/GC per shot)
    private static final int MAX_POOLED_RAW_BUFS = 12;
    private final Object rawPoolLock = new Object();
    private final ArrayDeque<ByteBuffer> rawBufPool = new ArrayDeque<>();
    private int rawBufPoolCap = 0;

    private ByteBuffer acquireRawBuffer(int totalBytes) {
        synchronized (rawPoolLock) {
            if (rawBufPoolCap != totalBytes) {
                while (!rawBufPool.isEmpty()) {
                    RawPipeNative.nativeFreeDirect(rawBufPool.pollFirst());
                }
                rawBufPoolCap = totalBytes;
            }
            ByteBuffer reused = rawBufPool.pollFirst();
            if (reused != null) {
                reused.clear();
                return reused;
            }
        }
        ByteBuffer nb = RawPipeNative.nativeAllocDirect(totalBytes);
        return (nb != null) ? nb : ByteBuffer.allocateDirect(totalBytes);
    }

    private void releaseRawBuffers(ByteBuffer[] bufs) {
        if (bufs == null) return;
        synchronized (rawPoolLock) {
            for (ByteBuffer b : bufs) {
                if (b == null) continue;
                if (isStarted && b.capacity() == rawBufPoolCap && rawBufPool.size() < MAX_POOLED_RAW_BUFS) {
                    b.clear();
                    rawBufPool.offerLast(b);
                } else {
                    RawPipeNative.nativeFreeDirect(b);
                }
            }
        }
    }

    private void clearRawBufPool() {
        synchronized (rawPoolLock) {
            while (!rawBufPool.isEmpty()) {
                RawPipeNative.nativeFreeDirect(rawBufPool.pollFirst());
            }
            rawBufPoolCap = 0;
        }
    }

    private final View.OnLayoutChangeListener parentLayoutListener =
            (v, left, top, right, bottom, oldLeft, oldTop, oldRight, oldBottom) -> {
                if ((right - left) != (oldRight - oldLeft) || (bottom - top) != (oldBottom - oldTop)) {
                    applySurfaceViewLayout();
                }
            };

    private View attachedParent = null;

    public Camera2Controller(Context context, SurfaceView surfaceView, Listener listener) {
        this.cameraManager = (CameraManager) context.getSystemService(Context.CAMERA_SERVICE);
        this.surfaceView = surfaceView;
        this.listener = listener;
        this.surfaceView.getHolder().addCallback(surfaceCallback);
        attachParentLayoutListener();
    }

    private void attachParentLayoutListener() {
        ViewGroup parent = (ViewGroup) surfaceView.getParent();
        if (parent == attachedParent) return;
        if (attachedParent != null) {
            attachedParent.removeOnLayoutChangeListener(parentLayoutListener);
        }
        attachedParent = parent;
        if (attachedParent != null) {
            attachedParent.addOnLayoutChangeListener(parentLayoutListener);
        }
    }

    public void setDeviceOrientationDeg(int deg) {
        int norm = ((deg % 360) + 360) % 360;
        int snapped = ((norm + 45) / 90 * 90) % 360;
        deviceOrientationDeg = snapped;
    }

    public void setWbSettings(int mode, float strength) {
        this.previewWbMode = (mode == RawColorScience.WB_MODE_RESTORE)
                ? RawColorScience.WB_MODE_RESTORE : RawColorScience.WB_MODE_ATMOSPHERE;
        this.previewWbStrength = Math.max(0f, Math.min(1f, strength));
    }

    public void setVibrance(float v) {
        this.globalVibrance = Math.max(0f, Math.min(1f, v));
        synchronized (previewDispatchLock) {
            if (previewGl != null) previewGl.setVibrance(this.globalVibrance);
        }
    }

    private int computeCaptureOrientationDeg() {
        int dev = deviceOrientationDeg;
        if (lensFacing == CameraCharacteristics.LENS_FACING_FRONT) {
            return (sensorOrientationDeg - dev + 360) % 360;
        }
        return (sensorOrientationDeg + dev) % 360;
    }

    public String getCameraId() {
        return cameraId;
    }

    public boolean isUltraWide() {
        return CAM_UW.equals(cameraId);
    }

    public boolean isFront() {
        return CAM_FRONT.equals(cameraId);
    }

    public boolean isSwitchingCamera() {
        return isSwitchingCamera;
    }

    /** Explicitly switch physical camera; zoom resets to targetCamZoom (default 1.0x). */
    public void switchCamera(String newCameraId, float targetCamZoom) {
        if (isCapturingBurst || newCameraId == null) return;
        float camZ = Math.max(1.0f, targetCamZoom);
        float dispZ = CAM_UW.equals(newCameraId) ? (UW_BASE_ZOOM * camZ) : camZ;
        if (newCameraId.equals(this.cameraId) && camHandler != null && cameraDevice != null) {
            setZoom(camZ);
            return;
        }
        this.cameraId = newCameraId;
        this.currentZoom = camZ;
        this.displayZoom = dispZ;
        this.pendingLogZoom = this.currentZoom;
        this.lastLoggedZoom = -1.0f;
        this.zoomSettleFrames = 0;
        this.lastPreviewResult = null;
        this.previewFrameCount = 0;
        if (camHandler == null) return;

        isSwitchingCamera = true;
        camHandler.post(() -> {
            camHandler.removeCallbacks(returnToCafRunnable);
            tapAfActive = false;
            waitingForAfLock = false;
            hasActiveTapRoi = false;
            lastDetectedFaces = null;
            activeMeteringAreas = null;
            lastPreviewResult = null;
            previewFrameCount = 0;

            if (captureSession != null) {
                try { captureSession.stopRepeating(); } catch (Exception ignored) {}
                try { captureSession.close(); } catch (Exception ignored) {}
                captureSession = null;
            }
            clearPreviewPending();
            synchronized (previewDispatchLock) {
                if (previewGl != null) {
                    previewGl.release();
                    previewGl = null;
                }
            }
            previewColorScience.resetTemporalState();
            if (cameraDevice != null) {
                try { cameraDevice.close(); } catch (Exception ignored) {}
                cameraDevice = null;
            }
            isOpeningCamera = false;
            clearRawBufPool();
            if (rawReader != null) {
                try { rawReader.close(); } catch (Exception ignored) {}
                rawReader = null;
            }
            if (yuvStatsReader != null) {
                try { yuvStatsReader.close(); } catch (Exception ignored) {}
                yuvStatsReader = null;
            }
            openCamera();
        });
    }

    /** Zoom strictly within the currently active physical camera (never switches lenses). */
    public void setZoom(float zoom) {
        float clamped = clampZoom(zoom);
        this.displayZoom = CAM_UW.equals(cameraId) ? (UW_BASE_ZOOM * clamped) : clamped;
        if (Math.abs(clamped - this.currentZoom) < 0.002f) return;
        if (Math.abs(clamped - this.currentZoom) >= 0.05f) {
            this.previewFrameCount = 0;
        }
        this.currentZoom = clamped;
        this.pendingLogZoom = clamped;
        this.zoomSettleFrames = 0;
        if (!isCapturingBurst && captureSession != null) {
            startPreviewRepeating();
        }
    }

    public void applyExposureState(ExposureControlState newState) {
        if (newState == null) return;
        synchronized (expLock) {
            boolean wasBothAuto = !expState.isoLocked && !expState.shutterLocked;
            boolean nowSingleManual = newState.isoLocked ^ newState.shutterLocked;
            if (wasBothAuto && nowSingleManual) {
                double baseProd = Math.max(1e6, (double) lastAutoIso * (double) lastAutoExpNs);
                double compFactor = Math.pow(2.0, lastAppliedAeCompEv);
                refExposureProduct = baseProd / Math.max(0.125, compFactor);
            }
            expState = newState.copy();
            remeterPulseFramesLeft = 0;
        }
        if (!isCapturingBurst && captureSession != null) {
            startPreviewRepeating();
        }
    }

    public void setWantAutoCapture(boolean want) {
        this.wantAutoCapture = want;
        if (want && lastPreviewResult != null && previewFrameCount >= 18 && !isCapturingBurst) {
            this.wantAutoCapture = false;
            listener.onAeConvergedForAutoCapture(lastPreviewResult);
        }
    }

    public boolean isCapturingBurst() {
        return isCapturingBurst;
    }

    public void start() {
        if (camThread != null) return;
        isStarted = true;
        isOpeningCamera = false;
        camThread = new HandlerThread("OpenISP-Cam", Process.THREAD_PRIORITY_MORE_FAVORABLE);
        camThread.start();
        camHandler = new Handler(camThread.getLooper());
        camExecutor = camHandler::post;

        copyThread = new HandlerThread("OpenISP-Copy", Process.THREAD_PRIORITY_DEFAULT);
        copyThread.start();
        copyHandler = new Handler(copyThread.getLooper());

        if (surfaceView.getHolder().getSurface() != null
                && surfaceView.getHolder().getSurface().isValid()) {
            surfaceReady = true;
            Rect frame = surfaceView.getHolder().getSurfaceFrame();
            if (frame != null && frame.width() > 0 && frame.height() > 0) {
                surfaceWidth = frame.width();
                surfaceHeight = frame.height();
            }
            camHandler.post(this::openCamera);
        }
    }

    public void stop() {
        isStarted = false;
        isOpeningCamera = false;
        if (camHandler != null) {
            camHandler.removeCallbacks(returnToCafRunnable);
        }
        surfaceReady = false;
        if (captureSession != null) {
            try { captureSession.stopRepeating(); } catch (Exception ignored) {}
            try { captureSession.close(); } catch (Exception ignored) {}
            captureSession = null;
        }
        clearPreviewPending();
        synchronized (previewDispatchLock) {
            if (previewGl != null) {
                previewGl.release();
                previewGl = null;
            }
        }
        previewColorScience.resetTemporalState();
        if (cameraDevice != null) {
            try { cameraDevice.close(); } catch (Exception ignored) {}
            cameraDevice = null;
        }
        if (rawReader != null) {
            try { rawReader.close(); } catch (Exception ignored) {}
            rawReader = null;
        }
        if (yuvStatsReader != null) {
            try { yuvStatsReader.close(); } catch (Exception ignored) {}
            yuvStatsReader = null;
        }
        synchronized (burstLock) {
            for (Image img : pendingImages.values()) {
                try { img.close(); } catch (Exception ignored) {}
            }
            pendingImages.clear();
            pendingResults.clear();
        }
        isCapturingBurst = false;

        if (camThread != null) {
            camThread.quitSafely();
            try { camThread.join(1000); } catch (InterruptedException ignored) {}
            camThread = null;
            camHandler = null;
            camExecutor = null;
        }
        if (copyThread != null) {
            copyThread.quitSafely();
            try { copyThread.join(1500); } catch (InterruptedException ignored) {}
            copyThread = null;
            copyHandler = null;
        }
        synchronized (burstLock) {
            if (burstBuffers != null) {
                for (int i = 0; i < burstBuffers.length; i++) {
                    if (burstBuffers[i] != null) {
                        RawPipeNative.nativeFreeDirect(burstBuffers[i]);
                        burstBuffers[i] = null;
                    }
                }
                burstBuffers = null;
            }
        }
        clearRawBufPool();
    }

    private final SurfaceHolder.Callback surfaceCallback = new SurfaceHolder.Callback() {
        @Override
        public void surfaceCreated(SurfaceHolder holder) {
            surfaceReady = true;
            if (camHandler != null) {
                camHandler.post(() -> {
                    if (cameraDevice == null) {
                        openCamera();
                    } else if (captureSession == null) {
                        createSession();
                    }
                });
            }
        }

        @Override
        public void surfaceChanged(SurfaceHolder holder, int format, int width, int height) {
            surfaceWidth = width;
            surfaceHeight = height;
            surfaceReady = (width > 0 && height > 0);
            if (camHandler != null && surfaceReady) {
                camHandler.post(() -> {
                    synchronized (previewDispatchLock) {
                        if (previewGl != null) {
                            previewGl.updatePreviewSurface(holder.getSurface(), width, height);
                        }
                    }
                    if (cameraDevice != null && captureSession == null
                            && previewSize != null
                            && surfaceWidth == previewSize.getWidth()
                            && surfaceHeight == previewSize.getHeight()) {
                        createSession();
                    }
                });
            }
        }

        @Override
        public void surfaceDestroyed(SurfaceHolder holder) {
            surfaceReady = false;
            surfaceWidth = 0;
            surfaceHeight = 0;
            if (camHandler != null) {
                camHandler.post(() -> {
                    if (captureSession != null) {
                        try { captureSession.close(); } catch (Exception ignored) {}
                        captureSession = null;
                    }
                });
            }
        }
    };

    private void openCamera() {
        if (!isStarted || cameraDevice != null || isOpeningCamera || camHandler == null) return;
        isOpeningCamera = true;
        try {
            characteristics = cameraManager.getCameraCharacteristics(cameraId);
            cacheStaticCharacteristics();

            StreamConfigurationMap map = characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
            if (map == null) throw new RuntimeException("No StreamConfigurationMap for cam " + cameraId);
            Size[] rawSizes = map.getOutputSizes(ImageFormat.RAW_SENSOR);
            if (rawSizes == null || rawSizes.length == 0) {
                throw new RuntimeException("Cam " + cameraId + " does not support RAW_SENSOR");
            }
            rawSize = pickLargest(rawSizes);
            boolean swapAxes = (sensorOrientationDeg == 90 || sensorOrientationDeg == 270);
            // Unified 1080x1440 portrait buffer size matches Live Photo & 4:3 Open Gate Video
            previewSize = swapAxes ? new Size(1080, 1440) : new Size(1440, 1080);
            applySurfaceViewLayout();

            if (rawReader != null) {
                try { rawReader.close(); } catch (Exception ignored) {}
            }
            rawReader = ImageReader.newInstance(rawSize.getWidth(), rawSize.getHeight(),
                    ImageFormat.RAW_SENSOR, 18);
            rawReader.setOnImageAvailableListener(onRawAvailable, camHandler);

            if (yuvStatsReader != null) {
                try { yuvStatsReader.close(); } catch (Exception ignored) {}
            }
            yuvStatsReader = ImageReader.newInstance(640, 480, ImageFormat.YUV_420_888, 2);
            yuvStatsReader.setOnImageAvailableListener(reader -> {
                Image img = reader.acquireLatestImage();
                if (img != null) img.close();
            }, camHandler);

            Log.i(TAG, "Opening cam=" + cameraId + " raw=" + rawSize + " preview=" + previewSize
                    + " cfaId=" + staticCfaId + " orient=" + sensorOrientationDeg
                    + " iso=[" + minIso + "," + maxIso + "]"
                    + " hwIsoPrio=" + hwIsoPriority + " hwShutterPrio=" + hwShutterPriority);
            listener.onCameraCapabilities(cameraId, minIso, maxIso, minExpNs, maxExpNs,
                    minZoom, maxZoom, minAeComp, maxAeComp, aeStepEv);
            cameraManager.openCamera(cameraId, stateCallback, camHandler);
        } catch (Exception e) {
            isOpeningCamera = false;
            isSwitchingCamera = false;
            Log.e(TAG, "openCamera failed", e);
            listener.onStatus("openCamera failed: " + e.getMessage());
        }
    }

    private void cacheStaticCharacteristics() {
        Integer cfa = characteristics.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT);
        // Android: 0=RGGB, 1=GRBG, 2=GBRG, 3=BGGR
        // OpenCL / Stage 3: 0=GBRG, 1=RGGB, 2=GRBG, 3=BGGR
        if (cfa != null) {
            switch (cfa) {
                case 0: staticCfaId = 1; break;
                case 1: staticCfaId = 2; break;
                case 2: staticCfaId = 0; break;
                case 3: staticCfaId = 3; break;
                default: staticCfaId = 0; break;
            }
        }
        Integer wl = characteristics.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL);
        if (wl != null && wl > 0) staticWhiteLevel = wl.floatValue();

        BlackLevelPattern blp = characteristics.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN);
        if (blp != null) {
            int[] bl = new int[4];
            blp.copyTo(bl, 0);
            for (int i = 0; i < 4; i++) staticBlackLevel[i] = bl[i];
        }

        ColorSpaceTransform ct1 = characteristics.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM1);
        readTransformToFloat9(ct1, colorMatrix1);
        ColorSpaceTransform ct2 = characteristics.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM2);
        readTransformToFloat9(ct2, colorMatrix2);

        Integer orient = characteristics.get(CameraCharacteristics.SENSOR_ORIENTATION);
        sensorOrientationDeg = (orient != null) ? orient : 90;
        Integer facing = characteristics.get(CameraCharacteristics.LENS_FACING);
        lensFacing = (facing != null) ? facing : CameraCharacteristics.LENS_FACING_BACK;

        float[] apertures = characteristics.get(CameraCharacteristics.LENS_INFO_AVAILABLE_APERTURES);
        if (apertures != null && apertures.length > 0 && apertures[0] > 0.5f) {
            apertureF = apertures[0];
        }

        Float minFd = characteristics.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE);
        hasAutoFocus = (minFd != null && minFd > 0.0f);

        faceDetectMode = CameraMetadata.STATISTICS_FACE_DETECT_MODE_OFF;
        int[] fdModes = characteristics.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_FACE_DETECT_MODES);
        if (fdModes != null) {
            for (int m : fdModes) {
                if (m == CameraMetadata.STATISTICS_FACE_DETECT_MODE_SIMPLE) {
                    faceDetectMode = m;
                    break;
                } else if (m == CameraMetadata.STATISTICS_FACE_DETECT_MODE_FULL) {
                    faceDetectMode = m;
                }
            }
        }

        Range<Integer> isoR = characteristics.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE);
        if (isoR != null) {
            minIso = isoR.getLower();
            maxIso = isoR.getUpper();
        }
        Range<Long> expR = characteristics.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE);
        if (expR != null) {
            minExpNs = expR.getLower();
            maxExpNs = expR.getUpper();
        }
        Range<Float> zoomR = characteristics.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE);
        if (zoomR != null) {
            minZoom = zoomR.getLower();
            maxZoom = zoomR.getUpper();
        }
        currentZoom = clampZoom(currentZoom);
        synchronized (expLock) {
            expState.manualIso = clampIso(expState.manualIso);
            expState.manualExpNs = clampExp(expState.manualExpNs);
        }
        Range<Integer> aeCompR = characteristics.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE);
        if (aeCompR != null) {
            minAeComp = aeCompR.getLower();
            maxAeComp = aeCompR.getUpper();
        }
        Rational aeStep = characteristics.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP);
        if (aeStep != null && aeStep.getDenominator() != 0) {
            aeStepEv = aeStep.floatValue();
        }

        hwIsoPriority = false;
        hwShutterPriority = false;
        if (Build.VERSION.SDK_INT >= 35) {
            try {
                int[] prio = characteristics.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_PRIORITY_MODES);
                if (prio != null) {
                    for (int m : prio) {
                        if (m == CameraMetadata.CONTROL_AE_PRIORITY_MODE_SENSOR_SENSITIVITY_PRIORITY) {
                            hwIsoPriority = true;
                        } else if (m == CameraMetadata.CONTROL_AE_PRIORITY_MODE_SENSOR_EXPOSURE_TIME_PRIORITY) {
                            hwShutterPriority = true;
                        }
                    }
                    Log.i(TAG, "OPENISP_AE_PRIORITY supported=" + Arrays.toString(prio)
                            + " iso=" + hwIsoPriority + " shutter=" + hwShutterPriority);
                }
            } catch (Throwable t) {
                Log.w(TAG, "OPENISP_AE_PRIORITY query failed: " + t.getMessage());
            }
        }
    }

    private static void readTransformToFloat9(ColorSpaceTransform t, float[] out) {
        if (t == null) {
            Arrays.fill(out, 0f);
            return;
        }
        Rational[] els = new Rational[9];
        t.copyElements(els, 0);
        for (int i = 0; i < 9; i++) {
            out[i] = (els[i] != null && els[i].getDenominator() != 0)
                    ? els[i].floatValue() : 0f;
        }
    }

    private static float l1FromIdentity(float[] m) {
        if (m == null || m.length < 9) return 0f;
        float s = 0f;
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                float id = (r == c) ? 1f : 0f;
                float v = m[r * 3 + c];
                if (!Float.isFinite(v)) return 0f;
                s += Math.abs(v - id);
            }
        }
        return s;
    }

    private static String fmtMat3(float[] m) {
        if (m == null || m.length < 9) return "null";
        return String.format(Locale.US,
                "[%.3f,%.3f,%.3f;%.3f,%.3f,%.3f;%.3f,%.3f,%.3f]",
                m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8]);
    }

    private final CameraDevice.StateCallback stateCallback = new CameraDevice.StateCallback() {
        @Override
        public void onOpened(CameraDevice camera) {
            isOpeningCamera = false;
            if (!isStarted) {
                try { camera.close(); } catch (Exception ignored) {}
                return;
            }
            cameraDevice = camera;
            createSession();
        }

        @Override
        public void onDisconnected(CameraDevice camera) {
            isOpeningCamera = false;
            camera.close();
            cameraDevice = null;
        }

        @Override
        public void onError(CameraDevice camera, int error) {
            isOpeningCamera = false;
            camera.close();
            cameraDevice = null;
            isSwitchingCamera = false;
            Log.e(TAG, "CameraDevice error=" + error);
            listener.onStatus("Camera error: " + error);
        }
    };

    private void applySurfaceViewLayout() {
        applySurfaceViewLayoutInternal(null);
    }

    private void applySurfaceViewLayoutSync() {
        if (android.os.Looper.myLooper() == android.os.Looper.getMainLooper()) {
            applySurfaceViewLayoutInternal(null);
            return;
        }
        java.util.concurrent.CountDownLatch latch = new java.util.concurrent.CountDownLatch(1);
        applySurfaceViewLayoutInternal(latch);
        try {
            latch.await(300, java.util.concurrent.TimeUnit.MILLISECONDS);
        } catch (InterruptedException ignored) {
            Thread.currentThread().interrupt();
        }
    }

    private void applySurfaceViewLayoutInternal(java.util.concurrent.CountDownLatch doneLatch) {
        Runnable task = () -> {
            try {
                attachParentLayoutListener();
                ViewGroup parent = (ViewGroup) surfaceView.getParent();
                if (parent == null || previewSize == null) return;
                int pw = parent.getWidth();
                int ph = parent.getHeight();
                if (pw <= 0 || ph <= 0) return;

                // Explicit fixed buffer size eliminates Camera2 SurfaceView stretching!
                surfaceView.getHolder().setFixedSize(previewSize.getWidth(), previewSize.getHeight());

                float targetAspect = (float) previewSize.getWidth() / (float) previewSize.getHeight();
                int targetW;
                int targetH;
                float viewAspect = (float) pw / (float) ph;
                if (viewAspect > targetAspect) {
                    targetH = ph;
                    targetW = Math.round(ph * targetAspect);
                } else {
                    targetW = pw;
                    targetH = Math.round(pw / targetAspect);
                }
                ViewGroup.LayoutParams cur = surfaceView.getLayoutParams();
                if (cur == null || cur.width != targetW || cur.height != targetH) {
                    FrameLayout.LayoutParams lp = new FrameLayout.LayoutParams(
                            targetW, targetH, Gravity.CENTER);
                    surfaceView.setLayoutParams(lp);
                }
            } finally {
                if (doneLatch != null) doneLatch.countDown();
            }
        };
        if (android.os.Looper.myLooper() == android.os.Looper.getMainLooper()) {
            task.run();
        } else {
            surfaceView.post(task);
        }
    }

    private void createSession() {
        if (cameraDevice == null || !surfaceReady || camExecutor == null || previewSize == null) return;
        // Request exact previewSize buffer (e.g. 1440x1080) and WAIT until SurfaceHolder delivers
        // surfaceChanged(1440, 1080). Calling createCaptureSession before surfaceChanged completes
        // causes HAL to pick a 1:1 1080x1080 buffer that SurfaceFlinger stretches vertically by 4/3!
        if (surfaceWidth != previewSize.getWidth() || surfaceHeight != previewSize.getHeight()) {
            applySurfaceViewLayout();
            return;
        }
        Surface displaySurface = surfaceView.getHolder().getSurface();
        if (displaySurface == null || !displaySurface.isValid()) return;

        previewFrameCount = 0;
        previewColorScience.resetTemporalState();
        clearPreviewPending();

        try {
            synchronized (previewDispatchLock) {
                if (previewGl != null) {
                    previewGl.release();
                    previewGl = null;
                }
                boolean isFront = (lensFacing == CameraCharacteristics.LENS_FACING_FRONT);
                LiveVideoGlPipeline gl = new LiveVideoGlPipeline(
                        1440, 1080, rawSize.getWidth(), rawSize.getHeight(),
                        false, staticCfaId, sensorOrientationDeg, isFront);
                if (!gl.init(displaySurface, surfaceWidth, surfaceHeight)) {
                    throw new IllegalStateException("Photo preview LiveVideoGlPipeline init failed");
                }
                gl.setVibrance(globalVibrance);
                previewGl = gl;
            }

            OutputConfiguration yuvCfg = new OutputConfiguration(yuvStatsReader.getSurface());
            OutputConfiguration rawCfg = new OutputConfiguration(rawReader.getSurface());
            List<OutputConfiguration> outputs = Arrays.asList(yuvCfg, rawCfg);
            SessionConfiguration sc = new SessionConfiguration(
                    SessionConfiguration.SESSION_REGULAR,
                    outputs,
                    camExecutor,
                    new CameraCaptureSession.StateCallback() {
                        @Override
                        public void onConfigured(CameraCaptureSession session) {
                            captureSession = session;
                            isSwitchingCamera = false;
                            Log.i(TAG, "OPENISP_PREVIEW_MODE cam=" + cameraId + " mode=RAW_HLG10 previewSize=" + previewSize
                                    + " rawSize=" + rawSize);
                            listener.onPreviewModeChanged("HLG10");
                            startPreviewRepeating();
                        }

                        @Override
                        public void onConfigureFailed(CameraCaptureSession session) {
                            isSwitchingCamera = false;
                            Log.w(TAG, "Session configure failed (RAW_HLG10)");
                            listener.onStatus("Session configure failed (RAW_HLG10)");
                        }
                    });
            cameraDevice.createCaptureSession(sc);
        } catch (Exception e) {
            Log.e(TAG, "createSession failed", e);
            listener.onStatus("createSession failed: " + e.getMessage());
        }
    }

    private void applyExposureToBuilder(CaptureRequest.Builder b, boolean isBurst, boolean forceAePulse) {
        ExposureControlState st;
        double refProd;
        synchronized (expLock) {
            st = expState.copy();
            refProd = refExposureProduct;
        }

        float zoom = clampZoom(currentZoom);
        b.set(CaptureRequest.CONTROL_ZOOM_RATIO, zoom);
        b.set(CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.CONTROL_AWB_MODE_AUTO);
        b.set(CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE,
                CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE_ON);

        if (!isBurst && activeMeteringAreas != null) {
            b.set(CaptureRequest.CONTROL_AF_REGIONS, activeMeteringAreas);
            b.set(CaptureRequest.CONTROL_AE_REGIONS, activeMeteringAreas);
        }

        if ((!st.isoLocked && !st.shutterLocked) || forceAePulse) {
            if (isBurst && lastPreviewResult != null) {
                long baseExp = lastPreviewResult.get(CaptureResult.SENSOR_EXPOSURE_TIME) != null
                        ? lastPreviewResult.get(CaptureResult.SENSOR_EXPOSURE_TIME) : 10_000_000L;
                int baseIso = lastPreviewResult.get(CaptureResult.SENSOR_SENSITIVITY) != null
                        ? lastPreviewResult.get(CaptureResult.SENSOR_SENSITIVITY) : 100;
                b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF);
                b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, clampExp(baseExp));
                b.set(CaptureRequest.SENSOR_SENSITIVITY, clampIso(baseIso));
            } else {
                b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON);
                if (Build.VERSION.SDK_INT >= 35 && (hwIsoPriority || hwShutterPriority)) {
                    b.set(CaptureRequest.CONTROL_AE_PRIORITY_MODE,
                            CameraMetadata.CONTROL_AE_PRIORITY_MODE_OFF);
                }
                int aeComp = st.evLocked ? clampAeComp(Math.round(st.manualEv / aeStepEv)) : 0;
                b.set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, aeComp);
                lastAppliedAeCompEv = aeComp * aeStepEv;
            }
            return;
        }

        if (st.isoLocked && st.shutterLocked) {
            b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF);
            b.set(CaptureRequest.SENSOR_SENSITIVITY, clampIso(st.manualIso));
            b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, clampExp(st.manualExpNs));
            return;
        }

        boolean useHwPrio = Build.VERSION.SDK_INT >= 35 &&
                ((st.isoLocked && hwIsoPriority) || (st.shutterLocked && hwShutterPriority));
        if (useHwPrio) {
            if (isBurst && lastPreviewResult != null) {
                b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF);
                if (st.isoLocked) {
                    long exp = lastPreviewResult.get(CaptureResult.SENSOR_EXPOSURE_TIME) != null
                            ? lastPreviewResult.get(CaptureResult.SENSOR_EXPOSURE_TIME) : 10_000_000L;
                    b.set(CaptureRequest.SENSOR_SENSITIVITY, clampIso(st.manualIso));
                    b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, clampExp(exp));
                } else {
                    int iso = lastPreviewResult.get(CaptureResult.SENSOR_SENSITIVITY) != null
                            ? lastPreviewResult.get(CaptureResult.SENSOR_SENSITIVITY) : 100;
                    b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, clampExp(st.manualExpNs));
                    b.set(CaptureRequest.SENSOR_SENSITIVITY, clampIso(iso));
                }
            } else {
                b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON);
                int prioMode = st.isoLocked
                        ? CameraMetadata.CONTROL_AE_PRIORITY_MODE_SENSOR_SENSITIVITY_PRIORITY
                        : CameraMetadata.CONTROL_AE_PRIORITY_MODE_SENSOR_EXPOSURE_TIME_PRIORITY;
                b.set(CaptureRequest.CONTROL_AE_PRIORITY_MODE, prioMode);
                if (st.isoLocked) {
                    b.set(CaptureRequest.SENSOR_SENSITIVITY, clampIso(st.manualIso));
                } else {
                    b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, clampExp(st.manualExpNs));
                }
                int aeComp = st.evLocked ? clampAeComp(Math.round(st.manualEv / aeStepEv)) : 0;
                b.set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, aeComp);
                lastAppliedAeCompEv = aeComp * aeStepEv;
            }
            return;
        }

        double evFactor = Math.pow(2.0, st.evLocked ? st.manualEv : 0.0);
        double targetProd = Math.max(1e6, refProd) * evFactor;
        int isoOut;
        long expOut;
        if (st.isoLocked) {
            isoOut = clampIso(st.manualIso);
            expOut = clampExp(Math.round(targetProd / Math.max(1, isoOut)));
        } else {
            expOut = clampExp(st.manualExpNs);
            isoOut = clampIso((int) Math.round(targetProd / Math.max(1L, expOut)));
        }
        b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF);
        b.set(CaptureRequest.SENSOR_SENSITIVITY, isoOut);
        b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, expOut);
    }

    private void startPreviewRepeating() {
        if (cameraDevice == null || captureSession == null || isCapturingBurst
                || rawReader == null || yuvStatsReader == null) return;
        try {
            boolean forceAePulse;
            synchronized (expLock) {
                forceAePulse = remeterPulseFramesLeft > 0;
            }
            CaptureRequest.Builder b = cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
            b.addTarget(rawReader.getSurface());
            b.addTarget(yuvStatsReader.getSurface());
            b.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO);
            b.set(CaptureRequest.CONTROL_AF_MODE,
                    !hasAutoFocus ? CaptureRequest.CONTROL_AF_MODE_OFF
                                  : (tapAfActive ? CaptureRequest.CONTROL_AF_MODE_AUTO
                                                 : CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE));
            b.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_ON);
            b.set(CaptureRequest.EDGE_MODE, CaptureRequest.EDGE_MODE_OFF);
            b.set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_OFF);
            b.set(CaptureRequest.HOT_PIXEL_MODE, CaptureRequest.HOT_PIXEL_MODE_OFF);
            b.set(CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE, CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE_OFF);
            if (faceDetectMode != CameraMetadata.STATISTICS_FACE_DETECT_MODE_OFF) {
                b.set(CaptureRequest.STATISTICS_FACE_DETECT_MODE, faceDetectMode);
            }
            applyExposureToBuilder(b, false, forceAePulse);
            captureSession.setRepeatingRequest(b.build(), previewCallback, camHandler);
        } catch (Exception e) {
            Log.e(TAG, "startPreviewRepeating failed", e);
            listener.onStatus("Preview failed: " + e.getMessage());
        }
    }

    private final CameraCaptureSession.CaptureCallback previewCallback = new CameraCaptureSession.CaptureCallback() {
        @Override
        public void onCaptureCompleted(CameraCaptureSession session, CaptureRequest request, TotalCaptureResult result) {
            lastPreviewResult = result;
            previewFrameCount++;

            Long expNsObj = result.get(CaptureResult.SENSOR_EXPOSURE_TIME);
            Integer isoObj = result.get(CaptureResult.SENSOR_SENSITIVITY);
            Float fdObj = result.get(CaptureResult.LENS_FOCUS_DISTANCE);
            Integer afStateObj = result.get(CaptureResult.CONTROL_AF_STATE);
            Float resZoomObj = result.get(CaptureResult.CONTROL_ZOOM_RATIO);
            Rect cropObj = result.get(CaptureResult.SCALER_CROP_REGION);
            Face[] faces = result.get(CaptureResult.STATISTICS_FACES);
            if (faces != null && faces.length > 0) {
                lastDetectedFaces = faces;
                lastFacesMs = System.currentTimeMillis();
            } else if (System.currentTimeMillis() - lastFacesMs > 800L) {
                lastDetectedFaces = null;
            }

            long expNs = expNsObj != null ? expNsObj : 10_000_000L;
            int iso = isoObj != null ? isoObj : 100;
            float fd = fdObj != null ? fdObj : 0f;
            int afState = afStateObj != null ? afStateObj : CaptureResult.CONTROL_AF_STATE_INACTIVE;

            boolean needRestoreAfterPulse = false;
            synchronized (expLock) {
                boolean bothAuto = !expState.isoLocked && !expState.shutterLocked;
                if (bothAuto || remeterPulseFramesLeft > 0) {
                    lastAutoIso = iso;
                    lastAutoExpNs = expNs;
                    if (remeterPulseFramesLeft > 0) {
                        remeterPulseFramesLeft--;
                        if (remeterPulseFramesLeft == 0) {
                            double compFactor = Math.pow(2.0, lastAppliedAeCompEv);
                            refExposureProduct = Math.max(1e6, (double) iso * (double) expNs)
                                    / Math.max(0.125, compFactor);
                            needRestoreAfterPulse = true;
                        }
                    }
                }
            }
            if (needRestoreAfterPulse && !isCapturingBurst && captureSession != null) {
                startPreviewRepeating();
            }

            if (waitingForAfLock) {
                afFramesSinceTap++;
                if (afState == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED
                        || afState == CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED) {
                    waitingForAfLock = false;
                    listener.onFocusLockResult(true);
                } else if (afState == CaptureResult.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED
                        || afFramesSinceTap >= 45) {
                    waitingForAfLock = false;
                    listener.onFocusLockResult(false);
                }
            }

            if (Math.abs(pendingLogZoom - lastLoggedZoom) >= 0.05f) {
                zoomSettleFrames++;
                if (zoomSettleFrames >= 3) {
                    lastLoggedZoom = pendingLogZoom;
                    Rect active = characteristics != null
                            ? characteristics.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE) : null;
                    boolean isz = pendingLogZoom >= 1.99f && resZoomObj != null
                            && resZoomObj <= pendingLogZoom * 0.65f;
                    Log.i(TAG, String.format(Locale.US,
                            "OPENISP_ZOOM_META req_zoom=%.2f res_zoom=%s crop=%s active=%s isz=%s",
                            pendingLogZoom,
                            resZoomObj != null ? String.format(Locale.US, "%.3f", resZoomObj) : "null",
                            cropObj != null ? cropObj.toShortString() : "null",
                            active != null ? active.toShortString() : "null",
                            isz));
                }
            }

            boolean iszActive = CAM_MAIN.equals(cameraId) && currentZoom >= 1.99f && resZoomObj != null
                    && resZoomObj <= currentZoom * 0.65f;

            if (previewFrameCount % 6 == 1) {
                float shownEv;
                synchronized (expLock) {
                    shownEv = expState.evLocked ? expState.manualEv : 0.0f;
                }
                listener.onLiveMetrics(displayZoom, iszActive, iso, expNs, shownEv, fd, afState);
            }

            if (wantAutoCapture && previewFrameCount >= 18 && !isCapturingBurst) {
                Integer ae = result.get(CaptureResult.CONTROL_AE_STATE);
                if (ae == null || ae == CaptureResult.CONTROL_AE_STATE_CONVERGED
                        || ae == CaptureResult.CONTROL_AE_STATE_FLASH_REQUIRED
                        || ae == CaptureResult.CONTROL_AE_STATE_LOCKED
                        || previewFrameCount >= 40) {
                    wantAutoCapture = false;
                    listener.onAeConvergedForAutoCapture(result);
                }
            }

            // Pair with repeating RAW_SENSOR preview frame for unified 10-bit HLG10 GPU viewfinder.
            // Keep preview alive across burst captures by routing strictly on SENSOR_TIMESTAMP.
            Long ts = result.get(CaptureResult.SENSOR_TIMESTAMP);
            if (ts != null) {
                Image img = pendingPreviewImages.remove(ts);
                if (img != null) {
                    dispatchPreviewRawFrame(img, result);
                } else {
                    pendingPreviewResults.put(ts, result);
                    evictStalePreviewPending();
                }
            }
        }
    };

    private void dispatchPreviewRawFrame(Image img, TotalCaptureResult res) {
        Image.Plane[] planes = img.getPlanes();
        if (planes == null || planes.length == 0) {
            img.close();
            return;
        }
        dispatchPreviewRawBuffer(planes[0].getBuffer(), planes[0].getRowStride(),
                img.getTimestamp(), res, 1.0f, img::close);
    }

    private void dispatchPreviewRawBuffer(ByteBuffer rawBuf, int rowStride, long tsNs,
                                          TotalCaptureResult res, float extraExposureGain,
                                          Runnable onDone) {
        synchronized (previewDispatchLock) {
            if (previewGl == null) {
                if (onDone != null) onDone.run();
                return;
            }

            // 1. Dynamic black level -> [R, Gr, Gb, B] (zero per-frame alloc)
            System.arraycopy(staticBlackLevel, 0, previewBlRaw, 0, 4);
            float[] dynBl = res.get(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL);
            if (dynBl != null && dynBl.length >= 4) {
                System.arraycopy(dynBl, 0, previewBlRaw, 0, 4);
            }
            mapRaw2x2ToRggb(previewBlRaw, staticCfaId, previewBlRggb);

            // 2. As-shot neutral
            previewAsn[0] = 0.5f; previewAsn[1] = 1.0f; previewAsn[2] = 0.6f;
            Rational[] ncp = res.get(CaptureResult.SENSOR_NEUTRAL_COLOR_POINT);
            if (ncp != null && ncp.length >= 3) {
                for (int c = 0; c < 3; c++) {
                    previewAsn[c] = (ncp[c] != null && ncp[c].getDenominator() != 0) ? ncp[c].floatValue() : 1.0f;
                }
            } else {
                RggbChannelVector gains = res.get(CaptureResult.COLOR_CORRECTION_GAINS);
                if (gains != null) {
                    float gr = Math.max(0.1f, gains.getRed());
                    float gg = Math.max(0.1f, 0.5f * (gains.getGreenEven() + gains.getGreenOdd()));
                    float gb = Math.max(0.1f, gains.getBlue());
                    previewAsn[0] = gg / gr; previewAsn[1] = 1.0f; previewAsn[2] = gg / gb;
                }
            }

            // 3. Dynamic CCT
            readTransformToFloat9(res.get(CaptureResult.COLOR_CORRECTION_TRANSFORM), previewDynCct);

            // 4. Scene BV & ISO
            Integer isoObj = res.get(CaptureResult.SENSOR_SENSITIVITY);
            Long expObj = res.get(CaptureResult.SENSOR_EXPOSURE_TIME);
            int iso = isoObj != null ? isoObj : 100;
            long expNs = expObj != null ? expObj : 10_000_000L;
            double expSec = Math.max(1e-6, expNs / 1e9);
            float sceneBv = (float) (Math.log((apertureF * apertureF) / expSec) / Math.log(2.0)
                    - Math.log(Math.max(1.0, iso / 100.0)) / Math.log(2.0));

            previewColorScience.resolveFrameColor(previewAsn, colorMatrix1, colorMatrix2, previewDynCct,
                    previewWbMode, previewWbStrength, sceneBv, 0.14f, previewColorParams);

            // 5. Optional 17x13 LSC
            LensShadingMap lscMap = res.get(CaptureResult.STATISTICS_LENS_SHADING_CORRECTION_MAP);
            int lscW = 0, lscH = 0;
            FloatBuffer lscBuf = null;
            if (lscMap != null && lscMap.getColumnCount() >= 2 && lscMap.getRowCount() >= 2) {
                lscW = lscMap.getColumnCount();
                lscH = lscMap.getRowCount();
                int count = lscW * lscH * 4;
                if (previewLscCap < count) {
                    previewLscPingPong[0] = ByteBuffer.allocateDirect(count * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
                    previewLscPingPong[1] = ByteBuffer.allocateDirect(count * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
                    previewLscCap = count;
                }
                if (previewLscTmp == null || previewLscTmp.length < count) {
                    previewLscTmp = new float[count];
                }
                lscMap.copyGainFactors(previewLscTmp, 0);
                FloatBuffer dst = previewLscPingPong[previewLscIdx];
                previewLscIdx = (previewLscIdx + 1) & 1;
                dst.position(0);
                dst.put(previewLscTmp, 0, count);
                dst.position(0);
                lscBuf = dst;
            }

            // 6. Compute digital zoom factor for preview (accounts for ISZ already cropped in RAW)
            Float resZoom = res.get(CaptureResult.CONTROL_ZOOM_RATIO);
            Rect cropReg = res.get(CaptureResult.SCALER_CROP_REGION);
            Rect activeArr = characteristics != null
                    ? characteristics.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE) : null;
            boolean iszActive = CAM_MAIN.equals(cameraId) && currentZoom >= 1.99f
                    && resZoom != null && resZoom <= currentZoom * 0.65f;
            float cropZoom = (activeArr != null && cropReg != null && cropReg.width() > 0)
                    ? ((float) activeArr.width() / (float) cropReg.width()) : 1.0f;
            float resZoomVal = (resZoom != null && resZoom >= 1.0f)
                    ? resZoom : (iszActive ? Math.max(1.0f, currentZoom / 2.0f) : Math.max(1.0f, currentZoom));
            float dz = Math.max(1.0f, Math.min(8.0f, Math.max(resZoomVal, cropZoom)));
            previewGl.setPreviewDigitalZoom(dz);

            float isoLog = (float) (Math.log(Math.max(100.0, iso) / 100.0) / Math.log(2.0));
            float chromaNr = Math.max(0.20f, Math.min(0.75f, 0.20f + 0.11f * isoLog));
            float expGain = 0.56f * Math.max(0.5f, Math.min(4.0f, extraExposureGain));
            boolean accepted = previewGl.submitRawFrame(
                    rawBuf, rowStride, tsNs,
                    previewBlRggb, staticWhiteLevel,
                    previewColorParams.wbGains, previewColorParams.camToBt2020,
                    lscBuf, lscW, lscH,
                    expGain, chromaNr, 1.00f,
                    onDone);
            if (!accepted && onDone != null) {
                onDone.run();
            }
        }
    }

    private void evictOldestPreviewImage() {
        if (pendingPreviewImages.isEmpty()) return;
        long oldest = Long.MAX_VALUE;
        for (Long k : pendingPreviewImages.keySet()) if (k < oldest) oldest = k;
        Image old = pendingPreviewImages.remove(oldest);
        if (old != null) {
            try { old.close(); } catch (Exception ignored) {}
        }
    }

    private void evictStalePreviewPending() {
        int maxPending = isCapturingBurst ? 14 : 6;
        while (pendingPreviewImages.size() > maxPending) {
            evictOldestPreviewImage();
        }
        if (pendingPreviewResults.size() > 16) {
            long oldest = Long.MAX_VALUE;
            for (Long k : pendingPreviewResults.keySet()) if (k < oldest) oldest = k;
            pendingPreviewResults.remove(oldest);
        }
    }

    private void clearPreviewPending() {
        Iterator<Map.Entry<Long, Image>> it = pendingPreviewImages.entrySet().iterator();
        while (it.hasNext()) {
            Image img = it.next().getValue();
            it.remove();
            if (img != null) { try { img.close(); } catch (Exception ignored) {} }
        }
        pendingPreviewResults.clear();
    }

    private static void mapRaw2x2ToRggb(float[] raw2x2, int cfaId, float[] outRggb) {
        switch (cfaId & 3) {
            case 0: outRggb[0] = raw2x2[2]; outRggb[1] = raw2x2[3]; outRggb[2] = raw2x2[0]; outRggb[3] = raw2x2[1]; break;
            case 1: outRggb[0] = raw2x2[0]; outRggb[1] = raw2x2[1]; outRggb[2] = raw2x2[2]; outRggb[3] = raw2x2[3]; break;
            case 2: outRggb[0] = raw2x2[1]; outRggb[1] = raw2x2[0]; outRggb[2] = raw2x2[3]; outRggb[3] = raw2x2[2]; break;
            default: outRggb[0] = raw2x2[3]; outRggb[1] = raw2x2[2]; outRggb[2] = raw2x2[1]; outRggb[3] = raw2x2[0]; break;
        }
    }

    public void triggerTapToFocus(float x, float y, int viewW, int viewH) {
        if (cameraDevice == null || captureSession == null || isCapturingBurst
                || characteristics == null) return;
        Surface targetSurface = surfaceView.getHolder().getSurface();
        if (targetSurface == null || !targetSurface.isValid()) return;

        Rect active = characteristics.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE);
        if (active == null) return;
        TotalCaptureResult last = lastPreviewResult;
        Rect crop = (last != null && last.get(CaptureResult.SCALER_CROP_REGION) != null)
                ? last.get(CaptureResult.SCALER_CROP_REGION) : active;

        float ux = clamp01(x / Math.max(1f, viewW));
        float uy = clamp01(y / Math.max(1f, viewH));

        float nx, ny;
        if (sensorOrientationDeg == 90) {
            nx = uy;
            ny = 1f - ux;
        } else if (sensorOrientationDeg == 270) {
            nx = 1f - uy;
            ny = ux;
        } else if (sensorOrientationDeg == 180) {
            nx = 1f - ux;
            ny = 1f - uy;
        } else {
            nx = ux;
            ny = uy;
        }

        int box = Math.max(64, Math.min(crop.width(), crop.height()) / 8);
        int cx = crop.left + (int) (nx * crop.width());
        int cy = crop.top + (int) (ny * crop.height());
        int left = Math.max(active.left, Math.min(active.right - box, cx - box / 2));
        int top = Math.max(active.top, Math.min(active.bottom - box, cy - box / 2));

        activeMeteringAreas = new MeteringRectangle[]{
                new MeteringRectangle(left, top, box, box, MeteringRectangle.METERING_WEIGHT_MAX)
        };
        lastTapNormX = nx;
        lastTapNormY = ny;
        lastTapMs = System.currentTimeMillis();
        hasActiveTapRoi = true;
        tapAfActive = hasAutoFocus;
        waitingForAfLock = hasAutoFocus;
        afFramesSinceTap = 0;

        boolean needRemeterPulse;
        synchronized (expLock) {
            boolean singleLocked = expState.isoLocked ^ expState.shutterLocked;
            boolean usingHwPrio = Build.VERSION.SDK_INT >= 35 &&
                    ((expState.isoLocked && hwIsoPriority) || (expState.shutterLocked && hwShutterPriority));
            needRemeterPulse = singleLocked && !usingHwPrio;
            if (needRemeterPulse) {
                remeterPulseFramesLeft = 6;
            }
        }

        camHandler.removeCallbacks(returnToCafRunnable);
        camHandler.postDelayed(returnToCafRunnable, 6000);

        try {
            startPreviewRepeating();
            if (!hasAutoFocus) {
                listener.onFocusLockResult(true);
                return;
            }
            CaptureRequest.Builder b = cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
            if (yuvStatsReader != null) b.addTarget(yuvStatsReader.getSurface());
            if (rawReader != null) b.addTarget(rawReader.getSurface());
            b.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO);
            b.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_AUTO);
            b.set(CaptureRequest.CONTROL_AF_REGIONS, activeMeteringAreas);
            b.set(CaptureRequest.CONTROL_AE_REGIONS, activeMeteringAreas);
            b.set(CaptureRequest.EDGE_MODE, CaptureRequest.EDGE_MODE_OFF);
            b.set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_OFF);
            if (faceDetectMode != CameraMetadata.STATISTICS_FACE_DETECT_MODE_OFF) {
                b.set(CaptureRequest.STATISTICS_FACE_DETECT_MODE, faceDetectMode);
            }
            applyExposureToBuilder(b, false, needRemeterPulse);
            b.set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_START);
            captureSession.capture(b.build(), previewCallback, camHandler);
        } catch (Exception e) {
            Log.e(TAG, "AF/AE tap trigger failed", e);
        }
    }

    public boolean triggerBurstCapture(
            int frameCount,
            float alphaShadow,
            float alphaHighlight,
            float hdrHeadroomStops,
            boolean saveDng) {
        return triggerBurstCapture(frameCount, alphaShadow, alphaHighlight, hdrHeadroomStops, saveDng, true);
    }

    public boolean triggerBurstCapture(
            int frameCount,
            float alphaShadow,
            float alphaHighlight,
            float hdrHeadroomStops,
            boolean saveDng,
            boolean mfsr15x) {
        return triggerBurstCapture(frameCount, alphaShadow, alphaHighlight, hdrHeadroomStops,
                saveDng, mfsr15x, 0, 0.50f, 0);
    }

    private int resolveSubjectRoi(TotalCaptureResult ref, float[] outRect4) {
        outRect4[0] = 0.325f;
        outRect4[1] = 0.325f;
        outRect4[2] = 0.675f;
        outRect4[3] = 0.675f;

        final long now = System.currentTimeMillis();
        // Priority 1: Detected face(s) in cropped sensor normalized coordinates
        Face[] faces = lastDetectedFaces;
        if (faces != null && faces.length > 0 && (now - lastFacesMs) < 1000L && characteristics != null) {
            Rect active = characteristics.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE);
            Rect crop = (ref != null && ref.get(CaptureResult.SCALER_CROP_REGION) != null)
                    ? ref.get(CaptureResult.SCALER_CROP_REGION) : active;
            if (crop != null && crop.width() > 0 && crop.height() > 0) {
                float uL = 1.0f, uT = 1.0f, uR = 0.0f, uB = 0.0f;
                float bestArea = 0.0f;
                int validCount = 0;
                float[] bestBox = new float[4];
                for (Face f : faces) {
                    if (f == null || f.getBounds() == null) continue;
                    if (f.getScore() > 0 && f.getScore() < 30) continue;
                    Rect b = f.getBounds();
                    float l = clamp01((b.left - crop.left) / (float) crop.width());
                    float t = clamp01((b.top - crop.top) / (float) crop.height());
                    float r = clamp01((b.right - crop.left) / (float) crop.width());
                    float bt = clamp01((b.bottom - crop.top) / (float) crop.height());
                    float w = r - l;
                    float h = bt - t;
                    if (w < 0.025f || h < 0.025f) continue;
                    float area = w * h;
                    if (area > bestArea) {
                        bestArea = area;
                        bestBox[0] = l; bestBox[1] = t; bestBox[2] = r; bestBox[3] = bt;
                    }
                    uL = Math.min(uL, l);
                    uT = Math.min(uT, t);
                    uR = Math.max(uR, r);
                    uB = Math.max(uB, bt);
                    validCount++;
                }
                if (validCount == 1) {
                    System.arraycopy(bestBox, 0, outRect4, 0, 4);
                    return 2; // ROI_FACE
                } else if (validCount > 1) {
                    // Use union if compact (group portrait), else primary largest face
                    if ((uR - uL) * (uB - uT) <= 0.50f) {
                        outRect4[0] = uL; outRect4[1] = uT; outRect4[2] = uR; outRect4[3] = uB;
                    } else {
                        System.arraycopy(bestBox, 0, outRect4, 0, 4);
                    }
                    return 2; // ROI_FACE
                }
            }
        }

        // Priority 2: User tap-to-focus / meter window (~22% x 22%)
        if (hasActiveTapRoi && (now - lastTapMs) < 6000L) {
            float half = 0.11f;
            outRect4[0] = clamp01(lastTapNormX - half);
            outRect4[1] = clamp01(lastTapNormY - half);
            outRect4[2] = clamp01(lastTapNormX + half);
            outRect4[3] = clamp01(lastTapNormY + half);
            return 1; // ROI_TAP
        }

        // Priority 3: Default center 35% Gaussian-weighted region
        return 0; // ROI_CENTER
    }

    public boolean triggerBurstCapture(
            int frameCount,
            float alphaShadow,
            float alphaHighlight,
            float hdrHeadroomStops,
            boolean saveDng,
            boolean mfsr15x,
            int wbMode,
            float wbStrength,
            int exposurePolicy) {
        if (isCapturingBurst || isSwitchingCamera || cameraDevice == null || captureSession == null || characteristics == null) {
            return false;
        }
        TotalCaptureResult ref = lastPreviewResult;
        if (ref == null) {
            listener.onStatus("Waiting for preview AE...");
            return false;
        }

        ExposureControlState st;
        double refProd;
        synchronized (expLock) {
            st = expState.copy();
            refProd = refExposureProduct;
        }
        long expNs;
        int iso;
        if (st.isoLocked && st.shutterLocked) {
            iso = clampIso(st.manualIso);
            expNs = clampExp(st.manualExpNs);
        } else if (st.isoLocked ^ st.shutterLocked) {
            boolean useHwPrio = Build.VERSION.SDK_INT >= 35 &&
                    ((st.isoLocked && hwIsoPriority) || (st.shutterLocked && hwShutterPriority));
            if (useHwPrio) {
                if (st.isoLocked) {
                    iso = clampIso(st.manualIso);
                    expNs = clampExp(ref.get(CaptureResult.SENSOR_EXPOSURE_TIME) != null
                            ? ref.get(CaptureResult.SENSOR_EXPOSURE_TIME) : 10_000_000L);
                } else {
                    expNs = clampExp(st.manualExpNs);
                    iso = clampIso(ref.get(CaptureResult.SENSOR_SENSITIVITY) != null
                            ? ref.get(CaptureResult.SENSOR_SENSITIVITY) : 100);
                }
            } else {
                double evFactor = Math.pow(2.0, st.evLocked ? st.manualEv : 0.0);
                double targetProd = Math.max(1e6, refProd) * evFactor;
                if (st.isoLocked) {
                    iso = clampIso(st.manualIso);
                    expNs = clampExp(Math.round(targetProd / Math.max(1, iso)));
                } else {
                    expNs = clampExp(st.manualExpNs);
                    iso = clampIso((int) Math.round(targetProd / Math.max(1L, expNs)));
                }
            }
        } else {
            expNs = clampExp(ref.get(CaptureResult.SENSOR_EXPOSURE_TIME) != null
                    ? ref.get(CaptureResult.SENSOR_EXPOSURE_TIME) : 10_000_000L);
            iso = clampIso(ref.get(CaptureResult.SENSOR_SENSITIVITY) != null
                    ? ref.get(CaptureResult.SENSOR_SENSITIVITY) : 100);
        }

        Float focusDist = ref.get(CaptureResult.LENS_FOCUS_DISTANCE);
        float zoom = clampZoom(currentZoom);

        // Google HDR+ Auto-ETTR (Uniform Underexposure-to-Protect-Highlights, P1 adaptive):
        // - Low ISO + high scene EV_100 (strong backlit / highlight clipping risk): relax up to -1.50 EV.
        // - Moderate daylight (ISO <= 250): -1.25 EV; indoor/dusk (250..800): -1.25 -> -0.30 EV.
        // - High-ISO night (800..1200): timely recovery -0.30 -> 0.00 EV; ISO >= 1200: 0.00 EV.
        final double meteredProduct = (double) iso * (double) expNs;
        Float apertureObj = ref.get(CaptureResult.LENS_APERTURE);
        float aperture = (apertureObj != null && apertureObj > 0.5f) ? apertureObj : 1.7f;
        double expSec = Math.max(1e-6, expNs / 1e9);
        // Pre-ETTR metered Brightness Value (BV == EV100): must be computed before Auto-ETTR underexposure!
        double ev100 = Math.log((aperture * aperture) / (expSec * (Math.max(50, iso) / 100.0))) / Math.log(2.0);
        final float meteredBv = (float) ev100;
        final int effectiveExpPolicy = (exposurePolicy == 0 && ((st.isoLocked && st.shutterLocked) || st.evLocked))
                ? 2 : exposurePolicy;
        final float[] resolvedRoiRect = new float[4];
        final int resolvedRoiType = resolveSubjectRoi(ref, resolvedRoiRect);
        Integer aeStateObj = ref.get(CaptureResult.CONTROL_AE_STATE);
        boolean lowLightAe = (aeStateObj != null && aeStateObj == CaptureResult.CONTROL_AE_STATE_FLASH_REQUIRED);
        float ettrEv = 0.0f;
        if (!st.isoLocked && !st.shutterLocked && !st.evLocked && hdrHeadroomStops > 0.01f) {
            if (!lowLightAe && iso <= 160 && ev100 >= 10.5) {
                float hiT = (float) Math.max(0.0, Math.min(1.0, (ev100 - 10.5) / 1.5));
                ettrEv = -1.25f - 0.25f * hiT;  // -1.25 -> -1.50 EV under bright/backlit risk
            } else if (iso <= 250) {
                ettrEv = -1.25f;
            } else if (iso <= 800) {
                float t = (iso - 250.0f) / 550.0f;
                ettrEv = -1.25f + 0.95f * t;    // -1.25 -> -0.30 EV
            } else if (iso < 1200 && !lowLightAe) {
                float t = (iso - 800.0f) / 400.0f;
                ettrEv = -0.30f * (1.0f - t);   // -0.30 -> 0.00 EV timely night recovery
            }
        }
        float plannedEttrGain = 1.0f;
        if (ettrEv < -0.02f) {
            double scale = Math.pow(2.0, ettrEv);
            long newExp = clampExp(Math.round(expNs * scale));
            double remScale = (expNs > 0) ? (scale / ((double) newExp / (double) expNs)) : 1.0;
            int newIso = (remScale < 0.98) ? clampIso((int) Math.round(iso * remScale)) : iso;
            expNs = newExp;
            iso = newIso;
            double actualProd = Math.max(1.0, (double) iso * (double) expNs);
            plannedEttrGain = (float) Math.max(1.0, Math.min(3.5, meteredProduct / actualProd));
        }

        isCapturingBurst = true;
        synchronized (burstLock) {
            for (Image img : pendingImages.values()) {
                try { img.close(); } catch (Exception ignored) {}
            }
            pendingImages.clear();
            pendingResults.clear();

            expectedFrames = frameCount;
            dispatchedFrames = 0;
            copiedFrames = 0;
            failedFrames = 0;
            burstStartMs = System.currentTimeMillis();
            lockedExpNs = expNs;
            lockedIso = iso;
            lockedZoom = zoom;
            burstDisplayZoom = displayZoom;
            burstCameraId = cameraId;
            burstProfileSlot = CAM_UW.equals(cameraId) ? 2 : (CAM_FRONT.equals(cameraId) ? 3 : 0);
            burstOrientationDeg = computeCaptureOrientationDeg();
            burstIszActive = false;
            burstDigitalCropZoom = 1.0f;
            burstAlphaShadow = alphaShadow;
            burstAlphaHighlight = alphaHighlight;
            burstHdrHeadroomStops = hdrHeadroomStops;
            burstPostRawBoost = plannedEttrGain;
            burstEttrGain = plannedEttrGain;
            burstMeteredProduct = meteredProduct;
            burstWbMode = wbMode;
            burstWbStrength = Math.max(0.0f, Math.min(1.0f, wbStrength));
            burstExposurePolicy = effectiveExpPolicy;
            burstRoiType = resolvedRoiType;
            burstRoiRect = resolvedRoiRect;
            burstSceneBv = meteredBv;
            burstSaveDng = saveDng;
            burstMfsr15x = mfsr15x;

            burstBuffers = new ByteBuffer[frameCount];
            burstRowStrides = new int[frameCount];
            burstBlackLevels = new float[frameCount * 4];
            burstNoiseProfiles = new float[frameCount * 6];
            burstAsShotNeutral = new float[]{0.5f, 1.0f, 0.6f};
            burstCct = new float[9];
            burstLscBuf = null;
            burstLscW = 0;
            burstLscH = 0;
            burstDngTemplate = null;
        }

        try {
            Log.i(TAG, String.format(Locale.US,
                    "OPENISP_BURST_START frames=%d zoom=%.2fx iso=%d expNs=%d ev100=%.2f ettrEv=%.2f ettrGain=%.2fx wb=%d expPol=%d roi=%d[%.2f,%.2f,%.2f,%.2f] dng=%s isoLock=%s shLock=%s evLock=%s",
                    frameCount, zoom, iso, expNs, ev100, ettrEv, plannedEttrGain,
                    wbMode, effectiveExpPolicy, resolvedRoiType,
                    resolvedRoiRect[0], resolvedRoiRect[1], resolvedRoiRect[2], resolvedRoiRect[3],
                    saveDng, st.isoLocked, st.shutterLocked, st.evLocked));
            listener.onStatus(String.format(Locale.US, "Capturing %df @ %.1fx ISO%d %s...",
                    frameCount, zoom, iso, ExposureControlState.formatShutter(expNs)));

            List<CaptureRequest> reqs = new ArrayList<>();
            Surface rawSurface = rawReader.getSurface();
            for (int i = 0; i < frameCount; i++) {
                CaptureRequest.Builder b = cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE);
                b.addTarget(rawSurface);
                b.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO);
                b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF);
                b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, expNs);
                b.set(CaptureRequest.SENSOR_SENSITIVITY, iso);
                b.set(CaptureRequest.CONTROL_AWB_LOCK, true);
                if (hasAutoFocus && focusDist != null) {
                    b.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF);
                    b.set(CaptureRequest.LENS_FOCUS_DISTANCE, focusDist);
                } else {
                    b.set(CaptureRequest.CONTROL_AF_MODE,
                            hasAutoFocus ? CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE
                                         : CaptureRequest.CONTROL_AF_MODE_OFF);
                }
                b.set(CaptureRequest.CONTROL_ZOOM_RATIO, zoom);
                b.set(CaptureRequest.CONTROL_ENABLE_ZSL, false);
                b.set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_OFF);
                b.set(CaptureRequest.EDGE_MODE, CaptureRequest.EDGE_MODE_OFF);
                b.set(CaptureRequest.HOT_PIXEL_MODE, CaptureRequest.HOT_PIXEL_MODE_OFF);
                b.set(CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE,
                        CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE_OFF);
                b.set(CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE,
                        CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE_ON);
                reqs.add(b.build());
            }
            final List<CaptureRequest> burstReqs = reqs;
            final CameraCaptureSession sess = captureSession;
            camHandler.post(() -> {
                try {
                    sess.captureBurst(burstReqs, burstCallback, camHandler);
                } catch (Exception e) {
                    Log.e(TAG, "captureBurst failed on camHandler", e);
                    isCapturingBurst = false;
                    startPreviewRepeating();
                    listener.onBurstCaptureFailed("captureBurst failed: " + e.getMessage());
                }
            });
            return true;
        } catch (Exception e) {
            Log.e(TAG, "captureBurst build failed", e);
            isCapturingBurst = false;
            startPreviewRepeating();
            listener.onBurstCaptureFailed("captureBurst failed: " + e.getMessage());
            return false;
        }
    }

    private final CameraCaptureSession.CaptureCallback burstCallback = new CameraCaptureSession.CaptureCallback() {
        @Override
        public void onCaptureCompleted(CameraCaptureSession session, CaptureRequest request, TotalCaptureResult result) {
            Long ts = result.get(CaptureResult.SENSOR_TIMESTAMP);
            if (ts == null) {
                synchronized (burstLock) { failedFrames++; }
                checkBurstReady();
                return;
            }
            Image img = pendingPreviewImages.remove(ts);
            if (img != null) {
                final int idx;
                synchronized (burstLock) {
                    idx = dispatchedFrames++;
                }
                copyHandler.post(() -> copyAndCloseFrame(idx, img, result));
            } else {
                pendingResults.put(ts, result);
            }
        }

        @Override
        public void onCaptureFailed(CameraCaptureSession session, CaptureRequest request, CaptureFailure failure) {
            Log.e(TAG, "Burst frame failed reason=" + failure.getReason());
            synchronized (burstLock) { failedFrames++; }
            checkBurstReady();
        }
    };

    private final ImageReader.OnImageAvailableListener onRawAvailable = reader -> {
        Image img;
        try {
            img = reader.acquireNextImage();
        } catch (IllegalStateException e) {
            if (isCapturingBurst) {
                Log.w(TAG, "Burst acquireNextImage overflow; counting as failed frame");
                synchronized (burstLock) { failedFrames++; }
                checkBurstReady();
            } else {
                evictOldestPreviewImage();
            }
            return;
        } catch (Throwable t) {
            return;
        }
        if (img == null) return;
        long ts = img.getTimestamp();
        TotalCaptureResult burstRes = pendingResults.remove(ts);
        if (burstRes != null) {
            final int idx;
            synchronized (burstLock) {
                idx = dispatchedFrames++;
            }
            copyHandler.post(() -> copyAndCloseFrame(idx, img, burstRes));
            return;
        }
        TotalCaptureResult prevRes = pendingPreviewResults.remove(ts);
        if (prevRes != null) {
            dispatchPreviewRawFrame(img, prevRes);
            return;
        }
        pendingPreviewImages.put(ts, img);
        evictStalePreviewPending();
    };

    private void tryDrainPaired(long ts) {
        final Image img;
        final TotalCaptureResult res;
        final int idx;
        synchronized (burstLock) {
            if (!pendingImages.containsKey(ts) || !pendingResults.containsKey(ts)) return;
            img = pendingImages.remove(ts);
            res = pendingResults.remove(ts);
            idx = dispatchedFrames++;
        }
        if (img == null || res == null) {
            if (img != null) img.close();
            return;
        }
        copyHandler.post(() -> copyAndCloseFrame(idx, img, res));
    }

    private void copyAndCloseFrame(int idx, Image img, TotalCaptureResult res) {
        ByteBuffer previewDup = null;
        int previewStride = 0;
        float previewEttrGain = 1.0f;
        long frameTsNs = 0L;
        try {
            frameTsNs = img.getTimestamp();
            int w = img.getWidth();
            int h = img.getHeight();
            Image.Plane plane = img.getPlanes()[0];
            ByteBuffer src = plane.getBuffer();
            int rowStride = plane.getRowStride();
            int tightRowBytes = w * 2;
            int totalBytes = tightRowBytes * h;

            ByteBuffer dst = acquireRawBuffer(totalBytes);
            src.rewind();
            if (rowStride == tightRowBytes && src.remaining() >= totalBytes) {
                int oldLimit = src.limit();
                src.limit(totalBytes);
                dst.put(src);
                src.limit(oldLimit);
            } else {
                byte[] rowTmp = new byte[tightRowBytes];
                for (int y = 0; y < h; y++) {
                    src.position(y * rowStride);
                    src.get(rowTmp, 0, tightRowBytes);
                    dst.put(rowTmp);
                }
            }
            dst.flip();

            previewDup = dst.duplicate();
            previewStride = tightRowBytes;

            byte[] dngTpl = null;
            if (idx == 0 && burstSaveDng) {
                int shotOrient;
                synchronized (burstLock) {
                    shotOrient = burstOrientationDeg;
                }
                try (DngCreator dng = new DngCreator(characteristics, res);
                     ByteArrayOutputStream baos = new ByteArrayOutputStream(totalBytes + 65536)) {
                    dng.setOrientation(degToExifOrientation(shotOrient));
                    src.rewind();
                    dng.writeImage(baos, img);
                    dngTpl = baos.toByteArray();
                } catch (Exception e) {
                    Log.w(TAG, "DngCreator template failed: " + e.getMessage());
                }
            }

            float[] dynBl = res.get(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL);
            float[] bl4 = (dynBl != null && dynBl.length >= 4) ? dynBl : staticBlackLevel;

            float[] np6 = new float[]{1e-4f, 1e-6f, 1e-4f, 1e-6f, 1e-4f, 1e-6f};
            Pair<Double, Double>[] np = res.get(CaptureResult.SENSOR_NOISE_PROFILE);
            if (np != null && np.length >= 3) {
                for (int c = 0; c < 3; c++) {
                    np6[c * 2] = np[c].first.floatValue();
                    np6[c * 2 + 1] = np[c].second.floatValue();
                }
            }

            synchronized (burstLock) {
                burstBuffers[idx] = dst;
                burstRowStrides[idx] = tightRowBytes;
                System.arraycopy(bl4, 0, burstBlackLevels, idx * 4, 4);
                System.arraycopy(np6, 0, burstNoiseProfiles, idx * 6, 6);
                if (idx == 0) {
                    Float resZoom = res.get(CaptureResult.CONTROL_ZOOM_RATIO);
                    Rect cropReg = res.get(CaptureResult.SCALER_CROP_REGION);
                    Rect activeArr = characteristics != null
                            ? characteristics.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE) : null;
                    burstIszActive = CAM_MAIN.equals(burstCameraId) && (lockedZoom >= 1.99f) && (resZoom != null)
                            && (resZoom <= lockedZoom * 0.65f);
                    burstProfileSlot = CAM_UW.equals(burstCameraId) ? 2
                            : (CAM_FRONT.equals(burstCameraId) ? 3 : (burstIszActive ? 1 : 0));
                    float cropZoom = (activeArr != null && cropReg != null && cropReg.width() > 0)
                            ? ((float) activeArr.width() / (float) cropReg.width()) : 1.0f;
                    float resZoomVal = (resZoom != null && resZoom >= 1.0f)
                            ? resZoom
                            : (burstIszActive ? Math.max(1.0f, lockedZoom / 2.0f) : Math.max(1.0f, lockedZoom));
                    burstDigitalCropZoom = Math.max(1.0f, Math.min(8.0f, Math.max(resZoomVal, cropZoom)));
                    Log.i(TAG, String.format(Locale.US,
                            "OPENISP_BURST_ISZ cam=%s slot=%d req_zoom=%.2f disp_zoom=%.2f res_zoom=%s crop_zoom=%.3f isz=%s digital_zoom=%.3f",
                            burstCameraId, burstProfileSlot, lockedZoom, burstDisplayZoom,
                            resZoom != null ? String.format(Locale.US, "%.3f", resZoom) : "null",
                            cropZoom, burstIszActive, burstDigitalCropZoom));

                    Integer prb = res.get(CaptureResult.CONTROL_POST_RAW_SENSITIVITY_BOOST);
                    float halBoost = (prb != null && prb > 0) ? (prb / 100.0f) : 1.0f;
                    float actualEttr = burstEttrGain;
                    if (burstEttrGain > 1.01f && burstMeteredProduct > 0.0) {
                        Integer aIso = res.get(CaptureResult.SENSOR_SENSITIVITY);
                        Long aExp = res.get(CaptureResult.SENSOR_EXPOSURE_TIME);
                        if (aIso != null && aIso > 0 && aExp != null && aExp > 0) {
                            actualEttr = (float) Math.max(1.0, Math.min(3.5,
                                    burstMeteredProduct / ((double) aIso * (double) aExp)));
                            lockedIso = aIso;
                            lockedExpNs = aExp;
                        }
                    }
                    burstPostRawBoost = halBoost * actualEttr;
                    Rational[] ncp = res.get(CaptureResult.SENSOR_NEUTRAL_COLOR_POINT);
                    if (ncp != null && ncp.length >= 3) {
                        for (int c = 0; c < 3; c++) {
                            burstAsShotNeutral[c] = (ncp[c] != null && ncp[c].getDenominator() != 0)
                                    ? ncp[c].floatValue() : 1.0f;
                        }
                    }
                    float[] bCct = new float[9];
                    float[] pCct = new float[9];
                    readTransformToFloat9(res.get(CaptureResult.COLOR_CORRECTION_TRANSFORM), bCct);
                    TotalCaptureResult prevRes = lastPreviewResult;
                    if (prevRes != null) {
                        readTransformToFloat9(prevRes.get(CaptureResult.COLOR_CORRECTION_TRANSFORM), pCct);
                    }
                    String selectedSrc;
                    if (l1FromIdentity(bCct) > 0.05f) {
                        System.arraycopy(bCct, 0, burstCct, 0, 9);
                        selectedSrc = "BURST_CCT";
                    } else if (l1FromIdentity(pCct) > 0.05f) {
                        System.arraycopy(pCct, 0, burstCct, 0, 9);
                        selectedSrc = "PREVIEW_CCT";
                    } else {
                        Arrays.fill(burstCct, 0f);
                        selectedSrc = "FALLBACK_CM1_CM2";
                    }
                    RggbChannelVector awbG = res.get(CaptureResult.COLOR_CORRECTION_GAINS);
                    String awbStr = (awbG != null)
                            ? String.format(Locale.US, "[%.3f,%.3f,%.3f,%.3f]",
                                    awbG.getRed(), awbG.getGreenEven(), awbG.getGreenOdd(), awbG.getBlue())
                            : "null";
                    Log.i(TAG, String.format(Locale.US,
                            "OPENISP_COLOR_META src=%s asn=[%.4f,%.4f,%.4f] awb=%s burst_cct=%s preview_cct=%s",
                            selectedSrc,
                            burstAsShotNeutral[0], burstAsShotNeutral[1], burstAsShotNeutral[2],
                            awbStr, fmtMat3(bCct), fmtMat3(pCct)));
                    LensShadingMap lsm = res.get(CaptureResult.STATISTICS_LENS_SHADING_CORRECTION_MAP);
                    if (lsm != null && lsm.getColumnCount() >= 2 && lsm.getRowCount() >= 2) {
                        int count = lsm.getGainFactorCount();
                        float[] tmp = new float[count];
                        lsm.copyGainFactors(tmp, 0);
                        ByteBuffer lbuf = ByteBuffer.allocateDirect(count * 4).order(ByteOrder.nativeOrder());
                        lbuf.asFloatBuffer().put(tmp);
                        burstLscBuf = lbuf;
                        burstLscW = lsm.getColumnCount();
                        burstLscH = lsm.getRowCount();
                    }
                    burstDngTemplate = dngTpl;
                }
                if (previewDup != null) {
                    previewEttrGain = burstEttrGain;
                }
                copiedFrames++;
            }
        } catch (Throwable t) {
            Log.e(TAG, "Frame copy failed idx=" + idx, t);
            synchronized (burstLock) { failedFrames++; }
        } finally {
            img.close();
            if (previewDup != null) {
                dispatchPreviewRawBuffer(previewDup, previewStride, frameTsNs, res, previewEttrGain, null);
            }
            checkBurstReady();
        }
    }

    private void checkBurstReady() {
        BurstJob job = null;
        int failed = 0;
        long captureMs = 0L;
        synchronized (burstLock) {
            if (!isCapturingBurst) return;
            if (copiedFrames + failedFrames < expectedFrames) return;
            failed = failedFrames;
            captureMs = System.currentTimeMillis() - burstStartMs;
            if (copiedFrames >= 1) {
                ByteBuffer[] bufs = new ByteBuffer[copiedFrames];
                int[] strides = new int[copiedFrames];
                float[] bls = new float[copiedFrames * 4];
                float[] nps = new float[copiedFrames * 6];
                int outIdx = 0;
                for (int i = 0; i < expectedFrames; i++) {
                    if (burstBuffers[i] != null) {
                        bufs[outIdx] = burstBuffers[i];
                        strides[outIdx] = burstRowStrides[i];
                        System.arraycopy(burstBlackLevels, i * 4, bls, outIdx * 4, 4);
                        System.arraycopy(burstNoiseProfiles, i * 6, nps, outIdx * 6, 6);
                        outIdx++;
                    }
                }
                job = new BurstJob(
                        bufs,
                        rawSize.getWidth(),
                        rawSize.getHeight(),
                        strides,
                        bls,
                        staticWhiteLevel,
                        nps,
                        staticCfaId,
                        (float) lockedIso,
                        lockedExpNs,
                        lockedZoom,
                        burstDisplayZoom,
                        burstIszActive,
                        burstProfileSlot,
                        burstCameraId,
                        burstDigitalCropZoom,
                        burstAsShotNeutral,
                        colorMatrix1.clone(),
                        colorMatrix2.clone(),
                        burstCct != null ? burstCct.clone() : new float[9],
                        burstLscBuf,
                        burstLscW,
                        burstLscH,
                        burstOrientationDeg,
                        burstAlphaShadow,
                        burstAlphaHighlight,
                        burstHdrHeadroomStops,
                        burstPostRawBoost,
                        burstWbMode,
                        burstWbStrength,
                        burstExposurePolicy,
                        burstRoiType,
                        burstRoiRect != null ? burstRoiRect.clone() : new float[]{0.325f, 0.325f, 0.675f, 0.675f},
                        burstSceneBv,
                        burstSaveDng && burstDngTemplate != null,
                        burstMfsr15x,
                        burstDngTemplate,
                        burstStartMs,
                        () -> releaseRawBuffers(bufs));
                job.vibrance = globalVibrance;
            }
            burstBuffers = null;
            burstDngTemplate = null;
            isCapturingBurst = false;
        }

        if (job != null) {
            Log.i(TAG, String.format(Locale.US, "OPENISP_BURST_COPIED frames=%d failed=%d capture_copy_ms=%d",
                    job.frameBuffers.length, failed, captureMs));
            listener.onBurstReady(job);
        } else {
            listener.onBurstCaptureFailed("All burst frames failed");
        }
    }

    private static float clamp01(float v) {
        return Math.max(0f, Math.min(1f, v));
    }

    private float clampZoom(float z) {
        return Math.max(minZoom, Math.min(maxZoom, z));
    }

    private int clampIso(int iso) {
        return Math.max(minIso, Math.min(maxIso, iso));
    }

    private long clampExp(long exp) {
        return Math.max(minExpNs, Math.min(maxExpNs, exp));
    }

    private int clampAeComp(int comp) {
        return Math.max(minAeComp, Math.min(maxAeComp, comp));
    }

    private static int degToExifOrientation(int deg) {
        switch ((deg % 360 + 360) % 360) {
            case 90: return ExifInterface.ORIENTATION_ROTATE_90;
            case 180: return ExifInterface.ORIENTATION_ROTATE_180;
            case 270: return ExifInterface.ORIENTATION_ROTATE_270;
            default: return ExifInterface.ORIENTATION_NORMAL;
        }
    }

    private static Size pickLargest(Size[] sizes) {
        Size best = sizes[0];
        for (Size s : sizes) {
            if ((long) s.getWidth() * s.getHeight() > (long) best.getWidth() * best.getHeight()) {
                best = s;
            }
        }
        return best;
    }

    private static Size pickBestPreview(Size[] sizes, int targetW, int targetH) {
        if (sizes == null || sizes.length == 0) return new Size(targetW, targetH);
        Size best = sizes[0];
        long bestDiff = Long.MAX_VALUE;
        for (Size s : sizes) {
            float aspect = (float) s.getWidth() / (float) s.getHeight();
            if (Math.abs(aspect - 4f / 3f) > 0.05f) continue;
            long diff = Math.abs(s.getWidth() - targetW) + Math.abs(s.getHeight() - targetH);
            if (diff < bestDiff) {
                bestDiff = diff;
                best = s;
            }
        }
        return best;
    }
}
