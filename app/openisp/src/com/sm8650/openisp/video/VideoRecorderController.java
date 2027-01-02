package com.sm8650.openisp.video;

import android.Manifest;
import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.Context;
import android.content.pm.PackageManager;
import android.graphics.Rect;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CameraMetadata;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;
import android.hardware.camera2.TotalCaptureResult;
import android.hardware.camera2.params.DynamicRangeProfiles;
import android.hardware.camera2.params.MeteringRectangle;
import android.hardware.camera2.params.OutputConfiguration;
import android.hardware.camera2.params.SessionConfiguration;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaFormat;
import android.media.MediaMuxer;
import android.media.MediaRecorder;
import android.net.Uri;
import android.os.Build;
import android.os.Environment;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.ParcelFileDescriptor;
import android.provider.MediaStore;
import android.util.Log;
import android.util.Range;
import android.util.Rational;
import android.view.Gravity;
import android.view.Surface;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.view.View;
import android.widget.FrameLayout;

import com.sm8650.openisp.audio.StereoDeadChannelGuard;
import com.sm8650.openisp.camera.ExposureControlState;

import java.nio.ByteBuffer;
import java.text.SimpleDateFormat;
import java.util.Collections;
import java.util.Date;
import java.util.Locale;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executor;
import java.util.concurrent.TimeUnit;

/**
 * Production Route 2 Video Pipeline (Photo-Mode Tone & Color Parity):
 * Camera2 (4K 60fps 10-bit HLG10, EDGE=OFF, NR=MINIMAL, OIS=ON, optional EIS)
 *   -> Hlg10GlPipeline (Adreno 750 GLES 3.2 10-bit R10G10B10A2 BT.2020 HLG soft-shoulder HNCS shader)
 *   -> MediaCodec HEVC Main10 (configurable 60..240 Mbps) + 48kHz Stereo AAC 256kbps -> MediaMuxer MP4.
 */
public final class VideoRecorderController {
    private static final String TAG = "OpenISP_Video";

    public static final String PROFILE_HNCS = "hncs";
    public static final String PROFILE_HNCS_CLEAN = "hncs_clean";
    public static final String PROFILE_BYPASS = "bypass";
    public static final String PROFILE_CLEAN = PROFILE_BYPASS;

    private static final int VIDEO_W = 3840;
    private static final int VIDEO_H = 2160;
    private static final int PREV_PORTRAIT_W = 1080;
    private static final int PREV_PORTRAIT_H = 1920;

    private static final int AUDIO_SAMPLE_RATE = 48000;
    private static final int AUDIO_CHANNELS = 2;
    private static final int AUDIO_BITRATE = 256_000;

    public interface Listener {
        void onVideoStatus(String status);
        void onVideoStateChanged(boolean recording, String badge);
        void onVideoCapabilities(String cameraId, int minIso, int maxIso, long minExpNs, long maxExpNs,
                                 float minZoom, float maxZoom, int minAeComp, int maxAeComp, float aeStepEv);
        void onVideoMetrics(int iso, long expNs, float focusDist, double measuredFps, long elapsedMs, boolean recording);
        void onVideoFocusLocked(boolean success);
        void onVideoSaved(String summary, Uri uri, String displayName);
    }

    private final Context context;
    private final CameraManager cameraManager;
    private final SurfaceView surfaceView;
    private final Listener listener;

    private String cameraId = "0";
    private String ispProfile = PROFILE_BYPASS;
    private int requestedFps = 60;
    private int activeFps = 60;
    private int bitrateMbps = 180;
    private boolean eisEnabled = false;
    private float currentZoom = 1.0f;
    private int deviceOrientationDeg = 0;
    private int sensorOrientationDeg = 90;
    private boolean isFrontCamera = false;
    private int targetPrevBufW = PREV_PORTRAIT_W;
    private int targetPrevBufH = PREV_PORTRAIT_H;

    // Sensor static capabilities for Pro exposure & focus
    private Rect activeArrayRect = new Rect(0, 0, 4000, 3000);
    private int minIso = 100;
    private int maxIso = 12800;
    private long minExpNs = 100_000L;
    private long maxExpNs = 33_333_333L;
    private float minZoom = 1.0f;
    private float maxZoom = 8.0f;
    private int minAeComp = -12;
    private int maxAeComp = 12;
    private float aeStepEv = 1f / 6f;
    private boolean hasAutoFocus = true;

    // Pro exposure & tap focus state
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
        if (VideoRecorderController.this.started && VideoRecorderController.this.captureSession != null) {
            updateRepeatingRequest();
        }
    };

    private HandlerThread camThread;
    private Handler camHandler;
    private Executor camExecutor;

    private CameraDevice cameraDevice;
    private CameraCaptureSession captureSession;
    private CameraCharacteristics characteristics;
    private Hlg10GlPipeline glPipeline;
    private Surface glCameraInputSurface;

    private volatile boolean started = false;
    private volatile boolean surfaceReady = false;
    private volatile int surfaceWidth = 0;
    private volatile int surfaceHeight = 0;
    private volatile boolean isRecording = false;
    private volatile boolean stopRequested = false;

    private volatile int pendingAutoRecordSec = 0;

    // Video + Audio Encoder / Muxer state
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
    private volatile long recordStartWallMs = 0;

    // Per-session capture telemetry
    private int previewMetricTick = 0;
    private int captureFrameCount = 0;
    private long firstSensorTsNs = -1;
    private long lastSensorTsNs = -1;
    private double lastSensorFrameDurMs = 0.0;
    private int lastResultEdge = -1;
    private int lastResultNr = -1;

    private final View.OnLayoutChangeListener parentLayoutListener =
            (v, l, t, r, b, ol, ot, or_, ob) -> {
                if (!VideoRecorderController.this.started) return;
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
                        initGlAndOpenSession(requestedFps);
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
                camHandler.post(() -> initGlAndOpenSession(requestedFps));
            }
        }

        @Override
        public void surfaceDestroyed(SurfaceHolder holder) {
            surfaceReady = false;
            surfaceWidth = 0;
            surfaceHeight = 0;
        }
    };

    public VideoRecorderController(Context ctx, SurfaceView sv, Listener l) {
        this.context = ctx.getApplicationContext();
        this.cameraManager = (CameraManager) ctx.getSystemService(Context.CAMERA_SERVICE);
        this.surfaceView = sv;
        this.listener = l;
    }

    public void setCameraId(String camId) {
        this.cameraId = (camId == null || camId.isEmpty()) ? "0" : camId;
    }

    public void setBitrateMbps(int mbps) {
        this.bitrateMbps = Math.max(20, Math.min(240, mbps));
    }

    public int getBitrateMbps() {
        return bitrateMbps;
    }

    public void setEisEnabled(boolean eis) {
        this.eisEnabled = eis;
        if (started && captureSession != null && camHandler != null) {
            camHandler.post(this::updateRepeatingRequest);
        }
    }

    public void setIspProfile(String profile) {
        if (PROFILE_HNCS_CLEAN.equalsIgnoreCase(profile) || "clean".equalsIgnoreCase(profile)) {
            this.ispProfile = PROFILE_HNCS_CLEAN;
        } else if (PROFILE_BYPASS.equalsIgnoreCase(profile) || "minimal".equalsIgnoreCase(profile)) {
            this.ispProfile = PROFILE_BYPASS;
        } else {
            this.ispProfile = PROFILE_HNCS;
        }
        applyGlGradeParams();
    }

    public String getIspProfile() {
        return ispProfile;
    }

    public void setRequestedFps(int fps) {
        this.requestedFps = (fps <= 30) ? 30 : 60;
        this.activeFps = this.requestedFps;
    }

    public int getRequestedFps() {
        return requestedFps;
    }

    public void setZoom(float zoom) {
        this.currentZoom = Math.max(minZoom, Math.min(maxZoom, zoom));
        if (started && captureSession != null && camHandler != null) {
            camHandler.post(this::updateRepeatingRequest);
        }
    }

    public void switchCamera(String targetCameraId, float initialZoom) {
        if (isRecording) return;
        this.cameraId = (targetCameraId == null || targetCameraId.isEmpty()) ? "0" : targetCameraId;
        this.currentZoom = Math.max(1.0f, initialZoom);
        this.tapAfActive = false;
        this.activeMeteringAreas = null;
        if (started && camHandler != null) {
            camHandler.post(() -> {
                closeCameraInternal();
                openCameraInternal();
            });
        }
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
            // Map portrait screen (u, v) to sensor active array coordinates
            float sx, sy;
            if (sensorOrientationDeg == 90) {
                sx = v;
                sy = 1.0f - u;
            } else if (sensorOrientationDeg == 270) {
                sx = 1.0f - v;
                sy = isFrontCamera ? (1.0f - u) : u;
            } else if (sensorOrientationDeg == 180) {
                sx = 1.0f - u;
                sy = 1.0f - v;
            } else {
                sx = u;
                sy = v;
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

    public void setDeviceOrientationDeg(int deg) {
        this.deviceOrientationDeg = deg;
    }

    public void setPendingAutoRecordSec(int sec) {
        this.pendingAutoRecordSec = Math.max(0, Math.min(30, sec));
    }

    public boolean isRecording() {
        return isRecording;
    }

    private void applyGlGradeParams() {
        if (glPipeline == null) return;
        if (PROFILE_BYPASS.equals(ispProfile)) {
            glPipeline.setGradeParams(false, 1.0f, 1.0f, 0.0f, 1.0f);
        } else if (PROFILE_HNCS_CLEAN.equals(ispProfile)) {
            glPipeline.setGradeParams(true, 0.82f, 0.96f, 0.65f, 1.00f);
        } else {
            glPipeline.setGradeParams(true, 0.82f, 0.96f, 0.45f, 1.00f);
        }
    }

    public void start() {
        if (started) return;
        started = true;
        stopRequested = false;
        camThread = new HandlerThread("OpenISP-Video");
        camThread.start();
        camHandler = new Handler(camThread.getLooper());
        camExecutor = r -> {
            if (camHandler != null) camHandler.post(r);
        };

        surfaceView.getHolder().addCallback(holderCallback);
        surfaceView.post(() -> {
            View p = (View) surfaceView.getParent();
            if (p != null) p.addOnLayoutChangeListener(parentLayoutListener);
        });
        Surface s = surfaceView.getHolder().getSurface();
        if (s != null && s.isValid()) {
            surfaceReady = true;
            android.graphics.Rect f = surfaceView.getHolder().getSurfaceFrame();
            if (f != null && f.width() > 0 && f.height() > 0) {
                surfaceWidth = f.width();
                surfaceHeight = f.height();
            }
        }
        camHandler.post(this::openCameraInternal);
    }

    public void stop() {
        if (!started) return;
        started = false;
        if (isRecording) {
            stopRecordingInternal();
        }
        surfaceView.getHolder().removeCallback(holderCallback);
        surfaceView.post(() -> {
            View p = (View) surfaceView.getParent();
            if (p != null) p.removeOnLayoutChangeListener(parentLayoutListener);
        });
        if (camHandler != null) {
            camHandler.removeCallbacks(clearTapAfRunnable);
            CountDownLatch closeLatch = new CountDownLatch(1);
            camHandler.post(() -> {
                try {
                    closeCameraInternal();
                } finally {
                    closeLatch.countDown();
                }
            });
            try {
                closeLatch.await(1500, TimeUnit.MILLISECONDS);
            } catch (InterruptedException ignored) {}
        }
        if (camThread != null) {
            camThread.quitSafely();
            try {
                camThread.join(1500);
            } catch (InterruptedException ignored) {}
            camThread = null;
            camHandler = null;
            camExecutor = null;
        }
    }

    public void toggleRecording() {
        if (camHandler == null) return;
        if (isRecording) {
            camHandler.post(this::stopRecordingInternal);
        } else {
            camHandler.post(this::startRecordingInternal);
        }
    }

    public void startRecording() {
        if (camHandler == null || isRecording) return;
        camHandler.post(this::startRecordingInternal);
    }

    public void stopRecording() {
        if (camHandler == null || !isRecording) return;
        camHandler.post(this::stopRecordingInternal);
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
            FrameLayout.LayoutParams lp = new FrameLayout.LayoutParams(targetW, targetH, Gravity.CENTER);
            surfaceView.setLayoutParams(lp);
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
            targetPrevBufW = swapAxes ? PREV_PORTRAIT_W : PREV_PORTRAIT_H;
            targetPrevBufH = swapAxes ? PREV_PORTRAIT_H : PREV_PORTRAIT_W;

            Rect aa = characteristics.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE);
            if (aa != null) activeArrayRect = aa;

            Range<Integer> isoRange = characteristics.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE);
            if (isoRange != null) {
                minIso = Math.max(50, isoRange.getLower());
                maxIso = Math.max(minIso, isoRange.getUpper());
            }
            Range<Long> expRange = characteristics.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE);
            if (expRange != null) {
                minExpNs = Math.max(20_000L, expRange.getLower());
                maxExpNs = Math.min(1_000_000_000L, expRange.getUpper());
            }
            if (Build.VERSION.SDK_INT >= 30) {
                Range<Float> zr = characteristics.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE);
                if (zr != null) {
                    minZoom = Math.max(1.0f, zr.getLower());
                    maxZoom = Math.max(2.0f, zr.getUpper());
                }
            }
            Range<Integer> aeRange = characteristics.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE);
            Rational aeStep = characteristics.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP);
            if (aeRange != null) {
                minAeComp = aeRange.getLower();
                maxAeComp = aeRange.getUpper();
            }
            if (aeStep != null && aeStep.floatValue() > 0f) {
                aeStepEv = aeStep.floatValue();
            }
            Float minFocus = characteristics.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE);
            hasAutoFocus = (minFocus != null && minFocus > 0f);
            currentZoom = Math.max(minZoom, Math.min(maxZoom, currentZoom));

            listener.onVideoCapabilities(cameraId, minIso, maxIso, minExpNs, maxExpNs,
                    minZoom, maxZoom, minAeComp, maxAeComp, aeStepEv);

            boolean hasHlg10 = false;
            if (Build.VERSION.SDK_INT >= 33) {
                DynamicRangeProfiles drp = characteristics.get(
                        CameraCharacteristics.REQUEST_AVAILABLE_DYNAMIC_RANGE_PROFILES);
                if (drp != null) {
                    hasHlg10 = drp.getSupportedProfiles().contains(DynamicRangeProfiles.HLG10);
                }
            }
            Log.i(TAG, "OPENISP_VIDEO_CAPS cam=" + cameraId
                    + " hasHlg10=" + hasHlg10 + " profile=" + ispProfile
                    + " reqFps=" + requestedFps + " bitrate=" + bitrateMbps + "Mbps eis=" + eisEnabled);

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
                        initGlAndOpenSession(requestedFps);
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
                    Log.e(TAG, "CameraDevice onError=" + error);
                    camera.close();
                    cameraDevice = null;
                    listener.onVideoStatus("Video camera error: " + error);
                }
            }, camHandler);
        } catch (SecurityException se) {
            listener.onVideoStatus("CAMERA permission missing");
        } catch (Exception e) {
            Log.e(TAG, "openCameraInternal failed", e);
            listener.onVideoStatus("Open video camera failed: " + e.getMessage());
        }
    }

    private void closeSessionInternal() {
        if (captureSession != null) {
            try { captureSession.stopRepeating(); } catch (Exception ignored) {}
            try { captureSession.close(); } catch (Exception ignored) {}
            captureSession = null;
        }
    }

    private void closeCameraInternal() {
        closeSessionInternal();
        if (glPipeline != null) {
            glPipeline.release();
            glPipeline = null;
            glCameraInputSurface = null;
        }
        if (cameraDevice != null) {
            try { cameraDevice.close(); } catch (Exception ignored) {}
            cameraDevice = null;
        }
    }

    private void initGlAndOpenSession(int targetFps) {
        if (cameraDevice == null || !surfaceReady || camExecutor == null) return;
        Surface displaySurface = surfaceView.getHolder().getSurface();
        if (displaySurface == null || !displaySurface.isValid()) return;

        activeFps = targetFps;
        closeSessionInternal();
        if (glPipeline != null) {
            glPipeline.release();
            glPipeline = null;
            glCameraInputSurface = null;
        }

        try {
            glPipeline = new Hlg10GlPipeline(VIDEO_W, VIDEO_H, sensorOrientationDeg, isFrontCamera);
            applyGlGradeParams();
            int pw = surfaceWidth > 0 ? surfaceWidth : targetPrevBufW;
            int ph = surfaceHeight > 0 ? surfaceHeight : targetPrevBufH;
            glCameraInputSurface = glPipeline.init(displaySurface, pw, ph);
            if (glCameraInputSurface == null || !glCameraInputSurface.isValid()) {
                throw new IllegalStateException("Hlg10GlPipeline init returned invalid camera surface");
            }

            OutputConfiguration glCfg = new OutputConfiguration(glCameraInputSurface);
            if (Build.VERSION.SDK_INT >= 33) {
                glCfg.setDynamicRangeProfile(DynamicRangeProfiles.HLG10);
                glCfg.setStreamUseCase(CameraMetadata.SCALER_AVAILABLE_STREAM_USE_CASES_VIDEO_RECORD);
            }

            CaptureRequest.Builder sessionParams = cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_RECORD);
            applyIspControls(sessionParams, targetFps);

            SessionConfiguration sc = new SessionConfiguration(
                    SessionConfiguration.SESSION_REGULAR,
                    Collections.singletonList(glCfg),
                    camExecutor,
                    new CameraCaptureSession.StateCallback() {
                        @Override
                        public void onConfigured(CameraCaptureSession session) {
                            captureSession = session;
                            Log.i(TAG, "OPENISP_VIDEO_GL_SESSION_OK cam=" + cameraId + " fps=" + targetFps
                                    + " 10bitGL=" + glPipeline.isTenBitActive()
                                    + " hlgExt=" + glPipeline.hasHlgColorspace()
                                    + " profile=" + ispProfile);
                            updateRepeatingRequest();
                            listener.onVideoStateChanged(false,
                                    "快速 4K" + targetFps + " HLG10 · " + bitrateMbps + "M");
                            listener.onVideoStatus("快速 4K" + targetFps + " HLG10 (ISP直出) · " + bitrateMbps + "Mbps");

                            if (pendingAutoRecordSec > 0) {
                                int sec = pendingAutoRecordSec;
                                pendingAutoRecordSec = 0;
                                camHandler.postDelayed(() -> {
                                    if (started && !isRecording) {
                                        Log.i(TAG, "AUTO_RECORD starting for " + sec + "s");
                                        startRecordingInternal();
                                        camHandler.postDelayed(() -> {
                                            if (isRecording) {
                                                Log.i(TAG, "AUTO_RECORD stopping after " + sec + "s");
                                                stopRecordingInternal();
                                            }
                                        }, sec * 1000L);
                                    }
                                }, 1400L);
                            }
                        }

                        @Override
                        public void onConfigureFailed(CameraCaptureSession session) {
                            Log.w(TAG, "OPENISP_VIDEO_GL_SESSION_FAIL cam=" + cameraId + " fps=" + targetFps);
                            if (targetFps > 30) {
                                initGlAndOpenSession(30);
                            } else {
                                listener.onVideoStatus("Video GL session configure failed");
                            }
                        }
                    });
            sc.setSessionParameters(sessionParams.build());
            cameraDevice.createCaptureSession(sc);
        } catch (Exception e) {
            Log.e(TAG, "initGlAndOpenSession failed", e);
            listener.onVideoStatus("Video GL init failed: " + e.getMessage());
        }
    }

    private void applyIspControls(CaptureRequest.Builder b, int fps) {
        b.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO);
        b.set(CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.CONTROL_AWB_MODE_AUTO);
        b.set(CaptureRequest.CONTROL_AF_MODE,
                !hasAutoFocus ? CaptureRequest.CONTROL_AF_MODE_OFF
                              : (tapAfActive ? CaptureRequest.CONTROL_AF_MODE_AUTO
                                             : CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO));
        b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, new Range<>(fps, fps));
        b.set(CaptureRequest.CONTROL_ZOOM_RATIO, Math.max(minZoom, Math.min(maxZoom, currentZoom)));

        if (activeMeteringAreas != null) {
            b.set(CaptureRequest.CONTROL_AF_REGIONS, activeMeteringAreas);
            b.set(CaptureRequest.CONTROL_AE_REGIONS, activeMeteringAreas);
        }

        // Pure OIS (zero crop) or OIS + EIS
        b.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE,
                eisEnabled ? CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_ON
                           : CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF);
        b.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE,
                CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_ON);

        // Zero artificial sharpening always
        b.set(CaptureRequest.EDGE_MODE, CaptureRequest.EDGE_MODE_OFF);
        b.set(CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE,
                CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE_OFF);
        if (PROFILE_HNCS_CLEAN.equals(ispProfile)) {
            b.set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_OFF);
        } else {
            b.set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_MINIMAL);
        }

        // Pro Exposure controls (ISO / Shutter / EV)
        ExposureControlState st;
        synchronized (expLock) {
            st = expState.copy();
        }
        if (st.isoLocked || st.shutterLocked) {
            b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF);
            int targetIso = st.isoLocked ? st.manualIso : lastAutoIso;
            long targetExp = st.shutterLocked ? st.manualExpNs : lastAutoExpNs;
            // Clamp manual shutter to frame duration ceiling so 60fps doesn't stall unexpectedly
            long maxFrameExp = Math.max(minExpNs, (long) (1_000_000_000L / Math.max(1, fps)));
            targetExp = Math.max(minExpNs, Math.min(Math.min(maxExpNs, maxFrameExp), targetExp));
            targetIso = Math.max(minIso, Math.min(maxIso, targetIso));
            b.set(CaptureRequest.SENSOR_SENSITIVITY, targetIso);
            b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, targetExp);
        } else {
            b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON);
            int aeComp = st.evLocked ? Math.max(minAeComp, Math.min(maxAeComp, Math.round(st.manualEv / aeStepEv))) : 0;
            b.set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, aeComp);
        }
    }

    private void updateRepeatingRequest() {
        if (cameraDevice == null || captureSession == null || glCameraInputSurface == null) return;
        try {
            CaptureRequest.Builder b = cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_RECORD);
            b.addTarget(glCameraInputSurface);
            applyIspControls(b, activeFps);
            captureSession.setRepeatingRequest(b.build(), captureCallback, camHandler);
        } catch (Exception e) {
            Log.e(TAG, "updateRepeatingRequest failed", e);
        }
    }

    private void triggerAfPulse() {
        if (cameraDevice == null || captureSession == null || glCameraInputSurface == null) return;
        try {
            CaptureRequest.Builder b = cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_RECORD);
            b.addTarget(glCameraInputSurface);
            applyIspControls(b, activeFps);
            if (hasAutoFocus) {
                b.set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_START);
            }
            captureSession.capture(b.build(), captureCallback, camHandler);
            updateRepeatingRequest();
        } catch (Exception e) {
            Log.w(TAG, "triggerAfPulse failed", e);
        }
    }

    private void startRecordingInternal() {
        if (isRecording || glPipeline == null || captureSession == null) return;

        stopRequested = false;
        captureFrameCount = 0;
        firstSensorTsNs = -1;
        lastSensorTsNs = -1;
        encodedFrameCount = 0;
        encodedBytes = 0;
        firstVideoPtsUs = -1;
        lastVideoPtsUs = -1;
        synchronized (muxerLock) {
            videoTrackIndex = -1;
            audioTrackIndex = -1;
            muxerStarted = false;
        }

        releaseEncoderResources();

        try {
            // 1. Configure 10-bit HEVC Main10 HLG video encoder
            int bps = bitrateMbps * 1_000_000;
            MediaFormat vFmt = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_HEVC, VIDEO_W, VIDEO_H);
            vFmt.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface);
            vFmt.setInteger(MediaFormat.KEY_BIT_RATE, bps);
            vFmt.setInteger(MediaFormat.KEY_FRAME_RATE, activeFps);
            vFmt.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1);
            vFmt.setInteger(MediaFormat.KEY_PROFILE, MediaCodecInfo.CodecProfileLevel.HEVCProfileMain10);
            vFmt.setInteger(MediaFormat.KEY_COLOR_STANDARD, MediaFormat.COLOR_STANDARD_BT2020);
            vFmt.setInteger(MediaFormat.KEY_COLOR_TRANSFER, MediaFormat.COLOR_TRANSFER_HLG);
            vFmt.setInteger(MediaFormat.KEY_COLOR_RANGE, MediaFormat.COLOR_RANGE_LIMITED);

            videoEncoder = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_HEVC);
            videoEncoder.configure(vFmt, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
            encoderSurface = videoEncoder.createInputSurface();

            // 2. Configure 48kHz Stereo AAC 256kbps audio encoder (if RECORD_AUDIO granted)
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
                    Log.w(TAG, "Audio setup failed, continuing video-only: " + ae.getMessage());
                    releaseAudioResources();
                    audioEnabled = false;
                }
            } else {
                Log.i(TAG, "RECORD_AUDIO not granted; recording video-only");
            }

            // 3. Create MediaStore MP4 + MediaMuxer
            String ts = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
            outputDisplayName = String.format(Locale.US, "OPENISP_FAST_4K%d_HLG_%dM_%s.mp4",
                    activeFps, bitrateMbps, ts);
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
            int orientHint = (sensorOrientationDeg + deviceOrientationDeg) % 360;
            muxer.setOrientationHint(orientHint);

            // 4. Start audio first so audio track format is registered before first video IDR arrives
            isRecording = true;
            recordStartWallMs = System.currentTimeMillis();

            if (audioEnabled && audioEncoder != null && audioRecord != null) {
                audioEncoder.start();
                audioRecord.startRecording();
                audioCaptureThread = new Thread(this::audioCaptureLoop, "OpenISP-AudioCap");
                audioDrainThread = new Thread(this::audioDrainLoop, "OpenISP-AudioDrain");
                audioCaptureThread.start();
                audioDrainThread.start();
            }

            videoEncoder.start();
            videoDrainThread = new Thread(this::videoDrainLoop, "OpenISP-VideoDrain");
            videoDrainThread.start();

            // Zero-reconfig instant attach to live 4K60 GL shader pipeline
            glPipeline.setEncoderSurface(encoderSurface);

            listener.onVideoStateChanged(true, "REC 快速 4K" + activeFps + " · " + bitrateMbps + "M");
            listener.onVideoStatus("REC 快速 4K" + activeFps + " HLG10 (" + bitrateMbps + "M"
                    + (audioEnabled ? "+AAC" : "") + ")");
        } catch (Exception e) {
            Log.e(TAG, "startRecordingInternal failed", e);
            isRecording = false;
            cleanupFailedOutput();
            releaseEncoderResources();
            listener.onVideoStatus("Record start failed: " + e.getMessage());
        }
    }

    private void tryStartMuxerLocked() {
        if (muxerStarted || muxer == null) return;
        boolean videoReady = videoTrackIndex >= 0;
        boolean audioReady = !audioEnabled || audioTrackIndex >= 0;
        if (videoReady && audioReady) {
            muxer.start();
            muxerStarted = true;
            muxerLock.notifyAll();
            Log.i(TAG, "OPENISP_MUXER_STARTED videoTrack=" + videoTrackIndex
                    + " audioTrack=" + audioTrackIndex);
        }
    }

    private void waitForMuxerStarted() {
        synchronized (muxerLock) {
            long deadline = System.currentTimeMillis() + 1500L;
            while (!muxerStarted && !stopRequested && System.currentTimeMillis() < deadline) {
                try {
                    muxerLock.wait(50);
                } catch (InterruptedException ignored) {
                    break;
                }
            }
        }
    }

    private void audioCaptureLoop() {
        final int bytesPerFrame = AUDIO_CHANNELS * 2; // 16-bit stereo = 4 bytes/sample
        final byte[] pcmBuf = new byte[4096];
        final StereoDeadChannelGuard channelGuard = new StereoDeadChannelGuard();
        long totalSamples = 0;
        while (!stopRequested) {
            int read = 0;
            try {
                read = audioRecord.read(pcmBuf, 0, pcmBuf.length);
            } catch (Exception e) {
                break;
            }
            if (read <= 0) continue;
            int inIdx = -1;
            try {
                inIdx = audioEncoder.dequeueInputBuffer(10_000);
            } catch (Exception e) {
                break;
            }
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
        // Signal EOS to audio encoder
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
            try {
                idx = audioEncoder.dequeueOutputBuffer(info, 20_000);
            } catch (Exception e) {
                break;
            }
            if (idx == MediaCodec.INFO_TRY_AGAIN_LATER) {
                if (stopRequested && audioCaptureThread != null && !audioCaptureThread.isAlive()) {
                    // Wait for EOS
                    continue;
                }
            } else if (idx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                MediaFormat outFmt = audioEncoder.getOutputFormat();
                Log.i(TAG, "OPENISP_AUDIO_OUT_FORMAT " + outFmt);
                synchronized (muxerLock) {
                    audioTrackIndex = muxer.addTrack(outFmt);
                    tryStartMuxerLocked();
                }
            } else if (idx >= 0) {
                ByteBuffer buf = audioEncoder.getOutputBuffer(idx);
                if ((info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0) {
                    info.size = 0;
                }
                if (info.size > 0 && buf != null) {
                    waitForMuxerStarted();
                    synchronized (muxerLock) {
                        if (muxerStarted && audioTrackIndex >= 0) {
                            buf.position(info.offset);
                            buf.limit(info.offset + info.size);
                            muxer.writeSampleData(audioTrackIndex, buf, info);
                        }
                    }
                }
                audioEncoder.releaseOutputBuffer(idx, false);
                if ((info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                    break;
                }
            }
        }
    }

    private void videoDrainLoop() {
        MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
        while (true) {
            int idx;
            try {
                idx = videoEncoder.dequeueOutputBuffer(info, 25_000);
            } catch (Exception e) {
                Log.w(TAG, "video dequeueOutputBuffer stopped: " + e.getMessage());
                break;
            }
            if (idx == MediaCodec.INFO_TRY_AGAIN_LATER) {
                if (stopRequested) continue;
            } else if (idx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                MediaFormat outFmt = videoEncoder.getOutputFormat();
                Log.i(TAG, "OPENISP_VIDEO_OUT_FORMAT " + outFmt);
                synchronized (muxerLock) {
                    videoTrackIndex = muxer.addTrack(outFmt);
                    tryStartMuxerLocked();
                }
            } else if (idx >= 0) {
                ByteBuffer buf = videoEncoder.getOutputBuffer(idx);
                if ((info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0) {
                    info.size = 0;
                }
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
                if ((info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                    break;
                }
            }
        }
    }

    private final CameraCaptureSession.CaptureCallback captureCallback =
            new CameraCaptureSession.CaptureCallback() {
        @Override
        public void onCaptureCompleted(CameraCaptureSession session,
                                       CaptureRequest request,
                                       TotalCaptureResult result) {
            Long ts = result.get(CaptureResult.SENSOR_TIMESTAMP);
            Long dur = result.get(CaptureResult.SENSOR_FRAME_DURATION);
            Long exp = result.get(CaptureResult.SENSOR_EXPOSURE_TIME);
            Integer iso = result.get(CaptureResult.SENSOR_SENSITIVITY);
            Float fd = result.get(CaptureResult.LENS_FOCUS_DISTANCE);
            Integer afState = result.get(CaptureResult.CONTROL_AF_STATE);
            Integer edge = result.get(CaptureResult.EDGE_MODE);
            Integer nr = result.get(CaptureResult.NOISE_REDUCTION_MODE);
            Range<Integer> fpsRange = result.get(CaptureResult.CONTROL_AE_TARGET_FPS_RANGE);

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
                    listener.onVideoFocusLocked(true);
                } else if (afState == CaptureResult.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED) {
                    pendingAfTrigger = false;
                    listener.onVideoFocusLocked(false);
                }
            }

            if (!isRecording) {
                previewMetricTick++;
                if (previewMetricTick % 15 == 0) {
                    listener.onVideoMetrics(curIso, curExp, curFd, activeFps, 0L, false);
                }
                return;
            }

            captureFrameCount++;
            if (ts != null) {
                if (firstSensorTsNs < 0) firstSensorTsNs = ts;
                lastSensorTsNs = ts;
            }
            if (dur != null) lastSensorFrameDurMs = dur / 1e6;
            if (edge != null) lastResultEdge = edge;
            if (nr != null) lastResultNr = nr;

            double measuredFps = 0.0;
            if (captureFrameCount > 1 && lastSensorTsNs > firstSensorTsNs) {
                measuredFps = (captureFrameCount - 1) * 1e9 / (double) (lastSensorTsNs - firstSensorTsNs);
            }

            if (captureFrameCount == 1 || captureFrameCount % 60 == 0) {
                Log.i(TAG, String.format(Locale.US,
                        "OPENISP_VIDEO_FRAME #%d profile=%s reqFps=%d fpsRange=%s measFps=%.2f "
                                + "frameDur=%.2fms iso=%d exp=%.2fms resEdge=%d resNr=%d encFrames=%d",
                        captureFrameCount, ispProfile, activeFps,
                        fpsRange != null ? fpsRange.toString() : "null",
                        measuredFps, lastSensorFrameDurMs, curIso, curExp / 1e6,
                        lastResultEdge, lastResultNr, encodedFrameCount));
            }

            if (captureFrameCount % 15 == 0) {
                long elapsedMs = System.currentTimeMillis() - recordStartWallMs;
                listener.onVideoMetrics(curIso, curExp, curFd, measuredFps, elapsedMs, true);
            }
        }
    };

    private void stopRecordingInternal() {
        if (!isRecording) return;
        isRecording = false;
        stopRequested = true;

        if (glPipeline != null) {
            glPipeline.stopEncoderOutput();
        }
        synchronized (muxerLock) {
            muxerLock.notifyAll();
        }

        try {
            if (videoEncoder != null) {
                videoEncoder.signalEndOfInputStream();
            }
        } catch (Exception e) {
            Log.w(TAG, "signalEndOfInputStream failed", e);
        }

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
                try {
                    context.getContentResolver().update(savedUri, cv, null, null);
                } catch (Exception e) {
                    Log.w(TAG, "Failed to clear IS_PENDING", e);
                }
                String summary = String.format(Locale.US,
                        "Saved %s | %.1fs | %df (%.1ffps) | %.1fMbps%s",
                        savedName, durSec, frames, realFps, mbps, hadAudio ? " +AAC" : "");
                Log.i(TAG, "OPENISP_VIDEO_DONE " + summary);
                listener.onVideoSaved(summary, savedUri, savedName);
            } else {
                try {
                    context.getContentResolver().delete(savedUri, null, null);
                } catch (Exception ignored) {}
                listener.onVideoStatus("Recording produced 0 frames");
            }
        }

        listener.onVideoStateChanged(false, "快速 4K" + activeFps + " HLG10 · " + bitrateMbps + "M");
    }

    private void cleanupFailedOutput() {
        if (outputUri != null) {
            try {
                context.getContentResolver().delete(outputUri, null, null);
            } catch (Exception ignored) {}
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
                if (muxerStarted) {
                    try { muxer.stop(); } catch (Exception ignored) {}
                }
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
}
