package com.sm8650.openisp.ui;

import android.Manifest;
import android.content.ContentResolver;
import android.content.ContentUris;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.ActivityInfo;
import android.content.pm.PackageManager;
import android.database.Cursor;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
import android.hardware.SensorManager;
import android.hardware.camera2.TotalCaptureResult;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.provider.MediaStore;
import android.util.Log;
import android.view.GestureDetector;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.OrientationEventListener;
import android.view.ScaleGestureDetector;
import android.view.SurfaceView;
import android.view.ViewGroup;
import android.widget.FrameLayout;
import android.widget.Toast;

import androidx.activity.ComponentActivity;
import androidx.activity.SystemBarStyle;
import androidx.activity.EdgeToEdge;

import com.sm8650.openisp.camera.Camera2Controller;
import com.sm8650.openisp.camera.ExposureControlState;
import com.sm8650.openisp.livephoto.LivePhotoController;
import com.sm8650.openisp.pipeline.BurstJob;
import com.sm8650.openisp.pipeline.CaptureQueue;
import com.sm8650.openisp.rawvideo.RawVideoRecorderController;
import com.sm8650.openisp.settings.OpenIspSettings;
import com.sm8650.openisp.video.VideoRecorderController;

import java.io.InputStream;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

public class MainActivity extends ComponentActivity {
    private static final String TAG = "OpenISP";
    private static final int REQ_CAMERA = 1001;
    private static final String PREFS_NAME = "openisp_prefs";

    private static final float[] HDR_STOPS_OPTIONS = {2.3f, 2.8f, 1.8f, 0.0f};
    private static final int[] FRAME_OPTIONS = {0, 8, 6, 4};

    private static final int DRAWER_NONE = 0;
    private static final int DRAWER_ISO = 1;
    private static final int DRAWER_SHUTTER = 2;
    private static final int DRAWER_EV = 3;

    private static final int LED_IDLE = 0;
    private static final int LED_CAPTURING = 1;
    private static final int LED_PROCESSING = 2;
    private static final int LED_RECORDING = 3;
    private static final int LED_SAVED = 4;
    private static final int LED_ERROR = 5;
    private static final int LED_LIVE_POST = 6;

    private final Handler uiHandler = new Handler(Looper.getMainLooper());
    private final Runnable resetLedRunnable = this::resetLedToSteadyState;
    private final ExecutorService modeSwitchExecutor = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "OpenISP-ModeSwitch");
        t.setPriority(Thread.NORM_PRIORITY + 1);
        return t;
    });
    private final AtomicInteger modeSwitchGen = new AtomicInteger(0);

    private void resetLedToSteadyState() {
        boolean rec = (currentMode == 1 && videoController != null && videoController.isRecording())
                || (currentMode == 2 && rawVideoController != null && rawVideoController.isRecording());
        boolean livePost = (currentMode == 3 && livePhotoController != null && livePhotoController.getActivePostRolls() > 0);
        if (rec) {
            uiState.setIndicatorState(LED_RECORDING);
        } else if (livePost) {
            uiState.setIndicatorState(LED_LIVE_POST);
        } else if (captureQueue != null && captureQueue.getInFlight() > 0) {
            uiState.setIndicatorState(LED_PROCESSING);
        } else {
            uiState.setIndicatorState(LED_IDLE);
        }
    }

    private void setLedState(int state) {
        runOnUiThread(() -> {
            uiHandler.removeCallbacks(resetLedRunnable);
            uiState.setIndicatorState(state);
        });
    }

    private void flashLedState(int state, long durationMs) {
        runOnUiThread(() -> {
            uiHandler.removeCallbacks(resetLedRunnable);
            uiState.setIndicatorState(state);
            uiHandler.postDelayed(resetLedRunnable, durationMs);
        });
    }

    private SharedPreferences prefs;

    // App & capture settings
    private float currentZoom = 1.0f;
    private int currentFrames = 0;
    private int frameOptionIdx = 0;
    private int hdrOptionIdx = 0;
    private float currentHdrHeadroom = HDR_STOPS_OPTIONS[0];
    private boolean fullAiAlpha = false;
    private boolean saveDng = false;
    private int wbMode = 0;
    private float wbStrength = OpenIspSettings.DEFAULT_WB_STRENGTH;
    private float vibrance = OpenIspSettings.DEFAULT_VIBRANCE;
    private int exposurePolicy = 0;
    private boolean mfsr15xEnabled = true;
    private int jpegQuality = 92;
    private boolean autoCapturePending = false;
    private boolean pendingSelfTest = false;
    private boolean returningFromSettings = false;

    // Runtime capabilities & live readout
    private String hwBadge = "Init";
    private String previewBadge = "...";
    private String activeCameraId = Camera2Controller.CAM_MAIN;
    private String lastRearCameraId = Camera2Controller.CAM_MAIN;
    private float minZoom = 1.0f;
    private float maxZoom = 8.0f;
    private int minIso = 100;
    private int[] isoStops = ExposureControlState.ISO_STOPS;
    private long[] shutterStops = ExposureControlState.SHUTTER_STOPS_NS;
    private int liveIso = 100;
    private long liveExpNs = 10_000_000L;
    private float liveFocusDist = 0f;
    private boolean liveIszActive = false;

    private final ExposureControlState exposureState = new ExposureControlState();
    private int activeDrawer = DRAWER_NONE;
    private Uri lastPhotoUri = null;
    private Bitmap lastThumbBmp = null;

    // Components
    private Camera2Controller camera;
    private VideoRecorderController videoController;
    private RawVideoRecorderController rawVideoController;
    private LivePhotoController livePhotoController;
    private CaptureQueue captureQueue;
    private int currentMode = 0; // 0=PHOTO, 1=FAST_VIDEO (ISP bypass), 2=VIDEO (RAW-to-GPU), 3=LIVE_PHOTO
    private String videoProfile = VideoRecorderController.PROFILE_BYPASS;
    private int videoFps = 60;
    private int rawVideoFps = 30;
    private boolean rawOpenGate = true;
    private boolean rawVideoHdrHlg = true;
    private int videoBitrateMbps = OpenIspSettings.DEFAULT_VIDEO_BITRATE;
    private boolean videoEis = OpenIspSettings.DEFAULT_VIDEO_EIS;
    private int pendingRecordSec = 0;
    private OrientationEventListener orientationListener;
    private int snappedDeviceOrientationDeg = 0;

    // Native viewfinder views hosted inside Compose AndroidView
    private SurfaceView surfaceView;
    private FocusReticleView focusReticle;
    private GestureDetector tapDetector;
    private ScaleGestureDetector scaleDetector;

    // Reactive Compose UI state
    private final CameraUiState uiState = new CameraUiState();

    private void loadSettingsFromPrefs() {
        jpegQuality = OpenIspSettings.getJpegQuality(this);
        saveDng = OpenIspSettings.getSaveDng(this);
        mfsr15xEnabled = OpenIspSettings.getMfsr15x(this);
        currentHdrHeadroom = OpenIspSettings.getHdrHeadroom(this);
        hdrOptionIdx = 0;
        for (int i = 0; i < HDR_STOPS_OPTIONS.length; i++) {
            if (Math.abs(HDR_STOPS_OPTIONS[i] - currentHdrHeadroom) < 0.05f) {
                hdrOptionIdx = i;
                break;
            }
        }
        wbMode = OpenIspSettings.getWbMode(this);
        wbStrength = OpenIspSettings.getWbStrength(this);
        vibrance = OpenIspSettings.getVibrance(this);
        exposurePolicy = OpenIspSettings.getExpPolicy(this);
        currentFrames = OpenIspSettings.getBurstFrames(this);
        frameOptionIdx = 0;
        for (int i = 0; i < FRAME_OPTIONS.length; i++) {
            if (FRAME_OPTIONS[i] == currentFrames) {
                frameOptionIdx = i;
                break;
            }
        }
        fullAiAlpha = OpenIspSettings.getFullAiAlpha(this);
        videoBitrateMbps = OpenIspSettings.getVideoBitrateMbps(this);
        videoEis = OpenIspSettings.getVideoEis(this);
        uiState.setVideoBitrateMbps(videoBitrateMbps);
        uiState.setShowEngHud(OpenIspSettings.getShowEngHud(this));
        uiState.setShowLevel(OpenIspSettings.getShowLevel(this));
        if (captureQueue != null) {
            captureQueue.setJpegQuality(jpegQuality);
        }
        if (videoController != null) {
            videoController.setBitrateMbps(videoBitrateMbps);
            videoController.setEisEnabled(videoEis);
        }
        if (camera != null) {
            camera.setWbSettings(wbMode, wbStrength);
            camera.setVibrance(vibrance);
        }
        if (rawVideoController != null) {
            rawVideoController.setBitrateMbps(videoBitrateMbps);
            rawVideoController.setWbSettings(wbMode, wbStrength);
            rawVideoController.setVibrance(vibrance);
        }
        if (livePhotoController != null) {
            livePhotoController.setWbSettings(wbMode, wbStrength);
            livePhotoController.setVibrance(vibrance);
            livePhotoController.setHdrHeadroom(currentHdrHeadroom);
            livePhotoController.setMfsr15x(mfsr15xEnabled);
            livePhotoController.setFullAiAlpha(fullAiAlpha);
            livePhotoController.setExposurePolicy(exposurePolicy);
        }
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        EdgeToEdge.enable(
                this,
                SystemBarStyle.dark(Color.TRANSPARENT),
                SystemBarStyle.dark(Color.TRANSPARENT)
        );
        super.onCreate(savedInstanceState);
        prefs = getSharedPreferences(PREFS_NAME, MODE_PRIVATE);
        loadSettingsFromPrefs();
        parseIntent(getIntent());
        applyWindowColorMode();
        setupGestures();
        buildUi();

        captureQueue = new CaptureQueue(this, queueListener);
        captureQueue.setJpegQuality(jpegQuality);
        uiState.setMaxInFlight(CaptureQueue.MAX_IN_FLIGHT);
        camera = new Camera2Controller(this, surfaceView, cameraListener);
        camera.switchCamera(activeCameraId, currentZoom);
        camera.setWbSettings(wbMode, wbStrength);
        camera.setVibrance(vibrance);
        camera.applyExposureState(exposureState);
        videoController = new VideoRecorderController(this, surfaceView, videoListener);
        videoController.setCameraId(activeCameraId);
        videoController.setIspProfile(videoProfile);
        videoController.setRequestedFps(videoFps);
        videoController.setBitrateMbps(videoBitrateMbps);
        videoController.setEisEnabled(videoEis);
        videoController.setZoom(currentZoom);
        videoController.applyExposureState(exposureState);

        rawVideoController = new RawVideoRecorderController(this, surfaceView, rawVideoListener);
        String initRawCam = Camera2Controller.CAM_UW.equals(activeCameraId)
                ? Camera2Controller.CAM_UW : Camera2Controller.CAM_MAIN;
        rawVideoController.setCameraId(initRawCam);
        rawVideoController.setRequestedFps(rawVideoFps);
        rawVideoController.setOpenGate(rawOpenGate);
        rawVideoController.setHdrHlg(rawVideoHdrHlg);
        rawVideoController.setBitrateMbps(videoBitrateMbps);
        rawVideoController.setWbSettings(wbMode, wbStrength);
        rawVideoController.setVibrance(vibrance);
        rawVideoController.applyExposureState(exposureState);

        livePhotoController = new LivePhotoController(this, surfaceView, livePhotoListener);
        livePhotoController.setWbSettings(wbMode, wbStrength);
        livePhotoController.setVibrance(vibrance);
        livePhotoController.setHdrHeadroom(currentHdrHeadroom);
        livePhotoController.setMfsr15x(mfsr15xEnabled);
        livePhotoController.setFullAiAlpha(fullAiAlpha);
        livePhotoController.setExposurePolicy(exposurePolicy);
        livePhotoController.applyExposureState(exposureState);

        uiState.setRawVideoFps(rawVideoFps);
        uiState.setRawOpenGate(rawOpenGate);
        uiState.setRawVideoHdrHlg(rawVideoHdrHlg);

        if (pendingRecordSec > 0) {
            if (currentMode == 2) {
                rawVideoController.setPendingAutoRecordSec(pendingRecordSec);
            } else {
                videoController.setPendingAutoRecordSec(pendingRecordSec);
            }
            pendingRecordSec = 0;
        }
        uiState.setCameraMode(currentMode);
        orientationListener = new OrientationEventListener(this, SensorManager.SENSOR_DELAY_NORMAL) {
            @Override
            public void onOrientationChanged(int orientation) {
                if (orientation == OrientationEventListener.ORIENTATION_UNKNOWN) return;
                int diff = Math.abs(orientation - snappedDeviceOrientationDeg);
                diff = Math.min(diff, 360 - diff);
                if (diff >= 55) {
                    int next = ((orientation + 45) / 90 * 90) % 360;
                    if (next != snappedDeviceOrientationDeg) {
                        snappedDeviceOrientationDeg = next;
                        if (camera != null) camera.setDeviceOrientationDeg(next);
                        if (videoController != null) videoController.setDeviceOrientationDeg(next);
                        if (rawVideoController != null) rawVideoController.setDeviceOrientationDeg(next);
                        if (livePhotoController != null) livePhotoController.setDeviceOrientationDeg(next);
                        Log.i(TAG, "OPENISP_ORIENTATION deviceDeg=" + next);
                    }
                }
            }
        };
        captureQueue.initAsync(pendingSelfTest);
        loadLatestThumbnailAsync();
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        int prevMode = currentMode;
        parseIntent(intent);
        applyWindowColorMode();
        uiState.setCameraMode(currentMode);
        refreshAllUi();
        if (currentMode == 3) {
            if (prevMode == 0 && camera != null) camera.stop();
            if (prevMode == 1 && videoController != null) videoController.stop();
            if (prevMode == 2 && rawVideoController != null) rawVideoController.stop();
            if (livePhotoController != null) {
                livePhotoController.stop();
                livePhotoController.setWbSettings(wbMode, wbStrength);
                livePhotoController.setHdrHeadroom(currentHdrHeadroom);
                livePhotoController.setMfsr15x(mfsr15xEnabled);
                livePhotoController.setFullAiAlpha(fullAiAlpha);
                livePhotoController.setExposurePolicy(exposurePolicy);
                livePhotoController.applyExposureState(exposureState);
                livePhotoController.start();
            }
            return;
        }
        if (currentMode == 2) {
            if (prevMode == 0 && camera != null) camera.stop();
            if (prevMode == 1 && videoController != null) videoController.stop();
            if (prevMode == 3 && livePhotoController != null) livePhotoController.stop();
            if (rawVideoController != null) {
                String rawCam = Camera2Controller.CAM_UW.equals(activeCameraId)
                        ? Camera2Controller.CAM_UW : Camera2Controller.CAM_MAIN;
                activeCameraId = rawCam;
                rawVideoController.stop();
                rawVideoController.setCameraId(rawCam);
                rawVideoController.setRequestedFps(rawVideoFps);
                rawVideoController.setOpenGate(rawOpenGate);
                rawVideoController.setHdrHlg(rawVideoHdrHlg);
                rawVideoController.setBitrateMbps(videoBitrateMbps);
                rawVideoController.setWbSettings(wbMode, wbStrength);
                rawVideoController.applyExposureState(exposureState);
                uiState.setRawVideoFps(rawVideoFps);
                uiState.setRawOpenGate(rawOpenGate);
                uiState.setRawVideoHdrHlg(rawVideoHdrHlg);
                if (pendingRecordSec > 0) {
                    rawVideoController.setPendingAutoRecordSec(pendingRecordSec);
                    pendingRecordSec = 0;
                }
                rawVideoController.start();
            }
            return;
        }
        if (currentMode == 1) {
            if (prevMode == 0 && camera != null) camera.stop();
            if (prevMode == 2 && rawVideoController != null) rawVideoController.stop();
            if (prevMode == 3 && livePhotoController != null) livePhotoController.stop();
            if (videoController != null) {
                videoController.stop();
                videoController.setCameraId(activeCameraId);
                videoController.setIspProfile(videoProfile);
                videoController.setRequestedFps(videoFps);
                videoController.setBitrateMbps(videoBitrateMbps);
                videoController.setEisEnabled(videoEis);
                videoController.setZoom(currentZoom);
                videoController.applyExposureState(exposureState);
                if (pendingRecordSec > 0) {
                    videoController.setPendingAutoRecordSec(pendingRecordSec);
                    pendingRecordSec = 0;
                }
                videoController.start();
            }
            return;
        }
        if (prevMode == 1 && videoController != null) {
            videoController.stop();
            if (camera != null) camera.start();
        } else if (prevMode == 2 && rawVideoController != null) {
            rawVideoController.stop();
            if (camera != null) camera.start();
        } else if (prevMode == 3 && livePhotoController != null) {
            livePhotoController.stop();
            if (camera != null) camera.start();
        }
        if (camera != null) {
            camera.switchCamera(activeCameraId, currentZoom);
            camera.applyExposureState(exposureState);
            if (autoCapturePending && captureQueue.isEngineReady()) {
                camera.setWantAutoCapture(true);
            }
        }
        if (captureQueue != null) {
            captureQueue.setJpegQuality(jpegQuality);
        }
        if (pendingSelfTest && captureQueue != null) {
            pendingSelfTest = false;
            captureQueue.initAsync(true);
        }
    }

    private void parseIntent(Intent intent) {
        if (intent == null) return;
        if (intent.getBooleanExtra("self_test", false)) pendingSelfTest = true;
        String camExtra = intent.getStringExtra("cam");
        if (Camera2Controller.CAM_UW.equals(camExtra)) {
            activeCameraId = Camera2Controller.CAM_UW;
            currentZoom = 1.0f;
        } else if (Camera2Controller.CAM_FRONT.equals(camExtra)) {
            activeCameraId = Camera2Controller.CAM_FRONT;
            currentZoom = 1.0f;
        } else if (Camera2Controller.CAM_MAIN.equals(camExtra)) {
            activeCameraId = Camera2Controller.CAM_MAIN;
        }
        if (intent.hasExtra("zoom")) {
            float z = intent.getFloatExtra("zoom", currentZoom);
            if (z < 0.95f && camExtra == null) {
                activeCameraId = Camera2Controller.CAM_UW;
                currentZoom = Math.max(1.0f, z / Camera2Controller.UW_BASE_ZOOM);
            } else {
                currentZoom = Math.max(1.0f, Math.min(maxZoom, z));
            }
        }
        if (intent.hasExtra("frames")) {
            currentFrames = Math.max(2, Math.min(12, intent.getIntExtra("frames", currentFrames)));
            for (int i = 0; i < FRAME_OPTIONS.length; i++) {
                if (FRAME_OPTIONS[i] == currentFrames) {
                    frameOptionIdx = i;
                    break;
                }
            }
        }
        if (intent.hasExtra("ev")) {
            float ev = Math.max(-2.0f, Math.min(2.0f, intent.getFloatExtra("ev", 0.0f)));
            if (Math.abs(ev) > 0.01f) {
                exposureState.evLocked = true;
                exposureState.manualEv = ev;
            } else {
                exposureState.evLocked = false;
                exposureState.manualEv = 0.0f;
            }
        }
        if (intent.hasExtra("hdr_headroom")) {
            currentHdrHeadroom = Math.max(0.0f, Math.min(3.0f, intent.getFloatExtra("hdr_headroom", currentHdrHeadroom)));
            for (int i = 0; i < HDR_STOPS_OPTIONS.length; i++) {
                if (Math.abs(HDR_STOPS_OPTIONS[i] - currentHdrHeadroom) < 0.05f) {
                    hdrOptionIdx = i;
                    break;
                }
            }
        }
        if (intent.hasExtra("save_dng")) {
            saveDng = intent.getBooleanExtra("save_dng", saveDng);
        }
        if (intent.hasExtra("wb_mode")) {
            String wbStr = intent.getStringExtra("wb_mode");
            if ("restore".equalsIgnoreCase(wbStr) || "awb".equalsIgnoreCase(wbStr)) {
                wbMode = 1;
            } else if ("daylight".equalsIgnoreCase(wbStr) || "5200k".equalsIgnoreCase(wbStr)) {
                wbMode = 2;
            } else if ("atmosphere".equalsIgnoreCase(wbStr)) {
                wbMode = 0;
            } else {
                wbMode = Math.max(0, Math.min(2, intent.getIntExtra("wb_mode", wbMode)));
            }
        }
        if (intent.hasExtra("wb_strength")) {
            wbStrength = Math.max(0.0f, Math.min(1.0f, intent.getFloatExtra("wb_strength", wbStrength)));
        }
        if (intent.hasExtra("exp_policy")) {
            exposurePolicy = Math.max(0, Math.min(2, intent.getIntExtra("exp_policy", exposurePolicy)));
        }
        if (intent.hasExtra("mfsr_1_5x")) {
            mfsr15xEnabled = intent.getBooleanExtra("mfsr_1_5x", mfsr15xEnabled);
        }
        if (intent.hasExtra("jpeg_quality")) {
            jpegQuality = Math.max(70, Math.min(100, intent.getIntExtra("jpeg_quality", jpegQuality)));
        }
        if (intent.hasExtra("full_ai")) fullAiAlpha = intent.getBooleanExtra("full_ai", fullAiAlpha);
        if (intent.getBooleanExtra("auto_capture", false)) autoCapturePending = true;
        String modeStr = intent.getStringExtra("mode");
        if ("live".equalsIgnoreCase(modeStr) || "live_photo".equalsIgnoreCase(modeStr)) {
            currentMode = 3;
        } else if ("raw_video".equalsIgnoreCase(modeStr) || "raw".equalsIgnoreCase(modeStr)
                || "video".equalsIgnoreCase(modeStr)) {
            currentMode = 2;
        } else if ("fast_video".equalsIgnoreCase(modeStr) || "fast".equalsIgnoreCase(modeStr)) {
            currentMode = 1;
        } else if ("photo".equalsIgnoreCase(modeStr)) {
            currentMode = 0;
        }
        if (intent.hasExtra("raw_fps")) {
            rawVideoFps = intent.getIntExtra("raw_fps", 30) <= 24 ? 24 : 30;
            uiState.setRawVideoFps(rawVideoFps);
        }
        if (intent.hasExtra("open_gate")) {
            rawOpenGate = intent.getBooleanExtra("open_gate", rawOpenGate);
            uiState.setRawOpenGate(rawOpenGate);
        }
        if (intent.hasExtra("hdr_hlg")) {
            rawVideoHdrHlg = intent.getBooleanExtra("hdr_hlg", rawVideoHdrHlg);
            uiState.setRawVideoHdrHlg(rawVideoHdrHlg);
            if (rawVideoController != null) rawVideoController.setHdrHlg(rawVideoHdrHlg);
        }
        if (intent.hasExtra("video_profile")) {
            String vp = intent.getStringExtra("video_profile");
            if (vp != null && !vp.isEmpty()) videoProfile = vp;
        }
        if (intent.hasExtra("video_fps")) {
            videoFps = intent.getIntExtra("video_fps", 60);
        }
        if (intent.hasExtra("video_bitrate")) {
            videoBitrateMbps = Math.max(20, Math.min(240, intent.getIntExtra("video_bitrate", videoBitrateMbps)));
            uiState.setVideoBitrateMbps(videoBitrateMbps);
        }
        if (intent.hasExtra("record_sec")) {
            pendingRecordSec = intent.getIntExtra("record_sec", 0);
        }
    }

    private void applyWindowColorMode() {
        try {
            getWindow().setColorMode(ActivityInfo.COLOR_MODE_WIDE_COLOR_GAMUT);
            if (Build.VERSION.SDK_INT >= 34) {
                getWindow().setDesiredHdrHeadroom(1.0f);
            }
        } catch (Throwable t) {
            Log.w(TAG, "applyWindowColorMode failed: " + t.getMessage());
        }
    }

    private void buildUi() {
        FrameLayout vfWrap = new FrameLayout(this);
        vfWrap.setBackgroundColor(Color.BLACK);
        surfaceView = new SurfaceView(this);
        vfWrap.addView(surfaceView, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT, Gravity.CENTER));
        focusReticle = new FocusReticleView(this);
        vfWrap.addView(focusReticle, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        vfWrap.setOnTouchListener((v, e) -> {
            scaleDetector.onTouchEvent(e);
            if (!scaleDetector.isInProgress()) {
                tapDetector.onTouchEvent(e);
            }
            return true;
        });

        CameraScreenHost.attach(this, vfWrap, uiState, uiCallbacks);
        refreshAllUi();
    }

    private final CameraUiCallbacks uiCallbacks = new CameraUiCallbacks() {
        @Override
        public void onToggleRaw() {
            saveDng = !saveDng;
            OpenIspSettings.setSaveDng(MainActivity.this, saveDng);
            refreshAllUi();
        }

        @Override
        public void onCycleWb() {
            wbMode = (wbMode == 0) ? 1 : 0;
            OpenIspSettings.setWbMode(MainActivity.this, wbMode);
            if (camera != null) {
                camera.setWbSettings(wbMode, wbStrength);
            }
            if (rawVideoController != null) {
                rawVideoController.setWbSettings(wbMode, wbStrength);
            }
            if (livePhotoController != null) {
                livePhotoController.setWbSettings(wbMode, wbStrength);
            }
            refreshAllUi();
        }

        @Override
        public void onToggleMfsr() {
            mfsr15xEnabled = !mfsr15xEnabled;
            OpenIspSettings.setMfsr15x(MainActivity.this, mfsr15xEnabled);
            if (livePhotoController != null) {
                livePhotoController.setMfsr15x(mfsr15xEnabled);
            }
            refreshAllUi();
        }

        @Override
        public void onCycleHdr() {
            hdrOptionIdx = (hdrOptionIdx + 1) % HDR_STOPS_OPTIONS.length;
            currentHdrHeadroom = HDR_STOPS_OPTIONS[hdrOptionIdx];
            OpenIspSettings.setHdrHeadroom(MainActivity.this, currentHdrHeadroom);
            if (livePhotoController != null) {
                livePhotoController.setHdrHeadroom(currentHdrHeadroom);
            }
            refreshAllUi();
        }

        @Override
        public void onToggleRawVideoFps() {
            // Meizu 21 CamX RAW10 native rate is locked to 30fps
            Toast.makeText(MainActivity.this, "魅族 21 HP3 RAW10 原生锁定 4K30", Toast.LENGTH_SHORT).show();
        }

        @Override
        public void onToggleRawOpenGate() {
            if (rawVideoController != null && rawVideoController.isRecording()) return;
            rawOpenGate = !rawOpenGate;
            uiState.setRawOpenGate(rawOpenGate);
            if (rawVideoController != null) {
                rawVideoController.setOpenGate(rawOpenGate);
            }
        }

        @Override
        public void onToggleRawVideoHdr() {
            if (rawVideoController != null && rawVideoController.isRecording()) return;
            rawVideoHdrHlg = !rawVideoHdrHlg;
            uiState.setRawVideoHdrHlg(rawVideoHdrHlg);
            if (rawVideoController != null) {
                rawVideoController.setHdrHlg(rawVideoHdrHlg);
            }
        }

        @Override
        public void onOpenSettings() {
            returningFromSettings = true;
            startActivity(new Intent(MainActivity.this, SettingsActivity.class));
        }

        @Override
        public void onSelectRearPreset(int index) {
            if (index == 0) {
                selectLensFromUi(Camera2Controller.CAM_UW, 1.0f);
            } else {
                float targetZoom = (index == 1) ? 1.0f : (index == 2 ? 2.0f : 5.0f);
                if (!Camera2Controller.CAM_MAIN.equals(activeCameraId)) {
                    selectLensFromUi(Camera2Controller.CAM_MAIN, targetZoom);
                } else {
                    setZoomFromUi(targetZoom);
                }
            }
        }

        @Override
        public void onSelectFrontPreset(int index) {
            float targetZoom = (index == 0) ? 1.0f : (index == 1 ? 1.5f : 2.0f);
            setZoomFromUi(targetZoom);
        }

        @Override
        public void onZoomNormalizedChanged(float t) {
            double ratio = Math.max(1.01, maxZoom / Math.max(0.1, minZoom));
            float z = (float) (minZoom * Math.pow(ratio, Math.max(0.0, Math.min(1.0, t))));
            setZoomFromUi(z);
        }

        @Override
        public void onFlipCamera() {
            if (Camera2Controller.CAM_FRONT.equals(activeCameraId)) {
                selectLensFromUi(lastRearCameraId, 1.0f);
            } else {
                lastRearCameraId = activeCameraId;
                selectLensFromUi(Camera2Controller.CAM_FRONT, 1.0f);
            }
        }

        @Override
        public void onToggleDrawer(int drawer) {
            activeDrawer = (activeDrawer == drawer) ? DRAWER_NONE : drawer;
            refreshProUi();
        }

        @Override
        public void onUnlockParam(int drawer) {
            if (drawer == DRAWER_ISO) {
                exposureState.isoLocked = false;
            } else if (drawer == DRAWER_SHUTTER) {
                exposureState.shutterLocked = false;
            } else if (drawer == DRAWER_EV) {
                exposureState.evLocked = false;
                exposureState.manualEv = 0.0f;
            }
            if (camera != null) camera.applyExposureState(exposureState);
            if (videoController != null) videoController.applyExposureState(exposureState);
            if (rawVideoController != null) rawVideoController.applyExposureState(exposureState);
            if (livePhotoController != null) livePhotoController.applyExposureState(exposureState);
            refreshProUi();
        }

        @Override
        public void onResetAllExposure() {
            exposureState.resetAll();
            activeDrawer = DRAWER_NONE;
            if (camera != null) camera.applyExposureState(exposureState);
            if (videoController != null) videoController.applyExposureState(exposureState);
            if (rawVideoController != null) rawVideoController.applyExposureState(exposureState);
            if (livePhotoController != null) livePhotoController.applyExposureState(exposureState);
            refreshProUi();
        }

        @Override
        public void onProStopIndexChanged(int drawer, int stopIndex) {
            if (drawer == DRAWER_ISO) {
                int idx = Math.max(0, Math.min(isoStops.length - 1, stopIndex));
                exposureState.isoLocked = true;
                exposureState.manualIso = isoStops[idx];
            } else if (drawer == DRAWER_SHUTTER) {
                int idx = Math.max(0, Math.min(shutterStops.length - 1, stopIndex));
                exposureState.shutterLocked = true;
                exposureState.manualExpNs = shutterStops[idx];
            } else if (drawer == DRAWER_EV) {
                int idx = Math.max(0, Math.min(ExposureControlState.EV_STOPS.length - 1, stopIndex));
                exposureState.evLocked = true;
                exposureState.manualEv = ExposureControlState.EV_STOPS[idx];
            }
            if (camera != null) camera.applyExposureState(exposureState);
            if (videoController != null) videoController.applyExposureState(exposureState);
            if (rawVideoController != null) rawVideoController.applyExposureState(exposureState);
            if (livePhotoController != null) livePhotoController.applyExposureState(exposureState);
            refreshProUi();
        }

        @Override
        public void onShutterClick() {
            if (currentMode == 3) {
                if (livePhotoController != null && captureQueue != null) {
                    livePhotoController.triggerLiveShot(captureQueue);
                }
            } else if (currentMode == 2) {
                if (rawVideoController != null) rawVideoController.toggleRecording();
            } else if (currentMode == 1) {
                if (videoController != null) videoController.toggleRecording();
            } else {
                triggerShot();
            }
        }

        @Override
        public void onThumbClick() {
            openLastPhotoInGallery();
        }

        @Override
        public void onSelectMode(int mode) {
            if (mode == currentMode) return;
            if (currentMode == 0 && camera != null && camera.isCapturingBurst()) return;
            if (currentMode == 1 && videoController != null && videoController.isRecording()) {
                videoController.stopRecording();
            }
            if (currentMode == 2 && rawVideoController != null && rawVideoController.isRecording()) {
                rawVideoController.stopRecording();
            }

            final int prevMode = currentMode;
            final int gen = modeSwitchGen.incrementAndGet();
            currentMode = mode;
            uiState.setCameraMode(mode);
            uiState.setVideoRecording(false);
            uiState.setVideoRecElapsedMs(0L);

            if (mode == 3) {
                activeCameraId = Camera2Controller.CAM_MAIN;
                currentZoom = 1.0f;
                refreshZoomUi();
            } else if (mode == 2) {
                if (Camera2Controller.CAM_FRONT.equals(activeCameraId)) {
                    activeCameraId = Camera2Controller.CAM_MAIN;
                }
                if (Camera2Controller.CAM_UW.equals(activeCameraId)) {
                    currentZoom = 1.0f;
                    liveIszActive = false;
                }
                refreshZoomUi();
            }
            if (mode == 3 || mode == 2 || mode == 1) {
                if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
                    requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, REQ_CAMERA + 1);
                }
            }
            updateShutterState();

            final String snapCamId = activeCameraId;
            final float snapZoom = currentZoom;
            final int snapWbMode = wbMode;
            final float snapWbStr = wbStrength;
            final float snapHdr = currentHdrHeadroom;
            final boolean snapMfsr = mfsr15xEnabled;
            final boolean snapFullAi = fullAiAlpha;
            final int snapExpPol = exposurePolicy;
            final ExposureControlState snapExp = exposureState.copy();
            final int snapRawFps = rawVideoFps;
            final boolean snapOpenGate = rawOpenGate;
            final boolean snapHdrHlg = rawVideoHdrHlg;
            final int snapBitrate = videoBitrateMbps;
            final String snapVideoProf = videoProfile;
            final int snapVideoFps = videoFps;
            final boolean snapVideoEis = videoEis;

            // Offload heavy CameraDevice/EGL/MediaCodec teardown+startup off UI thread
            modeSwitchExecutor.execute(() -> {
                if (prevMode == 0 && camera != null) camera.stop();
                if (prevMode == 1 && videoController != null) videoController.stop();
                if (prevMode == 2 && rawVideoController != null) rawVideoController.stop();
                if (prevMode == 3 && livePhotoController != null) livePhotoController.stop();

                if (modeSwitchGen.get() != gen) return;

                if (mode == 3) {
                    if (livePhotoController != null) {
                        livePhotoController.setWbSettings(snapWbMode, snapWbStr);
                        livePhotoController.setHdrHeadroom(snapHdr);
                        livePhotoController.setMfsr15x(snapMfsr);
                        livePhotoController.setFullAiAlpha(snapFullAi);
                        livePhotoController.setExposurePolicy(snapExpPol);
                        livePhotoController.setZoom(snapZoom >= 1.5f ? 2.0f : 1.0f);
                        livePhotoController.applyExposureState(snapExp);
                        livePhotoController.start();
                    }
                } else if (mode == 2) {
                    if (rawVideoController != null) {
                        rawVideoController.setCameraId(snapCamId);
                        rawVideoController.setRequestedFps(snapRawFps);
                        rawVideoController.setOpenGate(snapOpenGate);
                        rawVideoController.setHdrHlg(snapHdrHlg);
                        rawVideoController.setBitrateMbps(snapBitrate);
                        rawVideoController.setWbSettings(snapWbMode, snapWbStr);
                        rawVideoController.setZoom(Camera2Controller.CAM_UW.equals(snapCamId) ? 1.0f : (snapZoom >= 1.5f ? 2.0f : 1.0f));
                        rawVideoController.applyExposureState(snapExp);
                        rawVideoController.start();
                    }
                } else if (mode == 1) {
                    if (videoController != null) {
                        videoController.setCameraId(snapCamId);
                        videoController.setIspProfile(snapVideoProf);
                        videoController.setRequestedFps(snapVideoFps);
                        videoController.setBitrateMbps(snapBitrate);
                        videoController.setEisEnabled(snapVideoEis);
                        videoController.setZoom(snapZoom);
                        videoController.applyExposureState(snapExp);
                        videoController.start();
                    }
                } else {
                    if (camera != null) {
                        camera.switchCamera(snapCamId, snapZoom);
                        camera.start();
                    }
                }
                runOnUiThread(MainActivity.this::updateShutterState);
            });
        }
    };

    private void setupGestures() {
        tapDetector = new GestureDetector(this, new GestureDetector.SimpleOnGestureListener() {
            @Override
            public boolean onSingleTapUp(MotionEvent e) {
                if (surfaceView != null) {
                    int svL = surfaceView.getLeft();
                    int svT = surfaceView.getTop();
                    int svW = surfaceView.getWidth();
                    int svH = surfaceView.getHeight();
                    if (svW > 0 && svH > 0) {
                        float rx = Math.max(svL, Math.min(svL + svW, e.getX()));
                        float ry = Math.max(svT, Math.min(svT + svH, e.getY()));
                        focusReticle.showAt(rx, ry);
                        if (currentMode == 3) {
                            if (livePhotoController != null) {
                                livePhotoController.triggerTapToFocus(rx - svL, ry - svT, svW, svH);
                            }
                        } else if (currentMode == 2) {
                            if (rawVideoController != null) {
                                rawVideoController.triggerTapToFocus(rx - svL, ry - svT, svW, svH);
                            }
                        } else if (currentMode == 1) {
                            if (videoController != null) {
                                videoController.triggerTapToFocus(rx - svL, ry - svT, svW, svH);
                            }
                        } else if (camera != null) {
                            camera.triggerTapToFocus(rx - svL, ry - svT, svW, svH);
                        }
                    }
                }
                return true;
            }
        });
        scaleDetector = new ScaleGestureDetector(this, new ScaleGestureDetector.SimpleOnScaleGestureListener() {
            @Override
            public boolean onScale(ScaleGestureDetector d) {
                float next = currentZoom * d.getScaleFactor();
                setZoomFromUi(next);
                return true;
            }
        });
    }

    private void selectLensFromUi(String targetCameraId, float initialZoom) {
        if (currentMode == 3) {
            // Live Photo locked to Cam 0 (HP3 main): support 1.0x and 2.0x ISZ toggle
            if (!Camera2Controller.CAM_MAIN.equals(targetCameraId)) return;
            setZoomFromUi(initialZoom >= 1.5f ? 2.0f : 1.0f);
            return;
        }
        if (currentMode == 2) {
            // RAW video supports 0.7x UW (Cam 3) and Main (Cam 0 1.0x / 2.0x ISZ); no front RAW video
            if (rawVideoController != null && rawVideoController.isRecording()) return;
            if (Camera2Controller.CAM_FRONT.equals(targetCameraId)) return;
            if (targetCameraId.equals(activeCameraId)) {
                setZoomFromUi(initialZoom);
                return;
            }
            activeCameraId = targetCameraId;
            lastRearCameraId = targetCameraId;
            currentZoom = Camera2Controller.CAM_UW.equals(targetCameraId) ? 1.0f : (initialZoom >= 1.5f ? 2.0f : 1.0f);
            liveIszActive = (!Camera2Controller.CAM_UW.equals(targetCameraId) && currentZoom >= 1.99f);
            if (rawVideoController != null) {
                rawVideoController.switchCamera(targetCameraId, currentZoom);
            }
            refreshZoomUi();
            updateHudLine();
            return;
        }
        if (currentMode == 1 && videoController != null && videoController.isRecording()) return;
        if (camera != null && camera.isCapturingBurst()) return;
        if (targetCameraId.equals(activeCameraId)) {
            setZoomFromUi(initialZoom);
            return;
        }
        activeCameraId = targetCameraId;
        if (!Camera2Controller.CAM_FRONT.equals(targetCameraId)) {
            lastRearCameraId = targetCameraId;
        }
        currentZoom = Math.max(1.0f, initialZoom);
        liveIszActive = false;
        if (currentMode == 1) {
            if (videoController != null) videoController.switchCamera(targetCameraId, currentZoom);
        } else {
            if (camera != null) camera.switchCamera(targetCameraId, currentZoom);
        }
        refreshZoomUi();
        updateShutterState();
        updateHudLine();
    }

    private void setZoomFromUi(float z) {
        if (currentMode == 2 || currentMode == 3) {
            if (currentMode == 2 && Camera2Controller.CAM_UW.equals(activeCameraId)) {
                currentZoom = 1.0f;
                liveIszActive = false;
                refreshZoomUi();
                updateHudLine();
                return;
            }
            float snapped = (z >= 1.5f) ? 2.0f : 1.0f;
            currentZoom = snapped;
            liveIszActive = (snapped >= 1.99f);
            if (currentMode == 2 && rawVideoController != null) {
                rawVideoController.setZoom(snapped);
            } else if (currentMode == 3 && livePhotoController != null) {
                livePhotoController.setZoom(snapped);
            }
            refreshZoomUi();
            updateHudLine();
            return;
        }
        currentZoom = Math.max(minZoom, Math.min(maxZoom, z));
        if (currentMode == 1) {
            if (videoController != null) videoController.setZoom(currentZoom);
        } else {
            if (camera != null) camera.setZoom(currentZoom);
        }
        refreshZoomUi();
        updateHudLine();
    }

    private boolean isMfsr15xEffective() {
        return mfsr15xEnabled
                && Camera2Controller.CAM_MAIN.equals(activeCameraId)
                && currentZoom < 1.99f;
    }

    private void refreshAllUi() {
        uiState.setSaveDng(saveDng);
        uiState.setWbMode(wbMode == 1 ? 1 : 0);
        uiState.setMfsrEnabled(mfsr15xEnabled);
        uiState.setHdrHeadroom(currentHdrHeadroom);
        uiState.setJpegQuality(jpegQuality);
        uiState.setShowEngHud(OpenIspSettings.getShowEngHud(this));
        uiState.setShowLevel(OpenIspSettings.getShowLevel(this));
        refreshZoomUi();
        refreshProUi();
        updateShutterState();
        updateHudLine();
    }

    private void refreshZoomUi() {
        uiState.setActiveCameraId(activeCameraId);
        uiState.setCurrentZoom(currentZoom);
        uiState.setMinZoom(minZoom);
        uiState.setMaxZoom(maxZoom);
        uiState.setLiveIszActive(liveIszActive);
        uiState.setMfsrEffective(isMfsr15xEffective());
    }

    private void refreshProUi() {
        uiState.setIsoLocked(exposureState.isoLocked);
        uiState.setManualIso(exposureState.manualIso);
        uiState.setIsoStops(isoStops);
        uiState.setShutterLocked(exposureState.shutterLocked);
        uiState.setManualExpNs(exposureState.manualExpNs);
        uiState.setShutterStops(shutterStops);
        uiState.setEvLocked(exposureState.evLocked);
        uiState.setManualEv(exposureState.manualEv);
        uiState.setLiveIso(liveIso);
        uiState.setLiveExpNs(liveExpNs);
        uiState.setLiveFocusDist(liveFocusDist);
        uiState.setActiveDrawer(activeDrawer);
    }

    private void updateHudLine() {
        int q = captureQueue != null ? captureQueue.getInFlight() : 0;
        uiState.setInFlight(q);
        String lensTag = Camera2Controller.CAM_UW.equals(activeCameraId) ? "UW "
                : (Camera2Controller.CAM_FRONT.equals(activeCameraId) ? "FRONT "
                : (liveIszActive ? "ISZ " : ""));
        String line = String.format(Locale.US,
                "[%s] | %s%.1fx | ISO %d | %s | EV %s | %.2fD | Q:%d/%d",
                previewBadge,
                lensTag, currentZoom,
                liveIso,
                ExposureControlState.formatShutter(liveExpNs),
                ExposureControlState.formatEv(exposureState.evLocked ? exposureState.manualEv : 0.0f),
                liveFocusDist,
                q, CaptureQueue.MAX_IN_FLIGHT);
        uiState.setEngHudLine(line);
    }

    private void updateShutterState() {
        if (currentMode == 3) {
            uiState.setShutterReady(livePhotoController != null && captureQueue != null && captureQueue.canAccept());
            return;
        }
        if (currentMode == 2) {
            uiState.setShutterReady(rawVideoController != null);
            return;
        }
        if (currentMode == 1) {
            uiState.setShutterReady(videoController != null);
            return;
        }
        boolean ready = captureQueue != null && captureQueue.canAccept()
                && camera != null && !camera.isCapturingBurst() && !camera.isSwitchingCamera();
        uiState.setShutterReady(ready);
    }

    private int resolveBurstFrames() {
        if (currentFrames > 0) return currentFrames;
        int iso = exposureState.isoLocked ? exposureState.manualIso : liveIso;
        if (Camera2Controller.CAM_UW.equals(activeCameraId)) {
            if (iso >= 1200) return 12;
            if (iso >= 800) return 10;
            if (iso <= 250) return 4;
            return 6;
        }
        if (iso <= 250) return 4;
        if (iso <= 800) return 6;
        return 8;
    }

    private void triggerShot() {
        if (captureQueue == null || !captureQueue.canAccept()) {
            setStatus("Busy (Q:" + (captureQueue != null ? captureQueue.getInFlight() : 0)
                    + "/" + CaptureQueue.MAX_IN_FLIGHT + ")");
            return;
        }
        float aSh = fullAiAlpha ? 1.0f : 0.85f;
        float aHi = fullAiAlpha ? 1.0f : 0.15f;
        int framesToShoot = resolveBurstFrames();
        if (camera.triggerBurstCapture(framesToShoot, aSh, aHi, currentHdrHeadroom, saveDng,
                isMfsr15xEffective(), wbMode, wbStrength, exposurePolicy)) {
            setLedState(LED_CAPTURING);
            updateShutterState();
        }
    }

    private void openLastPhotoInGallery() {
        if (lastPhotoUri == null) {
            Toast.makeText(this, "暂无成片", Toast.LENGTH_SHORT).show();
            return;
        }
        String mime = getContentResolver().getType(lastPhotoUri);
        if (mime == null || mime.isEmpty()) {
            mime = lastPhotoUri.toString().contains("/video/") ? "video/mp4" : "image/jpeg";
        }
        int galleryPref = OpenIspSettings.getGalleryApp(this);
        String preferredPkg = (galleryPref == OpenIspSettings.GALLERY_SYSTEM)
                ? "com.coloros.gallery3d"
                : "com.google.android.apps.photos";
        try {
            Intent view = new Intent(Intent.ACTION_VIEW);
            view.setDataAndType(lastPhotoUri, mime);
            view.setPackage(preferredPkg);
            view.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            startActivity(view);
        } catch (Exception primaryErr) {
            try {
                Intent fallback = new Intent(Intent.ACTION_VIEW);
                fallback.setDataAndType(lastPhotoUri, mime);
                fallback.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
                startActivity(fallback);
            } catch (Exception e) {
                Log.w(TAG, "Open gallery failed: " + e.getMessage());
                Toast.makeText(this, "无法打开相册", Toast.LENGTH_SHORT).show();
            }
        }
    }

    private void loadLatestThumbnailAsync() {
        new Thread(() -> {
            try {
                ContentResolver cr = getContentResolver();
                String[] proj = {MediaStore.Images.Media._ID, MediaStore.Images.Media.DATE_ADDED};
                String sel = MediaStore.Images.Media.RELATIVE_PATH + " LIKE ? AND "
                        + MediaStore.Images.Media.MIME_TYPE + " = ?";
                String[] args = {"DCIM/SM8650OpenISP%", "image/jpeg"};
                Uri foundUri = null;
                try (Cursor c = cr.query(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, proj, sel, args,
                        MediaStore.Images.Media.DATE_ADDED + " DESC")) {
                    if (c != null && c.moveToFirst()) {
                        long id = c.getLong(0);
                        foundUri = ContentUris.withAppendedId(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, id);
                    }
                }
                if (foundUri != null) {
                    Bitmap thumb = null;
                    try (InputStream is = cr.openInputStream(foundUri)) {
                        if (is != null) {
                            BitmapFactory.Options opts = new BitmapFactory.Options();
                            opts.inSampleSize = 16;
                            Bitmap small = BitmapFactory.decodeStream(is, null, opts);
                            if (small != null) {
                                int side = Math.min(small.getWidth(), small.getHeight());
                                Bitmap sq = Bitmap.createBitmap(small, (small.getWidth() - side) / 2,
                                        (small.getHeight() - side) / 2, side, side);
                                thumb = Bitmap.createScaledBitmap(sq, 192, 192, true);
                                if (thumb != sq) sq.recycle();
                                if (sq != small) small.recycle();
                            }
                        }
                    }
                    final Uri u = foundUri;
                    final Bitmap t = thumb;
                    runOnUiThread(() -> {
                        if (lastPhotoUri == null) {
                            lastPhotoUri = u;
                            if (t != null) setThumbnailBitmap(t);
                        } else if (t != null) {
                            t.recycle();
                        }
                    });
                }
            } catch (Throwable t) {
                Log.w(TAG, "loadLatestThumbnailAsync skipped: " + t.getMessage());
            }
        }, "OpenISP-ThumbLoad").start();
    }

    private void setThumbnailBitmap(Bitmap bmp) {
        if (bmp == null) return;
        lastThumbBmp = bmp;
        uiState.setThumbBitmap(bmp);
    }

    private final CaptureQueue.Listener queueListener = new CaptureQueue.Listener() {
        @Override
        public void onEngineReady(String selfTestReport) {
            hwBadge = selfTestReport.contains("SELF_TEST=PASS") ? "Adreno750+HTP75" : "Engine WARN";
            runOnUiThread(() -> {
                setStatus(hwBadge + " Ready");
                updateShutterState();
                if (autoCapturePending && camera != null) {
                    camera.setWantAutoCapture(true);
                }
            });
        }

        @Override
        public void onEngineError(String message) {
            hwBadge = "Engine FAIL";
            runOnUiThread(() -> {
                setStatus("Engine failed: " + message);
                updateShutterState();
            });
        }

        @Override
        public void onQueueChanged(int inFlight) {
            runOnUiThread(() -> {
                updateShutterState();
                updateHudLine();
            });
        }

        @Override
        public void onShotCompleted(String summary, Uri photoUri, Bitmap thumbnail) {
            runOnUiThread(() -> {
                if (photoUri != null) lastPhotoUri = photoUri;
                if (thumbnail != null) setThumbnailBitmap(thumbnail);
                setStatus(summary);
                flashLedState(LED_SAVED, 1800L);
            });
        }

        @Override
        public void onShotFailed(String error) {
            runOnUiThread(() -> {
                setStatus("Shot failed: " + error);
                flashLedState(LED_ERROR, 2000L);
            });
        }
    };

    private final Camera2Controller.Listener cameraListener = new Camera2Controller.Listener() {
        @Override
        public void onStatus(String status) {
            setStatus(status);
        }

        @Override
        public void onPreviewModeChanged(String modeBadge) {
            previewBadge = modeBadge;
            runOnUiThread(() -> {
                updateShutterState();
                updateHudLine();
            });
        }

        @Override
        public void onCameraCapabilities(String camId, int minIso, int maxIso, long minExpNs, long maxExpNs,
                                         float minZoom, float maxZoom,
                                         int minAeComp, int maxAeComp, float aeStepEv) {
            runOnUiThread(() -> {
                MainActivity.this.activeCameraId = camId;
                MainActivity.this.minIso = Math.max(50, minIso);
                MainActivity.this.minZoom = Math.max(1.0f, minZoom);
                MainActivity.this.maxZoom = Math.max(2.0f, maxZoom);
                MainActivity.this.currentZoom = Math.max(MainActivity.this.minZoom,
                        Math.min(MainActivity.this.maxZoom, MainActivity.this.currentZoom));
                MainActivity.this.isoStops = ExposureControlState.filterIsoStops(minIso, maxIso);
                MainActivity.this.shutterStops = ExposureControlState.filterShutterStops(minExpNs, maxExpNs);
                if (exposureState.isoLocked) {
                    exposureState.manualIso = Math.max(minIso, Math.min(maxIso, exposureState.manualIso));
                }
                if (exposureState.shutterLocked) {
                    exposureState.manualExpNs = Math.max(minExpNs, Math.min(maxExpNs, exposureState.manualExpNs));
                }
                refreshZoomUi();
                refreshProUi();
                updateShutterState();
                updateHudLine();
            });
        }

        @Override
        public void onLiveMetrics(float zoom, boolean iszActive, int iso, long expNs,
                                  float ev, float focusDist, int afState) {
            runOnUiThread(() -> {
                liveIszActive = iszActive;
                liveIso = iso;
                liveExpNs = expNs;
                liveFocusDist = focusDist;
                updateHudLine();
                refreshZoomUi();
                if (!exposureState.isoLocked || !exposureState.shutterLocked) {
                    refreshProUi();
                }
            });
        }

        @Override
        public void onFocusLockResult(boolean success) {
            runOnUiThread(() -> {
                if (focusReticle != null) focusReticle.onFocusLocked(success);
            });
        }

        @Override
        public void onAeConvergedForAutoCapture(TotalCaptureResult res) {
            if (!autoCapturePending) return;
            autoCapturePending = false;
            runOnUiThread(() -> {
                Log.i(TAG, "AUTO_CAPTURE triggering shot");
                triggerShot();
            });
        }

        @Override
        public void onBurstReady(BurstJob job) {
            captureQueue.enqueue(job);
            setLedState(LED_PROCESSING);
            runOnUiThread(() -> {
                setStatus("Processing " + job.frameBuffers.length + "f in background...");
                updateShutterState();
            });
        }

        @Override
        public void onBurstCaptureFailed(String reason) {
            flashLedState(LED_ERROR, 2000L);
            runOnUiThread(() -> {
                setStatus(reason);
                updateShutterState();
            });
        }
    };

    private final VideoRecorderController.Listener videoListener = new VideoRecorderController.Listener() {
        @Override
        public void onVideoStatus(String status) {
            setStatus(status);
        }

        @Override
        public void onVideoStateChanged(boolean recording, String badge) {
            previewBadge = badge;
            if (recording) {
                setLedState(LED_RECORDING);
            } else if (uiState.getIndicatorState() == LED_RECORDING) {
                setLedState(LED_IDLE);
            }
            runOnUiThread(() -> {
                uiState.setVideoRecording(recording);
                if (!recording) uiState.setVideoRecElapsedMs(0L);
                updateShutterState();
                updateHudLine();
            });
        }

        @Override
        public void onVideoCapabilities(String camId, int minIsoVal, int maxIsoVal, long minExpVal, long maxExpVal,
                                        float minZoomVal, float maxZoomVal,
                                        int minAeComp, int maxAeComp, float aeStepEv) {
            runOnUiThread(() -> {
                MainActivity.this.activeCameraId = camId;
                MainActivity.this.minIso = Math.max(50, minIsoVal);
                MainActivity.this.minZoom = Math.max(1.0f, minZoomVal);
                MainActivity.this.maxZoom = Math.max(2.0f, maxZoomVal);
                MainActivity.this.currentZoom = Math.max(MainActivity.this.minZoom,
                        Math.min(MainActivity.this.maxZoom, MainActivity.this.currentZoom));
                MainActivity.this.isoStops = ExposureControlState.filterIsoStops(minIsoVal, maxIsoVal);
                MainActivity.this.shutterStops = ExposureControlState.filterShutterStops(minExpVal, maxExpVal);
                refreshZoomUi();
                refreshProUi();
                updateHudLine();
            });
        }

        @Override
        public void onVideoMetrics(int iso, long expNs, float focusDist, double measuredFps, long elapsedMs, boolean recording) {
            runOnUiThread(() -> {
                liveIso = iso;
                liveExpNs = expNs;
                liveFocusDist = focusDist;
                if (recording) {
                    uiState.setVideoRecElapsedMs(elapsedMs);
                    String secStr = String.format(Locale.US, "%.1fs | %.1ffps | ISO %d | %s",
                            elapsedMs / 1000.0, measuredFps, iso, ExposureControlState.formatShutter(expNs));
                    uiState.setStatusText("REC " + secStr);
                }
                updateHudLine();
                if (!exposureState.isoLocked || !exposureState.shutterLocked) {
                    refreshProUi();
                }
            });
        }

        @Override
        public void onVideoFocusLocked(boolean success) {
            runOnUiThread(() -> {
                if (focusReticle != null) focusReticle.onFocusLocked(success);
            });
        }

        @Override
        public void onVideoSaved(String summary, Uri uri, String displayName) {
            if (uri != null) {
                lastPhotoUri = uri;
                new Thread(() -> {
                    try {
                        if (Build.VERSION.SDK_INT >= 29) {
                            Bitmap thumb = getContentResolver().loadThumbnail(uri, new android.util.Size(256, 256), null);
                            if (thumb != null) {
                                runOnUiThread(() -> setThumbnailBitmap(thumb));
                            }
                        }
                    } catch (Exception e) {
                        Log.w(TAG, "load video thumbnail failed", e);
                    }
                }).start();
            }
            runOnUiThread(() -> {
                setStatus(summary);
                flashLedState(LED_SAVED, 1800L);
            });
        }
    };

    private final RawVideoRecorderController.Listener rawVideoListener = new RawVideoRecorderController.Listener() {
        @Override
        public void onRawVideoStatus(String status) {
            setStatus(status);
        }

        @Override
        public void onRawVideoStateChanged(boolean recording, String badge) {
            previewBadge = badge;
            if (recording) {
                setLedState(LED_RECORDING);
            } else if (uiState.getIndicatorState() == LED_RECORDING) {
                setLedState(LED_IDLE);
            }
            runOnUiThread(() -> {
                uiState.setVideoRecording(recording);
                if (!recording) uiState.setVideoRecElapsedMs(0L);
                updateShutterState();
                updateHudLine();
            });
        }

        @Override
        public void onRawVideoCapabilities(String camId, int minIsoVal, int maxIsoVal, long minExpVal, long maxExpVal,
                                           float minZoomVal, float maxZoomVal,
                                           int minAeComp, int maxAeComp, float aeStepEv) {
            runOnUiThread(() -> {
                MainActivity.this.activeCameraId = camId;
                MainActivity.this.minIso = Math.max(50, minIsoVal);
                MainActivity.this.minZoom = Math.max(1.0f, minZoomVal);
                MainActivity.this.maxZoom = Math.max(1.0f, maxZoomVal);
                MainActivity.this.currentZoom = Math.max(MainActivity.this.minZoom,
                        Math.min(MainActivity.this.maxZoom, MainActivity.this.currentZoom));
                MainActivity.this.isoStops = ExposureControlState.filterIsoStops(minIsoVal, maxIsoVal);
                MainActivity.this.shutterStops = ExposureControlState.filterShutterStops(minExpVal, maxExpVal);
                refreshZoomUi();
                refreshProUi();
                updateHudLine();
            });
        }

        @Override
        public void onRawVideoMetrics(int iso, long expNs, float focusDist, double measuredFps,
                                      double gpuMs, long elapsedMs, boolean recording) {
            runOnUiThread(() -> {
                liveIso = iso;
                liveExpNs = expNs;
                liveFocusDist = focusDist;
                if (recording) {
                    uiState.setVideoRecElapsedMs(elapsedMs);
                    String secStr = String.format(Locale.US, "%.1fs | %.1ffps | GPU %.1fms | ISO %d",
                            elapsedMs / 1000.0, measuredFps, gpuMs, iso);
                    uiState.setStatusText("REC RAW " + secStr);
                } else {
                    String liveStr = String.format(Locale.US, "RAW 4K%d · %.1ffps · GPU %.1fms",
                            rawVideoFps, measuredFps, gpuMs);
                    uiState.setStatusText(liveStr);
                }
                updateHudLine();
                if (!exposureState.isoLocked || !exposureState.shutterLocked) {
                    refreshProUi();
                }
            });
        }

        @Override
        public void onRawVideoFocusLocked(boolean success) {
            runOnUiThread(() -> {
                if (focusReticle != null) focusReticle.onFocusLocked(success);
            });
        }

        @Override
        public void onRawVideoSaved(String summary, Uri uri, String displayName) {
            if (uri != null) {
                lastPhotoUri = uri;
                new Thread(() -> {
                    try {
                        if (Build.VERSION.SDK_INT >= 29) {
                            Bitmap thumb = getContentResolver().loadThumbnail(uri, new android.util.Size(256, 256), null);
                            if (thumb != null) {
                                runOnUiThread(() -> setThumbnailBitmap(thumb));
                            }
                        }
                    } catch (Exception e) {
                        Log.w(TAG, "load raw video thumbnail failed", e);
                    }
                }).start();
            }
            runOnUiThread(() -> {
                setStatus(summary);
                flashLedState(LED_SAVED, 1800L);
            });
        }
    };

    private final LivePhotoController.Listener livePhotoListener = new LivePhotoController.Listener() {
        @Override
        public void onLiveStatus(String status) {
            setStatus(status);
        }

        @Override
        public void onLiveCapabilities(String camId, int minIsoVal, int maxIsoVal, long minExpVal, long maxExpVal,
                                       int minAeComp, int maxAeComp, float aeStepEv) {
            runOnUiThread(() -> {
                MainActivity.this.activeCameraId = camId;
                MainActivity.this.minIso = Math.max(50, minIsoVal);
                MainActivity.this.minZoom = 1.0f;
                MainActivity.this.maxZoom = 1.0f;
                MainActivity.this.currentZoom = 1.0f;
                MainActivity.this.isoStops = ExposureControlState.filterIsoStops(minIsoVal, maxIsoVal);
                MainActivity.this.shutterStops = ExposureControlState.filterShutterStops(minExpVal, maxExpVal);
                refreshZoomUi();
                refreshProUi();
                updateShutterState();
                updateHudLine();
            });
        }

        @Override
        public void onLiveMetrics(int iso, long expNs, float focusDist, double measuredFps, double gpuMs, int activePostRolls) {
            runOnUiThread(() -> {
                liveIso = iso;
                liveExpNs = expNs;
                liveFocusDist = focusDist;
                previewBadge = String.format(Locale.US, "LIVE %.0ffps", measuredFps);
                updateHudLine();
                if (!exposureState.isoLocked || !exposureState.shutterLocked) {
                    refreshProUi();
                }
            });
        }

        @Override
        public void onLiveFocusLocked(boolean success) {
            runOnUiThread(() -> {
                if (focusReticle != null) focusReticle.onFocusLocked(success);
            });
        }

        @Override
        public void onLiveShotStarted(long shotId, int activePostRolls) {
            setLedState(LED_LIVE_POST);
            runOnUiThread(() -> {
                setStatus("实况录制中 (+1.5s) · 并行合成 HDR 封面...");
                updateShutterState();
            });
        }

        @Override
        public void onLiveShotSaved(String summary, Uri photoUri, Bitmap thumbnail, int activePostRolls) {
            runOnUiThread(() -> {
                if (photoUri != null) lastPhotoUri = photoUri;
                if (thumbnail != null) setThumbnailBitmap(thumbnail);
                setStatus(summary);
                flashLedState(LED_SAVED, 1800L);
                updateShutterState();
            });
        }

        @Override
        public void onLiveShotFailed(String reason, int activePostRolls) {
            runOnUiThread(() -> {
                setStatus(reason);
                flashLedState(LED_ERROR, 2000L);
                updateShutterState();
            });
        }
    };

    private void setStatus(String s) {
        runOnUiThread(() -> uiState.setStatusText(s));
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (returningFromSettings) {
            returningFromSettings = false;
            loadSettingsFromPrefs();
            refreshAllUi();
        }
        if (orientationListener != null && orientationListener.canDetectOrientation()) {
            orientationListener.enable();
        }
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.CAMERA}, REQ_CAMERA);
            return;
        }
        final int resumeGen = modeSwitchGen.incrementAndGet();
        final int targetMode = currentMode;
        modeSwitchExecutor.execute(() -> {
            if (modeSwitchGen.get() != resumeGen) return;
            if (targetMode == 3) {
                if (livePhotoController != null) livePhotoController.start();
            } else if (targetMode == 2) {
                if (rawVideoController != null) rawVideoController.start();
            } else if (targetMode == 1) {
                if (videoController != null) videoController.start();
            } else {
                if (camera != null) camera.start();
            }
        });
    }

    @Override
    protected void onPause() {
        if (orientationListener != null) orientationListener.disable();
        modeSwitchGen.incrementAndGet();
        Future<?> f = modeSwitchExecutor.submit(() -> {
            if (livePhotoController != null) livePhotoController.stop();
            if (rawVideoController != null) rawVideoController.stop();
            if (videoController != null) videoController.stop();
            if (camera != null) camera.stop();
        });
        try {
            f.get(3000, TimeUnit.MILLISECONDS);
        } catch (Exception ignored) {}
        super.onPause();
    }

    @Override
    protected void onDestroy() {
        modeSwitchExecutor.shutdownNow();
        if (captureQueue != null) captureQueue.shutdown();
        if (lastThumbBmp != null && !lastThumbBmp.isRecycled()) {
            lastThumbBmp.recycle();
            lastThumbBmp = null;
        }
        super.onDestroy();
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        if (requestCode == REQ_CAMERA) {
            if (grantResults.length > 0 && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                if (camera != null) camera.start();
            } else {
                setStatus("CAMERA permission denied");
            }
        } else if (requestCode == REQ_CAMERA + 1) {
            if (grantResults.length > 0 && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                setStatus("RECORD_AUDIO granted");
            } else {
                setStatus("RECORD_AUDIO denied (video will record muted)");
            }
        }
    }
}
