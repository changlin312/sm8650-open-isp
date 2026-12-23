package com.sm8650.rawburst;

import android.Manifest;
import android.app.Activity;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.ImageFormat;
import android.graphics.Matrix;
import android.graphics.Rect;
import android.graphics.SurfaceTexture;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureFailure;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;
import android.hardware.camera2.DngCreator;
import android.hardware.camera2.TotalCaptureResult;
import android.hardware.camera2.params.BlackLevelPattern;
import android.hardware.camera2.params.ColorSpaceTransform;
import android.hardware.camera2.params.LensShadingMap;
import android.hardware.camera2.params.MeteringRectangle;
import android.hardware.camera2.params.RggbChannelVector;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.Image;
import android.media.ImageReader;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.util.Log;
import android.util.Pair;
import android.util.Range;
import android.util.Rational;
import android.util.Size;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.Surface;
import android.view.TextureView;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Date;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

public class MainActivity extends Activity {
    private static final String TAG = "RawBurst";
    private static final int REQ_CAMERA = 1001;

    private static final float[] ZOOM_OPTIONS = {1.0f, 2.0f, 2.1f, 5.0f};
    private static final int[] FRAME_OPTIONS = {6, 8, 10};
    private static final float[] EV_OPTIONS = {-1.0f, -0.5f, 0.0f};
    private static final String[] SCENE_OPTIONS = {"night", "isz21", "indoor", "backlit", "gt100"};
    private static final int[] DARK_SWEEP_ISOS = {100, 400, 800, 1600, 3200, 6400, 12800};
    private static final int[] DARK_SWEEP_ISOS_LOW = {100, 200, 400, 800, 1200, 1600};
    private static final long DARK_SWEEP_EXP_NS = 33_333_333L; // 1/30s fixed dark exposure
    private static final int DARK_SWEEP_FRAMES = 8;
    private static final int[] PTC_SWEEP_ISOS = {100, 400, 800, 1600, 3200, 6400};
    private static final int[] PTC_SWEEP_ISOS_LOW = {100, 200, 400, 800, 1200, 1600};
    private static final int PTC_SWEEP_FRAMES = 4;

    private static class SweepStep {
        final String scene;
        final int iso;
        final long expNs;
        final int frames;
        final float zoom;
        SweepStep(String scene, int iso, long expNs, int frames, float zoom) {
            this.scene = scene;
            this.iso = iso;
            this.expNs = expNs;
            this.frames = frames;
            this.zoom = zoom;
        }
    }

    private final List<SweepStep> sweepQueue = new ArrayList<>();
    private int sweepTotalSteps = 0;
    private int sweepDoneSteps = 0;
    private String sweepName = "";
    private Button darkSweepBtn;
    private Button ptcSweepBtn;
    private Button camToggleBtn;

    private String currentCameraId = "0";
    private float currentZoom = 1.0f;
    private int currentFrames = 8;
    private float currentEvBias = 0.0f;
    private String currentScene = "test";

    private boolean autoCapturePending = false;
    private int autoCaptureFrames = 4;
    private int previewFrameCount = 0;

    private CameraManager cameraManager;
    private CameraCharacteristics characteristics;
    private CameraDevice cameraDevice;
    private CameraCaptureSession captureSession;
    private ImageReader rawReader;
    private Size rawSize;
    private Size previewSize;

    private HandlerThread bgThread;
    private Handler bgHandler;
    private HandlerThread ioThread;
    private Handler ioHandler;

    private TextureView textureView;
    private TextView hudText;
    private TextView statusText;
    private Button captureBtn;
    private final List<Button> zoomButtons = new ArrayList<>();
    private final List<Button> frameButtons = new ArrayList<>();
    private final List<Button> evButtons = new ArrayList<>();
    private final List<Button> sceneButtons = new ArrayList<>();

    private volatile TotalCaptureResult lastPreviewResult;
    private volatile boolean isCapturingBurst = false;

    // Active burst state (touched on bgHandler / ioHandler synchronized by burstLock)
    private final Object burstLock = new Object();
    private File activeBurstDir;
    private int activeBurstExpected = 0;
    private int activeBurstDispatched = 0;
    private int activeBurstSaved = 0;
    private int activeBurstFailed = 0;
    private long activeBurstStartWallMs = 0;
    private long activeLockedExpNs = 0;
    private int activeLockedIso = 0;
    private float activeLockedZoom = 1.0f;
    private Float activeLockedFocusDist = null;
    private String activeBurstScene = "test";
    private final Map<Long, Image> pendingImages = new ConcurrentHashMap<>();
    private final Map<Long, TotalCaptureResult> pendingResults = new ConcurrentHashMap<>();
    private final List<JSONObject> activeFrameMetas = new ArrayList<>();

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        cameraManager = (CameraManager) getSystemService(Context.CAMERA_SERVICE);
        parseLaunchIntent(getIntent());
        buildUi();
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        String prevCam = currentCameraId;
        parseLaunchIntent(intent);
        refreshOptionButtons();
        if (!prevCam.equals(currentCameraId) && !isCapturingBurst) {
            reopenCamera();
            return;
        }
        if (captureSession != null && !isCapturingBurst) {
            startPreviewRepeating();
            if (autoCapturePending && lastPreviewResult != null) {
                autoCapturePending = false;
                triggerBurstCapture(autoCaptureFrames);
            }
        }
    }

    private void parseLaunchIntent(Intent intent) {
        if (intent == null) return;
        String cam = intent.getStringExtra("cam");
        if (cam != null && !cam.isEmpty()) currentCameraId = cam;
        if (intent.hasExtra("zoom")) currentZoom = intent.getFloatExtra("zoom", currentZoom);
        if (intent.hasExtra("frames")) {
            int f = intent.getIntExtra("frames", currentFrames);
            currentFrames = Math.max(2, Math.min(12, f));
            autoCaptureFrames = currentFrames;
        }
        if (intent.hasExtra("ev")) currentEvBias = intent.getFloatExtra("ev", currentEvBias);
        String sc = intent.getStringExtra("scene");
        if (sc != null && !sc.isEmpty()) currentScene = sc;
        String auto = intent.getStringExtra("auto_capture");
        if ("true".equalsIgnoreCase(auto) || intent.getBooleanExtra("auto_capture", false)) {
            autoCapturePending = true;
            autoCaptureFrames = intent.hasExtra("frames")
                    ? Math.max(2, Math.min(12, intent.getIntExtra("frames", 4))) : 4;
        }
    }

    private void buildUi() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.BLACK);

        // Top HUD
        hudText = new TextView(this);
        hudText.setTextColor(Color.WHITE);
        hudText.setTextSize(13f);
        hudText.setPadding(24, 36, 24, 16);
        hudText.setBackgroundColor(Color.parseColor("#111111"));
        hudText.setText("SM8650 RawBurst — initializing...");
        root.addView(hudText, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        // Viewfinder container (flex weight)
        FrameLayout vfWrap = new FrameLayout(this);
        textureView = new TextureView(this);
        vfWrap.addView(textureView, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT, Gravity.CENTER));
        textureView.setOnTouchListener((v, e) -> {
            if (e.getAction() == MotionEvent.ACTION_UP) {
                triggerTapToFocus(e.getX(), e.getY(), v.getWidth(), v.getHeight());
            }
            return true;
        });
        root.addView(vfWrap, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        // Controls panel
        LinearLayout panel = new LinearLayout(this);
        panel.setOrientation(LinearLayout.VERTICAL);
        panel.setBackgroundColor(Color.parseColor("#111111"));
        panel.setPadding(16, 12, 16, 24);

        // Row 1: Cam toggle + Zoom
        LinearLayout rowZoom = makeRow();
        camToggleBtn = makeChipButton("Cam 0", v -> {
            if (isCapturingBurst) return;
            String next = "3".equals(currentCameraId) ? "0" : "3";
            currentCameraId = next;
            if ("3".equals(next)) currentZoom = 1.0f;
            refreshOptionButtons();
            reopenCamera();
        });
        rowZoom.addView(camToggleBtn, chipLp());
        for (float z : ZOOM_OPTIONS) {
            final float zf = z;
            Button b = makeChipButton(String.format(Locale.US, "%.1fx", z), v -> {
                currentZoom = zf;
                refreshOptionButtons();
                if (!isCapturingBurst) startPreviewRepeating();
            });
            zoomButtons.add(b);
            rowZoom.addView(b, chipLp());
        }
        panel.addView(rowZoom);

        // Row 2: Frames + EV bias
        LinearLayout rowFE = makeRow();
        for (int f : FRAME_OPTIONS) {
            final int ff = f;
            Button b = makeChipButton(ff + "f", v -> {
                currentFrames = ff;
                refreshOptionButtons();
            });
            frameButtons.add(b);
            rowFE.addView(b, chipLp());
        }
        for (float ev : EV_OPTIONS) {
            final float evf = ev;
            Button b = makeChipButton(String.format(Locale.US, "EV%+.1f", ev), v -> {
                currentEvBias = evf;
                refreshOptionButtons();
            });
            evButtons.add(b);
            rowFE.addView(b, chipLp());
        }
        panel.addView(rowFE);

        // Row 3: Scene tag
        LinearLayout rowScene = makeRow();
        for (String sc : SCENE_OPTIONS) {
            final String scf = sc;
            Button b = makeChipButton(scf, v -> {
                currentScene = scf;
                refreshOptionButtons();
            });
            sceneButtons.add(b);
            rowScene.addView(b, chipLp());
        }
        panel.addView(rowScene);

        // Row 4: One-tap ELD calibration sweeps
        LinearLayout rowCalib = makeRow();
        darkSweepBtn = makeChipButton("DARK SWEEP (ISO 100-12800)", v -> startDarkSweep());
        darkSweepBtn.setBackgroundColor(Color.parseColor("#4A148C"));
        ptcSweepBtn = makeChipButton("PTC SWEEP (ISO 100-6400)", v -> startPtcSweep());
        ptcSweepBtn.setBackgroundColor(Color.parseColor("#00695C"));
        rowCalib.addView(darkSweepBtn, chipLp());
        rowCalib.addView(ptcSweepBtn, chipLp());
        panel.addView(rowCalib);

        // Row 5: Capture button
        captureBtn = new Button(this);
        captureBtn.setText("CAPTURE RAW BURST");
        captureBtn.setTextColor(Color.WHITE);
        captureBtn.setBackgroundColor(Color.parseColor("#C62828"));
        captureBtn.setTextSize(16f);
        LinearLayout.LayoutParams btnLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 132);
        btnLp.setMargins(8, 12, 8, 8);
        captureBtn.setOnClickListener(v -> triggerBurstCapture(currentFrames));
        panel.addView(captureBtn, btnLp);

        statusText = new TextView(this);
        statusText.setTextColor(Color.parseColor("#B0BEC5"));
        statusText.setTextSize(11.5f);
        statusText.setPadding(8, 4, 8, 0);
        statusText.setText("Ready (unprocessed RAW_SENSOR DNG, AE/AWB/AF locked per burst)");
        panel.addView(statusText);

        root.addView(panel, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        setContentView(root);
        refreshOptionButtons();
    }

    private LinearLayout makeRow() {
        LinearLayout r = new LinearLayout(this);
        r.setOrientation(LinearLayout.HORIZONTAL);
        r.setPadding(0, 4, 0, 4);
        return r;
    }

    private LinearLayout.LayoutParams chipLp() {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, 88, 1f);
        lp.setMargins(4, 0, 4, 0);
        return lp;
    }

    private Button makeChipButton(String text, View.OnClickListener l) {
        Button b = new Button(this);
        b.setText(text);
        b.setAllCaps(false);
        b.setTextSize(12f);
        b.setTextColor(Color.WHITE);
        b.setPadding(4, 0, 4, 0);
        b.setOnClickListener(l);
        return b;
    }

    private void refreshOptionButtons() {
        if (camToggleBtn != null) {
            boolean isUw = "3".equals(currentCameraId);
            camToggleBtn.setText(isUw ? "Cam3 0.7x" : "Cam0 1x");
            camToggleBtn.setBackgroundColor(isUw ? Color.parseColor("#E65100") : Color.parseColor("#37474F"));
        }
        for (int i = 0; i < ZOOM_OPTIONS.length; i++) {
            boolean sel = Math.abs(currentZoom - ZOOM_OPTIONS[i]) < 0.01f;
            zoomButtons.get(i).setBackgroundColor(sel ? Color.parseColor("#1976D2") : Color.parseColor("#2A2A2A"));
        }
        for (int i = 0; i < FRAME_OPTIONS.length; i++) {
            boolean sel = currentFrames == FRAME_OPTIONS[i];
            frameButtons.get(i).setBackgroundColor(sel ? Color.parseColor("#1976D2") : Color.parseColor("#2A2A2A"));
        }
        for (int i = 0; i < EV_OPTIONS.length; i++) {
            boolean sel = Math.abs(currentEvBias - EV_OPTIONS[i]) < 0.01f;
            evButtons.get(i).setBackgroundColor(sel ? Color.parseColor("#1976D2") : Color.parseColor("#2A2A2A"));
        }
        for (int i = 0; i < SCENE_OPTIONS.length; i++) {
            boolean sel = currentScene.equals(SCENE_OPTIONS[i]);
            sceneButtons.get(i).setBackgroundColor(sel ? Color.parseColor("#2E7D32") : Color.parseColor("#2A2A2A"));
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        startThreads();
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.CAMERA}, REQ_CAMERA);
            return;
        }
        if (textureView.isAvailable()) {
            openCamera();
        } else {
            textureView.setSurfaceTextureListener(surfaceListener);
        }
    }

    @Override
    protected void onPause() {
        closeCamera();
        stopThreads();
        super.onPause();
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        if (requestCode == REQ_CAMERA && grantResults.length > 0
                && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
            if (textureView.isAvailable()) openCamera();
            else textureView.setSurfaceTextureListener(surfaceListener);
        } else {
            setStatus("CAMERA permission denied");
        }
    }

    private final TextureView.SurfaceTextureListener surfaceListener = new TextureView.SurfaceTextureListener() {
        @Override
        public void onSurfaceTextureAvailable(SurfaceTexture surface, int width, int height) {
            openCamera();
        }

        @Override
        public void onSurfaceTextureSizeChanged(SurfaceTexture surface, int width, int height) {
            configurePreviewTransform(width, height);
        }

        @Override
        public boolean onSurfaceTextureDestroyed(SurfaceTexture surface) {
            return true;
        }

        @Override
        public void onSurfaceTextureUpdated(SurfaceTexture surface) {
        }
    };

    private void startThreads() {
        bgThread = new HandlerThread("RawBurstCam");
        bgThread.start();
        bgHandler = new Handler(bgThread.getLooper());
        ioThread = new HandlerThread("RawBurstIO");
        ioThread.start();
        ioHandler = new Handler(ioThread.getLooper());
    }

    private void stopThreads() {
        if (bgThread != null) {
            bgThread.quitSafely();
            try { bgThread.join(1000); } catch (InterruptedException ignored) {}
            bgThread = null;
            bgHandler = null;
        }
        if (ioThread != null) {
            ioThread.quitSafely();
            try { ioThread.join(1000); } catch (InterruptedException ignored) {}
            ioThread = null;
            ioHandler = null;
        }
    }

    private void openCamera() {
        if (cameraDevice != null || bgHandler == null) return;
        try {
            characteristics = cameraManager.getCameraCharacteristics(currentCameraId);
            StreamConfigurationMap map = characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
            if (map == null) throw new RuntimeException("No StreamConfigurationMap for cam " + currentCameraId);

            Size[] rawSizes = map.getOutputSizes(ImageFormat.RAW_SENSOR);
            if (rawSizes == null || rawSizes.length == 0) {
                throw new RuntimeException("Cam " + currentCameraId + " does not support RAW_SENSOR");
            }
            rawSize = pickLargest(rawSizes);
            Size[] prevSizes = map.getOutputSizes(SurfaceTexture.class);
            previewSize = pickBestPreview(prevSizes, 1440, 1080);

            Log.i(TAG, "Opening cam=" + currentCameraId + " raw=" + rawSize + " preview=" + previewSize);
            updateSweepButtonLabels();
            rawReader = ImageReader.newInstance(rawSize.getWidth(), rawSize.getHeight(),
                    ImageFormat.RAW_SENSOR, 14);
            rawReader.setOnImageAvailableListener(onRawAvailable, bgHandler);

            cameraManager.openCamera(currentCameraId, stateCallback, bgHandler);
        } catch (Exception e) {
            Log.e(TAG, "openCamera failed", e);
            setStatus("openCamera failed: " + e.getMessage());
        }
    }

    private void reopenCamera() {
        lastPreviewResult = null;
        closeCamera();
        if (textureView.isAvailable()) {
            openCamera();
        }
    }

    private int[] getAdaptiveSweepIsos(boolean isDark) {
        Range<Integer> isoRange = characteristics != null
                ? characteristics.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE) : null;
        if (isoRange != null && isoRange.getUpper() <= 1600) {
            return isDark ? DARK_SWEEP_ISOS_LOW : PTC_SWEEP_ISOS_LOW;
        }
        return isDark ? DARK_SWEEP_ISOS : PTC_SWEEP_ISOS;
    }

    private void updateSweepButtonLabels() {
        int[] dIsos = getAdaptiveSweepIsos(true);
        int[] pIsos = getAdaptiveSweepIsos(false);
        final String dLabel = String.format(Locale.US, "DARK (%d-%d)", dIsos[0], dIsos[dIsos.length - 1]);
        final String pLabel = String.format(Locale.US, "PTC (%d-%d)", pIsos[0], pIsos[pIsos.length - 1]);
        runOnUiThread(() -> {
            if (darkSweepBtn != null) darkSweepBtn.setText(dLabel);
            if (ptcSweepBtn != null) ptcSweepBtn.setText(pLabel);
        });
    }

    private void closeCamera() {
        if (captureSession != null) {
            captureSession.close();
            captureSession = null;
        }
        if (cameraDevice != null) {
            cameraDevice.close();
            cameraDevice = null;
        }
        if (rawReader != null) {
            rawReader.close();
            rawReader = null;
        }
        synchronized (burstLock) {
            for (Image img : pendingImages.values()) {
                try { img.close(); } catch (Exception ignored) {}
            }
            pendingImages.clear();
            pendingResults.clear();
        }
        isCapturingBurst = false;
    }

    private final CameraDevice.StateCallback stateCallback = new CameraDevice.StateCallback() {
        @Override
        public void onOpened(CameraDevice camera) {
            cameraDevice = camera;
            createSession();
        }

        @Override
        public void onDisconnected(CameraDevice camera) {
            camera.close();
            cameraDevice = null;
        }

        @Override
        public void onError(CameraDevice camera, int error) {
            camera.close();
            cameraDevice = null;
            Log.e(TAG, "CameraDevice error=" + error);
            setStatus("Camera error: " + error);
        }
    };

    private void createSession() {
        if (cameraDevice == null || !textureView.isAvailable()) return;
        try {
            SurfaceTexture st = textureView.getSurfaceTexture();
            st.setDefaultBufferSize(previewSize.getWidth(), previewSize.getHeight());
            runOnUiThread(() -> configurePreviewTransform(textureView.getWidth(), textureView.getHeight()));
            Surface prevSurface = new Surface(st);
            Surface rawSurface = rawReader.getSurface();
            previewFrameCount = 0;

            cameraDevice.createCaptureSession(Arrays.asList(prevSurface, rawSurface),
                    new CameraCaptureSession.StateCallback() {
                        @Override
                        public void onConfigured(CameraCaptureSession session) {
                            captureSession = session;
                            startPreviewRepeating();
                        }

                        @Override
                        public void onConfigureFailed(CameraCaptureSession session) {
                            Log.e(TAG, "createCaptureSession failed");
                            setStatus("Session configure failed");
                        }
                    }, bgHandler);
        } catch (Exception e) {
            Log.e(TAG, "createSession failed", e);
            setStatus("createSession failed: " + e.getMessage());
        }
    }

    private void configurePreviewTransform(int viewW, int viewH) {
        if (textureView == null || previewSize == null || viewW == 0 || viewH == 0) return;
        // Portrait 4:3 preview fit inside TextureView without stretching
        float targetAspect = (float) previewSize.getHeight() / (float) previewSize.getWidth(); // 3/4
        float viewAspect = (float) viewW / (float) viewH;
        float sx = 1f, sy = 1f;
        if (viewAspect > targetAspect) {
            sx = targetAspect / viewAspect;
        } else {
            sy = viewAspect / targetAspect;
        }
        Matrix m = new Matrix();
        m.setScale(sx, sy, viewW / 2f, viewH / 2f);
        textureView.setTransform(m);
    }

    private void startPreviewRepeating() {
        if (cameraDevice == null || captureSession == null || !textureView.isAvailable()) return;
        try {
            Surface prevSurface = new Surface(textureView.getSurfaceTexture());
            CaptureRequest.Builder b = cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
            b.addTarget(prevSurface);
            b.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO);
            b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON);
            b.set(CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.CONTROL_AWB_MODE_AUTO);
            b.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
            b.set(CaptureRequest.CONTROL_ZOOM_RATIO, clampZoom(currentZoom));
            b.set(CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE,
                    CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE_ON);
            captureSession.setRepeatingRequest(b.build(), previewCallback, bgHandler);
        } catch (Exception e) {
            Log.e(TAG, "startPreviewRepeating failed", e);
            setStatus("Preview failed: " + e.getMessage());
        }
    }

    private final CameraCaptureSession.CaptureCallback previewCallback = new CameraCaptureSession.CaptureCallback() {
        @Override
        public void onCaptureCompleted(CameraCaptureSession session, CaptureRequest request, TotalCaptureResult result) {
            lastPreviewResult = result;
            previewFrameCount++;
            if (previewFrameCount % 8 == 1) {
                updateHud(result);
            }
            if (autoCapturePending && previewFrameCount >= 18 && !isCapturingBurst) {
                Integer ae = result.get(CaptureResult.CONTROL_AE_STATE);
                if (ae == null || ae == CaptureResult.CONTROL_AE_STATE_CONVERGED
                        || ae == CaptureResult.CONTROL_AE_STATE_FLASH_REQUIRED
                        || ae == CaptureResult.CONTROL_AE_STATE_LOCKED
                        || previewFrameCount >= 40) {
                    autoCapturePending = false;
                    final int n = autoCaptureFrames;
                    runOnUiThread(() -> triggerBurstCapture(n));
                }
            }
        }
    };

    private void triggerTapToFocus(float x, float y, int viewW, int viewH) {
        if (cameraDevice == null || captureSession == null || isCapturingBurst || characteristics == null) return;
        Rect active = characteristics.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE);
        if (active == null) return;
        // Portrait screen (x, y) mapped to sensor 90-deg landscape
        float nx = Math.max(0f, Math.min(1f, y / viewH));
        float ny = Math.max(0f, Math.min(1f, 1f - x / viewW));
        int box = Math.min(active.width(), active.height()) / 10;
        int cx = active.left + (int) (nx * active.width());
        int cy = active.top + (int) (ny * active.height());
        int left = Math.max(active.left, Math.min(active.right - box, cx - box / 2));
        int top = Math.max(active.top, Math.min(active.bottom - box, cy - box / 2));
        MeteringRectangle[] areas = new MeteringRectangle[]{
                new MeteringRectangle(left, top, box, box, MeteringRectangle.METERING_WEIGHT_MAX)
        };
        try {
            Surface prevSurface = new Surface(textureView.getSurfaceTexture());
            CaptureRequest.Builder b = cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
            b.addTarget(prevSurface);
            b.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO);
            b.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_AUTO);
            b.set(CaptureRequest.CONTROL_AF_REGIONS, areas);
            b.set(CaptureRequest.CONTROL_AE_REGIONS, areas);
            b.set(CaptureRequest.CONTROL_ZOOM_RATIO, clampZoom(currentZoom));
            b.set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_START);
            captureSession.capture(b.build(), previewCallback, bgHandler);
            setStatus("AF triggered at (" + (int) x + "," + (int) y + ")");
        } catch (Exception e) {
            Log.e(TAG, "AF trigger failed", e);
        }
    }

    private void startDarkSweep() {
        if (isCapturingBurst || characteristics == null) return;
        Range<Long> expRange = characteristics.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE);
        Range<Integer> isoRange = characteristics.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE);
        long exp = expRange != null ? expRange.clamp(DARK_SWEEP_EXP_NS) : DARK_SWEEP_EXP_NS;
        float zoom = clampZoom(currentZoom);
        int[] sweepIsos = getAdaptiveSweepIsos(true);
        synchronized (burstLock) {
            sweepQueue.clear();
            for (int iso : sweepIsos) {
                int cIso = isoRange != null ? isoRange.clamp(iso) : iso;
                sweepQueue.add(new SweepStep("calib_dark_iso" + cIso, cIso, exp, DARK_SWEEP_FRAMES, zoom));
            }
            sweepTotalSteps = sweepQueue.size();
            sweepDoneSteps = 0;
            sweepName = "DARK";
        }
        Log.i(TAG, "RAWBURST_SWEEP_START kind=DARK steps=" + sweepTotalSteps + " zoom=" + zoom);
        runNextSweepStep();
    }

    private void startPtcSweep() {
        if (isCapturingBurst || characteristics == null) return;
        TotalCaptureResult ref = lastPreviewResult;
        if (ref == null) {
            setStatus("Waiting for preview AE before PTC sweep...");
            return;
        }
        Range<Long> expRange = characteristics.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE);
        Range<Integer> isoRange = characteristics.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE);
        long refExp = ref.get(CaptureResult.SENSOR_EXPOSURE_TIME) != null
                ? ref.get(CaptureResult.SENSOR_EXPOSURE_TIME) : 10_000_000L;
        int refIso = ref.get(CaptureResult.SENSOR_SENSITIVITY) != null
                ? ref.get(CaptureResult.SENSOR_SENSITIVITY) : 100;
        // Maintain constant exposure value (EV) across ISOs so flat field never clips
        double baseEv = (double) refExp * (double) refIso;
        float zoom = clampZoom(currentZoom);
        int[] sweepIsos = getAdaptiveSweepIsos(false);
        synchronized (burstLock) {
            sweepQueue.clear();
            for (int iso : sweepIsos) {
                int cIso = isoRange != null ? isoRange.clamp(iso) : iso;
                long exp = Math.round(baseEv / Math.max(1, cIso));
                if (expRange != null) exp = expRange.clamp(exp);
                sweepQueue.add(new SweepStep("calib_ptc_iso" + cIso, cIso, exp, PTC_SWEEP_FRAMES, zoom));
            }
            sweepTotalSteps = sweepQueue.size();
            sweepDoneSteps = 0;
            sweepName = "PTC";
        }
        Log.i(TAG, "RAWBURST_SWEEP_START kind=PTC steps=" + sweepTotalSteps + " zoom=" + zoom + " baseEv=" + baseEv);
        runNextSweepStep();
    }

    private void runNextSweepStep() {
        final SweepStep step;
        final int stepIdx;
        final int total;
        synchronized (burstLock) {
            if (sweepQueue.isEmpty()) {
                Log.i(TAG, "RAWBURST_SWEEP_DONE kind=" + sweepName + " total=" + sweepTotalSteps);
                setStatus(String.format(Locale.US, "%s sweep DONE (%d/%d bursts saved)!",
                        sweepName, sweepDoneSteps, sweepTotalSteps));
                sweepName = "";
                return;
            }
            step = sweepQueue.remove(0);
            stepIdx = sweepDoneSteps + 1;
            total = sweepTotalSteps;
        }
        setStatus(String.format(Locale.US, "%s sweep %d/%d: ISO%d 1/%.0fs (%df)...",
                sweepName, stepIdx, total, step.iso, 1e9 / Math.max(1L, step.expNs), step.frames));
        triggerBurstCaptureWithParams(step.frames, step.expNs, step.iso, step.zoom, step.scene,
                lastPreviewResult != null ? lastPreviewResult.get(CaptureResult.LENS_FOCUS_DISTANCE) : null);
    }

    private void triggerBurstCapture(int frameCount) {
        if (isCapturingBurst || cameraDevice == null || captureSession == null || characteristics == null) return;
        TotalCaptureResult ref = lastPreviewResult;
        if (ref == null) {
            setStatus("Waiting for preview AE to converge...");
            return;
        }
        Range<Long> expRange = characteristics.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE);
        Range<Integer> isoRange = characteristics.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE);

        long baseExpNs = ref.get(CaptureResult.SENSOR_EXPOSURE_TIME) != null
                ? ref.get(CaptureResult.SENSOR_EXPOSURE_TIME) : 10_000_000L;
        int baseIso = ref.get(CaptureResult.SENSOR_SENSITIVITY) != null
                ? ref.get(CaptureResult.SENSOR_SENSITIVITY) : 100;
        long lockedExpNs = (long) Math.round(baseExpNs * Math.pow(2.0, currentEvBias));
        int lockedIso = baseIso;
        if (expRange != null) lockedExpNs = expRange.clamp(lockedExpNs);
        if (isoRange != null) lockedIso = isoRange.clamp(lockedIso);
        Float focusDist = ref.get(CaptureResult.LENS_FOCUS_DISTANCE);
        float lockedZoom = clampZoom(currentZoom);
        triggerBurstCaptureWithParams(frameCount, lockedExpNs, lockedIso, lockedZoom, currentScene, focusDist);
    }

    private void triggerBurstCaptureWithParams(
            int frameCount, long lockedExpNs, int lockedIso, float lockedZoom, String sceneTag, Float focusDist) {
        if (isCapturingBurst || cameraDevice == null || captureSession == null || characteristics == null) return;
        isCapturingBurst = true;
        runOnUiThread(() -> {
            captureBtn.setEnabled(false);
            captureBtn.setBackgroundColor(Color.parseColor("#616161"));
            if (darkSweepBtn != null) darkSweepBtn.setEnabled(false);
            if (ptcSweepBtn != null) ptcSweepBtn.setEnabled(false);
            if (camToggleBtn != null) camToggleBtn.setEnabled(false);
        });

        try {
            String stamp = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
            String folderName = String.format(Locale.US, "%s_cam%s_%.1fx_%s",
                    sceneTag, currentCameraId, lockedZoom, stamp);
            File baseDir = new File(getExternalFilesDir(null), "bursts");
            File burstDir = new File(baseDir, folderName);
            if (!burstDir.mkdirs() && !burstDir.isDirectory()) {
                throw new IOException("Cannot create dir: " + burstDir.getAbsolutePath());
            }

            synchronized (burstLock) {
                for (Image img : pendingImages.values()) {
                    try { img.close(); } catch (Exception ignored) {}
                }
                pendingImages.clear();
                pendingResults.clear();
                activeFrameMetas.clear();
                activeBurstDir = burstDir;
                activeBurstExpected = frameCount;
                activeBurstDispatched = 0;
                activeBurstSaved = 0;
                activeBurstFailed = 0;
                activeBurstStartWallMs = System.currentTimeMillis();
                activeLockedExpNs = lockedExpNs;
                activeLockedIso = lockedIso;
                activeLockedZoom = lockedZoom;
                activeLockedFocusDist = focusDist;
                activeBurstScene = sceneTag;
            }

            Log.i(TAG, "RAWBURST_START dir=" + burstDir.getAbsolutePath()
                    + " frames=" + frameCount + " zoom=" + lockedZoom
                    + " iso=" + lockedIso + " expNs=" + lockedExpNs
                    + " focusDist=" + focusDist);
            setStatus(String.format(Locale.US, "Capturing %d RAW frames @ %.1fx ISO%d 1/%.0fs...",
                    frameCount, lockedZoom, lockedIso, 1e9 / Math.max(1L, lockedExpNs)));

            List<CaptureRequest> reqs = new ArrayList<>();
            Surface rawSurface = rawReader.getSurface();
            for (int i = 0; i < frameCount; i++) {
                CaptureRequest.Builder b = cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE);
                b.addTarget(rawSurface);
                b.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO);
                b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF);
                b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, lockedExpNs);
                b.set(CaptureRequest.SENSOR_SENSITIVITY, lockedIso);
                b.set(CaptureRequest.CONTROL_AWB_LOCK, true);
                if (focusDist != null) {
                    b.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF);
                    b.set(CaptureRequest.LENS_FOCUS_DISTANCE, focusDist);
                } else {
                    b.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
                }
                b.set(CaptureRequest.CONTROL_ZOOM_RATIO, lockedZoom);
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

            captureSession.captureBurst(reqs, burstCallback, bgHandler);
        } catch (Exception e) {
            Log.e(TAG, "triggerBurstCapture failed", e);
            setStatus("Burst failed: " + e.getMessage());
            finishBurstUi();
        }
    }

    private final CameraCaptureSession.CaptureCallback burstCallback = new CameraCaptureSession.CaptureCallback() {
        @Override
        public void onCaptureCompleted(CameraCaptureSession session, CaptureRequest request, TotalCaptureResult result) {
            Long ts = result.get(CaptureResult.SENSOR_TIMESTAMP);
            if (ts == null) {
                Log.w(TAG, "CaptureResult missing SENSOR_TIMESTAMP");
                synchronized (burstLock) { activeBurstFailed++; }
                checkBurstComplete();
                return;
            }
            pendingResults.put(ts, result);
            tryDrainPaired(ts);
        }

        @Override
        public void onCaptureFailed(CameraCaptureSession session, CaptureRequest request, CaptureFailure failure) {
            Log.e(TAG, "Burst frame failed reason=" + failure.getReason());
            synchronized (burstLock) { activeBurstFailed++; }
            checkBurstComplete();
        }
    };

    private final ImageReader.OnImageAvailableListener onRawAvailable = reader -> {
        Image img = reader.acquireNextImage();
        if (img == null) return;
        long ts = img.getTimestamp();
        if (!isCapturingBurst) {
            img.close();
            return;
        }
        pendingImages.put(ts, img);
        tryDrainPaired(ts);
    };

    private void tryDrainPaired(long ts) {
        final Image img;
        final TotalCaptureResult res;
        final File outDir;
        final int idx;
        synchronized (burstLock) {
            if (!pendingImages.containsKey(ts) || !pendingResults.containsKey(ts)) return;
            img = pendingImages.remove(ts);
            res = pendingResults.remove(ts);
            outDir = activeBurstDir;
            idx = activeBurstDispatched++;
        }
        if (img == null || res == null || outDir == null) {
            if (img != null) img.close();
            return;
        }

        ioHandler.post(() -> {
            File dngFile = new File(outDir, String.format(Locale.US, "frame_%02d.dng", idx));
            try (DngCreator dng = new DngCreator(characteristics, res);
                 FileOutputStream fos = new FileOutputStream(dngFile)) {
                dng.writeImage(fos, img);
                JSONObject meta = buildFrameMeta(idx, ts, dngFile.getName(), dngFile.length(), res);
                synchronized (burstLock) {
                    activeFrameMetas.add(meta);
                    activeBurstSaved++;
                }
                Log.i(TAG, "Saved " + dngFile.getName() + " (" + dngFile.length() + " B) ts=" + ts);
            } catch (Exception e) {
                Log.e(TAG, "Failed writing " + dngFile.getName(), e);
                synchronized (burstLock) { activeBurstFailed++; }
            } finally {
                img.close();
                checkBurstComplete();
            }
        });
    }

    private JSONObject buildFrameMeta(int idx, long ts, String name, long bytes, TotalCaptureResult res) {
        JSONObject o = new JSONObject();
        try {
            o.put("index", idx);
            o.put("file", name);
            o.put("bytes", bytes);
            o.put("timestampNs", ts);
            o.put("exposureTimeNs", res.get(CaptureResult.SENSOR_EXPOSURE_TIME));
            o.put("iso", res.get(CaptureResult.SENSOR_SENSITIVITY));
            o.put("postRawSensitivityBoost", res.get(CaptureResult.CONTROL_POST_RAW_SENSITIVITY_BOOST));
            o.put("focusDistance", res.get(CaptureResult.LENS_FOCUS_DISTANCE));
            o.put("focalLengthMm", res.get(CaptureResult.LENS_FOCAL_LENGTH));
            o.put("zoomRatio", res.get(CaptureResult.CONTROL_ZOOM_RATIO));
            o.put("nrMode", res.get(CaptureResult.NOISE_REDUCTION_MODE));
            o.put("edgeMode", res.get(CaptureResult.EDGE_MODE));
            o.put("hotPixelMode", res.get(CaptureResult.HOT_PIXEL_MODE));

            float[] dynBl = res.get(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL);
            if (dynBl != null) {
                JSONArray a = new JSONArray();
                for (float v : dynBl) a.put(v);
                o.put("dynamicBlackLevel", a);
            }
            Pair<Double, Double>[] np = res.get(CaptureResult.SENSOR_NOISE_PROFILE);
            if (np != null) {
                JSONArray a = new JSONArray();
                for (Pair<Double, Double> p : np) {
                    JSONArray ch = new JSONArray();
                    ch.put(p.first);
                    ch.put(p.second);
                    a.put(ch);
                }
                o.put("noiseProfile", a);
            }
            RggbChannelVector awb = res.get(CaptureResult.COLOR_CORRECTION_GAINS);
            if (awb != null) {
                JSONArray a = new JSONArray();
                a.put(awb.getRed()).put(awb.getGreenEven()).put(awb.getGreenOdd()).put(awb.getBlue());
                o.put("awbGains", a);
            }
            ColorSpaceTransform cct = res.get(CaptureResult.COLOR_CORRECTION_TRANSFORM);
            if (cct != null) {
                JSONArray a = new JSONArray();
                for (int r = 0; r < 3; r++) {
                    for (int c = 0; c < 3; c++) {
                        Rational rat = cct.getElement(c, r);
                        a.put(rat != null && rat.getDenominator() != 0 ? rat.doubleValue() : 0.0);
                    }
                }
                o.put("colorCorrectionTransform", a);
            }
            LensShadingMap lsm = res.get(CaptureResult.STATISTICS_LENS_SHADING_CORRECTION_MAP);
            if (lsm != null) {
                o.put("lscSize", lsm.getColumnCount() + "x" + lsm.getRowCount());
            }
            Rect crop = res.get(CaptureResult.SCALER_CROP_REGION);
            if (crop != null) o.put("scalerCropRegion", crop.flattenToString());
        } catch (Exception ignored) {}
        return o;
    }

    private void checkBurstComplete() {
        final File outDir;
        final int saved, failed, expected;
        final long elapsedMs;
        final JSONObject summary;
        synchronized (burstLock) {
            if (!isCapturingBurst) return;
            if (activeBurstSaved + activeBurstFailed < activeBurstExpected) return;
            outDir = activeBurstDir;
            saved = activeBurstSaved;
            failed = activeBurstFailed;
            expected = activeBurstExpected;
            elapsedMs = System.currentTimeMillis() - activeBurstStartWallMs;
            summary = new JSONObject();
            try {
                summary.put("cameraId", currentCameraId);
                summary.put("scene", activeBurstScene);
                summary.put("zoomRatio", activeLockedZoom);
                summary.put("rawSize", rawSize.getWidth() + "x" + rawSize.getHeight());
                summary.put("requestedFrames", expected);
                summary.put("savedFrames", saved);
                summary.put("failedFrames", failed);
                summary.put("elapsedMs", elapsedMs);
                summary.put("lockedExposureTimeNs", activeLockedExpNs);
                summary.put("lockedIso", activeLockedIso);
                summary.put("evBias", currentEvBias);
                summary.put("lockedFocusDistance", activeLockedFocusDist);
                Integer cfa = characteristics.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT);
                summary.put("staticCfaCode", cfa);
                summary.put("staticCfaName", cfaName(cfa));
                summary.put("staticWhiteLevel", characteristics.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL));
                BlackLevelPattern blp = characteristics.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN);
                if (blp != null) {
                    int[] bl = new int[4];
                    blp.copyTo(bl, 0);
                    JSONArray bla = new JSONArray();
                    for (int v : bl) bla.put(v);
                    summary.put("staticBlackLevel", bla);
                }
                activeFrameMetas.sort((a, b) -> Integer.compare(a.optInt("index"), b.optInt("index")));
                JSONArray framesArr = new JSONArray();
                for (JSONObject f : activeFrameMetas) framesArr.put(f);
                summary.put("frames", framesArr);
            } catch (Exception ignored) {}
        }

        try (FileOutputStream fos = new FileOutputStream(new File(outDir, "burst_meta.json"))) {
            fos.write(summary.toString(2).getBytes(StandardCharsets.UTF_8));
        } catch (Exception e) {
            Log.e(TAG, "Failed writing burst_meta.json", e);
        }

        String msg = String.format(Locale.US, "Saved %d/%d DNGs (%.1fs) -> %s",
                saved, expected, elapsedMs / 1000.0, outDir.getName());
        Log.i(TAG, "RAWBURST_DONE " + outDir.getAbsolutePath() + " saved=" + saved + "/" + expected
                + " failed=" + failed + " elapsedMs=" + elapsedMs);
        setStatus(msg);
        finishBurstUi();
    }

    private void finishBurstUi() {
        isCapturingBurst = false;
        final boolean hasMoreSweep;
        synchronized (burstLock) {
            if (!sweepName.isEmpty()) {
                sweepDoneSteps++;
            }
            hasMoreSweep = !sweepQueue.isEmpty();
            if (!hasMoreSweep && !sweepName.isEmpty()) {
                Log.i(TAG, "RAWBURST_SWEEP_DONE kind=" + sweepName + " total=" + sweepTotalSteps);
                final String msg = String.format(Locale.US, "%s sweep DONE (%d/%d bursts)!",
                        sweepName, sweepDoneSteps, sweepTotalSteps);
                sweepName = "";
                setStatus(msg);
            }
        }
        if (hasMoreSweep && bgHandler != null) {
            bgHandler.postDelayed(this::runNextSweepStep, 280);
            return;
        }
        runOnUiThread(() -> {
            captureBtn.setEnabled(true);
            captureBtn.setBackgroundColor(Color.parseColor("#C62828"));
            if (darkSweepBtn != null) darkSweepBtn.setEnabled(true);
            if (ptcSweepBtn != null) ptcSweepBtn.setEnabled(true);
            if (camToggleBtn != null) camToggleBtn.setEnabled(true);
            Toast.makeText(this, statusText.getText(), Toast.LENGTH_SHORT).show();
        });
    }

    private void updateHud(TotalCaptureResult res) {
        Long expNs = res.get(CaptureResult.SENSOR_EXPOSURE_TIME);
        Integer iso = res.get(CaptureResult.SENSOR_SENSITIVITY);
        Float fdist = res.get(CaptureResult.LENS_FOCUS_DISTANCE);
        Integer af = res.get(CaptureResult.CONTROL_AF_STATE);
        String expStr = expNs != null ? String.format(Locale.US, "1/%.0fs", 1e9 / Math.max(1L, expNs)) : "-";
        String text = String.format(Locale.US,
                "Cam%s | %.1fx | ISO %s | %s | Focus %.2fD | AF:%s | %s",
                currentCameraId, currentZoom,
                iso != null ? String.valueOf(iso) : "-",
                expStr,
                fdist != null ? fdist : 0f,
                afStateShort(af),
                rawSize != null ? rawSize.getWidth() + "x" + rawSize.getHeight() : "-");
        runOnUiThread(() -> hudText.setText(text));
    }

    private void setStatus(String s) {
        runOnUiThread(() -> statusText.setText(s));
    }

    private float clampZoom(float z) {
        Range<Float> r = characteristics != null
                ? characteristics.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE) : null;
        return r != null ? r.clamp(z) : z;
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
        Size best = sizes[0];
        int bestScore = Integer.MAX_VALUE;
        for (Size s : sizes) {
            if (Math.abs((float) s.getWidth() / s.getHeight() - 4f / 3f) > 0.05f) continue;
            int score = Math.abs(s.getWidth() - targetW) + Math.abs(s.getHeight() - targetH);
            if (score < bestScore) {
                bestScore = score;
                best = s;
            }
        }
        return best;
    }

    private static String cfaName(Integer cfa) {
        if (cfa == null) return "N/A";
        switch (cfa) {
            case 0: return "RGGB";
            case 1: return "GRBG";
            case 2: return "GBRG";
            case 3: return "BGGR";
            default: return "CODE_" + cfa;
        }
    }

    private static String afStateShort(Integer st) {
        if (st == null) return "-";
        switch (st) {
            case CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED:
            case CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED:
                return "LOCK";
            case CaptureResult.CONTROL_AF_STATE_PASSIVE_SCAN:
            case CaptureResult.CONTROL_AF_STATE_ACTIVE_SCAN:
                return "SCAN";
            default:
                return "S" + st;
        }
    }
}
