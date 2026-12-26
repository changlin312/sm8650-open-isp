package com.sm8650.openisp.ui;

import android.Manifest;
import android.app.Activity;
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
import android.graphics.Insets;
import android.graphics.Outline;
import android.graphics.drawable.GradientDrawable;
import android.hardware.SensorManager;
import android.hardware.camera2.TotalCaptureResult;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.provider.MediaStore;
import android.util.Log;
import android.view.GestureDetector;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.OrientationEventListener;
import android.view.ScaleGestureDetector;
import android.view.SurfaceView;
import android.view.View;
import android.view.ViewGroup;
import android.view.ViewOutlineProvider;
import android.view.WindowInsets;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.SeekBar;
import android.widget.TextView;
import android.widget.Toast;

import com.sm8650.openisp.camera.Camera2Controller;
import com.sm8650.openisp.camera.ExposureControlState;
import com.sm8650.openisp.pipeline.BurstJob;
import com.sm8650.openisp.pipeline.CaptureQueue;
import com.sm8650.openisp.settings.OpenIspSettings;

import java.io.InputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

public class MainActivity extends Activity {
    private static final String TAG = "OpenISP";
    private static final int REQ_CAMERA = 1001;
    private static final String PREFS_NAME = "openisp_prefs";
    private static final String PREF_SAVE_DNG = "save_dng";
    private static final String PREF_WB_MODE = "wb_mode";
    private static final String[] WB_MODE_LABELS = {"WB:自然", "WB:还原"};

    private static final String[] LENS_IDS = {
            Camera2Controller.CAM_UW,
            Camera2Controller.CAM_MAIN,
            Camera2Controller.CAM_FRONT
    };
    private static final String[] LENS_LABELS = {"0.7x 超广", "1.0x 主摄", "前置"};
    private static final float[] ZOOM_PRESETS_MAIN = {1.0f, 2.0f, 5.0f};
    private static final float[] ZOOM_PRESETS_OTHER = {1.0f, 1.5f, 2.0f};
    private static final int[] FRAME_OPTIONS = {0, 8, 6, 4};  // 0 = Auto (ISO-adaptive, min 4f)
    private static final float[] HDR_STOPS_OPTIONS = {2.3f, 2.8f, 1.8f, 0.0f};
    private static final String[] MODES = {"STANDARD", "FILM", "VIDEO"};

    private static final int DRAWER_NONE = 0;
    private static final int DRAWER_ISO = 1;
    private static final int DRAWER_SHUTTER = 2;
    private static final int DRAWER_EV = 3;

    private SharedPreferences prefs;

    // App & capture settings
    private float currentZoom = 1.0f;
    private int currentFrames = 0;  // 0 = Auto (ISO<=250: 4f, ISO<=800: 6f, ISO>800: 8f)
    private int frameOptionIdx = 0;
    private int hdrOptionIdx = 0;
    private float currentHdrHeadroom = HDR_STOPS_OPTIONS[0];
    private boolean fullAiAlpha = false;
    private boolean saveDng = false;
    private int wbMode = 0;         // 0=自然 (default), 1=还原 (AWB)
    private float wbStrength = 0.50f; // [0.00, 1.00], step 0.05
    private int exposurePolicy = 0; // 0=全局ROI (default), 1=旧基线 (A/B via intent)
    private boolean mfsr15xEnabled = true;
    private int jpegQuality = 92;
    private String currentMode = "STANDARD";
    private int modeIdx = 0;
    private boolean autoCapturePending = false;
    private boolean pendingSelfTest = false;

    // Runtime capabilities & live readout
    private String hwBadge = "Init";
    private String previewBadge = "...";
    private String activeCameraId = Camera2Controller.CAM_MAIN;
    private float minZoom = 1.0f;
    private float maxZoom = 8.0f;
    private int[] isoStops = ExposureControlState.ISO_STOPS;
    private long[] shutterStops = ExposureControlState.SHUTTER_STOPS_NS;
    private int liveIso = 100;
    private long liveExpNs = 10_000_000L;
    private float liveFocusDist = 0f;
    private boolean liveIszActive = false;

    private final ExposureControlState exposureState = new ExposureControlState();
    private int activeDrawer = DRAWER_NONE;
    private boolean suppressZoomSeek = false;
    private boolean suppressProSeek = false;
    private Uri lastPhotoUri = null;
    private Bitmap lastThumbBmp = null;

    // Components
    private Camera2Controller camera;
    private CaptureQueue captureQueue;
    private OrientationEventListener orientationListener;
    private int snappedDeviceOrientationDeg = 0;

    // UI views
    private SurfaceView surfaceView;
    private FocusReticleView focusReticle;
    private TextView hudText;
    private TextView statusText;

    private Button rawBtn;
    private Button hdrBtn;
    private Button wbBtn;
    private Button mfsrBtn;
    private Button settingsBtn;
    private boolean returningFromSettings = false;

    private final List<Button> lensButtons = new ArrayList<>();
    private final List<Button> zoomPresetButtons = new ArrayList<>();
    private TextView zoomReadout;
    private SeekBar zoomSeekBar;

    private LinearLayout proDrawer;
    private TextView proDrawerTitle;
    private TextView proDrawerValue;
    private SeekBar proSeekBar;
    private Button proUnlockBtn;

    private Button isoPill;
    private Button shutterPill;
    private Button evPill;
    private Button allAutoBtn;

    private ImageView thumbView;
    private Button shutterBtn;
    private TextView rawIndicatorBadge;

    private GestureDetector tapDetector;
    private ScaleGestureDetector scaleDetector;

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
        if (captureQueue != null) {
            captureQueue.setJpegQuality(jpegQuality);
        }
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        prefs = getSharedPreferences(PREFS_NAME, MODE_PRIVATE);
        loadSettingsFromPrefs();
        parseIntent(getIntent());
        applyWindowColorMode();
        buildUi();
        setupGestures();

        captureQueue = new CaptureQueue(this, queueListener);
        captureQueue.setJpegQuality(jpegQuality);
        camera = new Camera2Controller(this, surfaceView, cameraListener);
        camera.switchCamera(activeCameraId, currentZoom);
        camera.applyExposureState(exposureState);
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
        parseIntent(intent);
        applyWindowColorMode();
        refreshAllUi();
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

    private int dp(float v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    private GradientDrawable pillBg(int fillColor, int strokeColor, float radiusDp) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(fillColor);
        d.setCornerRadius(dp(radiusDp));
        if (strokeColor != 0) d.setStroke(dp(1f), strokeColor);
        return d;
    }

    private void buildUi() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.BLACK);
        root.setOnApplyWindowInsetsListener((v, insets) -> {
            Insets bars = insets.getInsets(WindowInsets.Type.systemBars());
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom);
            return insets;
        });

        // --- Top HUD ---
        hudText = new TextView(this);
        hudText.setTextColor(Color.parseColor("#ECEFF1"));
        hudText.setTextSize(11.5f);
        hudText.setPadding(dp(12), dp(6), dp(12), dp(4));
        hudText.setBackgroundColor(Color.parseColor("#0D0D0D"));
        hudText.setText("[...] | Init | 1.0x | ISO - | - | Q:0/2");
        root.addView(hudText, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        // --- Top Utility Strip: RAW | WB | 27M | HDR | Settings ---
        LinearLayout utilRow = new LinearLayout(this);
        utilRow.setOrientation(LinearLayout.HORIZONTAL);
        utilRow.setBackgroundColor(Color.parseColor("#0D0D0D"));
        utilRow.setPadding(dp(6), dp(2), dp(6), dp(6));

        rawBtn = makeChip("RAW:OFF", v -> {
            saveDng = !saveDng;
            OpenIspSettings.setSaveDng(this, saveDng);
            refreshAllUi();
        });
        wbBtn = makeChip(WB_MODE_LABELS[0], v -> {
            wbMode = (wbMode + 1) % WB_MODE_LABELS.length;
            OpenIspSettings.setWbMode(this, wbMode);
            refreshAllUi();
        });
        mfsrBtn = makeChip("27M", v -> {
            mfsr15xEnabled = !mfsr15xEnabled;
            OpenIspSettings.setMfsr15x(this, mfsr15xEnabled);
            refreshAllUi();
        });
        hdrBtn = makeChip("HDR:2.3", v -> {
            hdrOptionIdx = (hdrOptionIdx + 1) % HDR_STOPS_OPTIONS.length;
            currentHdrHeadroom = HDR_STOPS_OPTIONS[hdrOptionIdx];
            OpenIspSettings.setHdrHeadroom(this, currentHdrHeadroom);
            refreshAllUi();
        });
        settingsBtn = makeChip("⚙ 设置", v -> {
            returningFromSettings = true;
            startActivity(new Intent(this, SettingsActivity.class));
        });

        utilRow.addView(rawBtn, chipLp(1.0f, 32));
        utilRow.addView(wbBtn, chipLp(1.05f, 32));
        utilRow.addView(mfsrBtn, chipLp(0.75f, 32));
        utilRow.addView(hdrBtn, chipLp(1.0f, 32));
        utilRow.addView(settingsBtn, chipLp(0.95f, 32));
        root.addView(utilRow, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        // --- Viewfinder (stretch-fixed 4:3 SDR SurfaceView + FocusReticleView overlay) ---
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
        root.addView(vfWrap, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        // --- Bottom Control Deck ---
        LinearLayout deck = new LinearLayout(this);
        deck.setOrientation(LinearLayout.VERTICAL);
        deck.setBackgroundColor(Color.parseColor("#0D0D0D"));
        deck.setPadding(dp(8), dp(6), dp(8), dp(8));

        // Lens row: dedicated physical camera buttons (0.7x UW | 1.0x Main | Front)
        LinearLayout lensRow = new LinearLayout(this);
        lensRow.setOrientation(LinearLayout.HORIZONTAL);
        lensRow.setGravity(Gravity.CENTER_VERTICAL);
        lensRow.setPadding(0, 0, 0, dp(4));
        for (int i = 0; i < LENS_IDS.length; i++) {
            final String targetCam = LENS_IDS[i];
            Button b = makeChip(LENS_LABELS[i], v -> selectLensFromUi(targetCam));
            lensButtons.add(b);
            lensRow.addView(b, chipLp(1f, 32));
        }
        deck.addView(lensRow);

        // Zoom row (strictly within the active physical camera; never switches lenses)
        LinearLayout zoomPresetRow = new LinearLayout(this);
        zoomPresetRow.setOrientation(LinearLayout.HORIZONTAL);
        zoomPresetRow.setGravity(Gravity.CENTER_VERTICAL);
        for (int i = 0; i < 3; i++) {
            final int idx = i;
            Button b = makeChip("1.0x", v -> {
                float[] presets = activeZoomPresets();
                if (idx < presets.length) setZoomFromUi(presets[idx], true);
            });
            zoomPresetButtons.add(b);
            zoomPresetRow.addView(b, chipLp(1f, 30));
        }
        zoomReadout = new TextView(this);
        zoomReadout.setTextColor(Color.parseColor("#90CAF9"));
        zoomReadout.setTextSize(12f);
        zoomReadout.setGravity(Gravity.CENTER);
        zoomReadout.setPadding(dp(6), 0, dp(4), 0);
        zoomPresetRow.addView(zoomReadout, new LinearLayout.LayoutParams(dp(62), dp(32)));
        deck.addView(zoomPresetRow);

        zoomSeekBar = new SeekBar(this);
        zoomSeekBar.setMax(1000);
        zoomSeekBar.setPadding(dp(10), dp(4), dp(10), dp(4));
        zoomSeekBar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override
            public void onProgressChanged(SeekBar sb, int progress, boolean fromUser) {
                if (!fromUser || suppressZoomSeek) return;
                float z = progressToZoom(progress);
                setZoomFromUi(z, false);
            }
            @Override public void onStartTrackingTouch(SeekBar sb) {}
            @Override public void onStopTrackingTouch(SeekBar sb) {}
        });
        deck.addView(zoomSeekBar, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(28)));

        // Expandable Pro Slider Drawer (hidden by default)
        proDrawer = new LinearLayout(this);
        proDrawer.setOrientation(LinearLayout.VERTICAL);
        proDrawer.setBackground(pillBg(Color.parseColor("#1B1E23"), Color.parseColor("#37474F"), 10));
        proDrawer.setPadding(dp(10), dp(8), dp(10), dp(8));
        proDrawer.setVisibility(View.GONE);

        LinearLayout drawerHeader = new LinearLayout(this);
        drawerHeader.setOrientation(LinearLayout.HORIZONTAL);
        drawerHeader.setGravity(Gravity.CENTER_VERTICAL);

        proDrawerTitle = new TextView(this);
        proDrawerTitle.setTextColor(Color.parseColor("#FFCA28"));
        proDrawerTitle.setTextSize(12f);
        drawerHeader.addView(proDrawerTitle, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        proDrawerValue = new TextView(this);
        proDrawerValue.setTextColor(Color.WHITE);
        proDrawerValue.setTextSize(13f);
        proDrawerValue.setPadding(dp(8), 0, dp(8), 0);
        drawerHeader.addView(proDrawerValue, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        proUnlockBtn = makeChip("解锁回AUTO", v -> unlockActiveDrawerParam());
        drawerHeader.addView(proUnlockBtn, new LinearLayout.LayoutParams(dp(92), dp(30)));

        Button closeDrawerBtn = makeChip("收起", v -> {
            activeDrawer = DRAWER_NONE;
            refreshProUi();
        });
        LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(dp(50), dp(30));
        clp.setMargins(dp(4), 0, 0, 0);
        drawerHeader.addView(closeDrawerBtn, clp);
        proDrawer.addView(drawerHeader);

        proSeekBar = new SeekBar(this);
        proSeekBar.setPadding(dp(6), dp(8), dp(6), dp(4));
        proSeekBar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override
            public void onProgressChanged(SeekBar sb, int progress, boolean fromUser) {
                if (!fromUser || suppressProSeek) return;
                onProSliderChanged(progress);
            }
            @Override public void onStartTrackingTouch(SeekBar sb) {}
            @Override public void onStopTrackingTouch(SeekBar sb) {}
        });
        proDrawer.addView(proSeekBar, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(32)));

        LinearLayout.LayoutParams drawerLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        drawerLp.setMargins(0, dp(4), 0, dp(4));
        deck.addView(proDrawer, drawerLp);

        // Pro Bar: ISO | S | EV | ALL AUTO
        LinearLayout proRow = new LinearLayout(this);
        proRow.setOrientation(LinearLayout.HORIZONTAL);
        proRow.setPadding(0, dp(2), 0, dp(4));

        isoPill = makeChip("ISO A", v -> toggleDrawer(DRAWER_ISO));
        isoPill.setOnLongClickListener(v -> {
            if (exposureState.isoLocked) {
                exposureState.isoLocked = false;
                if (camera != null) camera.applyExposureState(exposureState);
                refreshProUi();
                Toast.makeText(this, "ISO 已恢复自动", Toast.LENGTH_SHORT).show();
            }
            return true;
        });

        shutterPill = makeChip("S A", v -> toggleDrawer(DRAWER_SHUTTER));
        shutterPill.setOnLongClickListener(v -> {
            if (exposureState.shutterLocked) {
                exposureState.shutterLocked = false;
                if (camera != null) camera.applyExposureState(exposureState);
                refreshProUi();
                Toast.makeText(this, "快门已恢复自动", Toast.LENGTH_SHORT).show();
            }
            return true;
        });

        evPill = makeChip("EV 0.0", v -> toggleDrawer(DRAWER_EV));
        evPill.setOnLongClickListener(v -> {
            if (exposureState.evLocked) {
                exposureState.evLocked = false;
                exposureState.manualEv = 0.0f;
                if (camera != null) camera.applyExposureState(exposureState);
                refreshProUi();
                Toast.makeText(this, "EV 已恢复自动", Toast.LENGTH_SHORT).show();
            }
            return true;
        });

        allAutoBtn = makeChip("全部AUTO", v -> {
            exposureState.resetAll();
            activeDrawer = DRAWER_NONE;
            if (camera != null) camera.applyExposureState(exposureState);
            refreshProUi();
        });

        proRow.addView(isoPill, chipLp(1.05f, 36));
        proRow.addView(shutterPill, chipLp(1.1f, 36));
        proRow.addView(evPill, chipLp(0.95f, 36));
        proRow.addView(allAutoBtn, chipLp(0.95f, 36));
        deck.addView(proRow);

        // --- Bottom Shutter Row: Thumbnail (left) | Circular Shutter (center) | RAW Badge (right) ---
        LinearLayout shutterRow = new LinearLayout(this);
        shutterRow.setOrientation(LinearLayout.HORIZONTAL);
        shutterRow.setGravity(Gravity.CENTER_VERTICAL);
        shutterRow.setPadding(dp(14), dp(8), dp(14), dp(4));

        thumbView = new ImageView(this);
        thumbView.setScaleType(ImageView.ScaleType.CENTER_CROP);
        thumbView.setBackground(pillBg(Color.parseColor("#1E1E1E"), Color.parseColor("#546E7A"), 12));
        thumbView.setClipToOutline(true);
        thumbView.setOutlineProvider(new ViewOutlineProvider() {
            @Override
            public void getOutline(View view, Outline outline) {
                outline.setRoundRect(0, 0, view.getWidth(), view.getHeight(), dp(12));
            }
        });
        thumbView.setOnClickListener(v -> openLastPhotoInGallery());
        shutterRow.addView(thumbView, new LinearLayout.LayoutParams(dp(56), dp(56)));

        FrameLayout centerWrap = new FrameLayout(this);
        shutterBtn = new Button(this);
        shutterBtn.setText("");
        shutterBtn.setBackground(makeShutterDrawable(true));
        shutterBtn.setOnClickListener(v -> triggerShot());
        centerWrap.addView(shutterBtn, new FrameLayout.LayoutParams(dp(72), dp(72), Gravity.CENTER));
        shutterRow.addView(centerWrap, new LinearLayout.LayoutParams(0, dp(76), 1f));

        rawIndicatorBadge = new TextView(this);
        rawIndicatorBadge.setGravity(Gravity.CENTER);
        rawIndicatorBadge.setTextSize(10.5f);
        rawIndicatorBadge.setTextColor(Color.parseColor("#B0BEC5"));
        rawIndicatorBadge.setBackground(pillBg(Color.parseColor("#1E1E1E"), Color.parseColor("#37474F"), 12));
        rawIndicatorBadge.setOnClickListener(v -> {
            saveDng = !saveDng;
            OpenIspSettings.setSaveDng(this, saveDng);
            refreshAllUi();
        });
        shutterRow.addView(rawIndicatorBadge, new LinearLayout.LayoutParams(dp(56), dp(56)));

        deck.addView(shutterRow);

        statusText = new TextView(this);
        statusText.setTextColor(Color.parseColor("#90A4AE"));
        statusText.setTextSize(10.5f);
        statusText.setGravity(Gravity.CENTER);
        statusText.setPadding(dp(6), dp(2), dp(6), 0);
        statusText.setText("Initializing OpenCL + QNN HTP v75 ION...");
        deck.addView(statusText, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        root.addView(deck, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        setContentView(root);
        refreshAllUi();
    }

    private GradientDrawable makeShutterDrawable(boolean enabled) {
        GradientDrawable d = new GradientDrawable();
        d.setShape(GradientDrawable.OVAL);
        d.setColor(enabled ? Color.WHITE : Color.parseColor("#616161"));
        d.setStroke(dp(3), enabled ? Color.parseColor("#CFD8DC") : Color.parseColor("#424242"));
        return d;
    }

    private void setupGestures() {
        tapDetector = new GestureDetector(this, new GestureDetector.SimpleOnGestureListener() {
            @Override
            public boolean onSingleTapUp(MotionEvent e) {
                if (camera != null && surfaceView != null) {
                    int svL = surfaceView.getLeft();
                    int svT = surfaceView.getTop();
                    int svW = surfaceView.getWidth();
                    int svH = surfaceView.getHeight();
                    if (svW > 0 && svH > 0) {
                        float rx = Math.max(svL, Math.min(svL + svW, e.getX()));
                        float ry = Math.max(svT, Math.min(svT + svH, e.getY()));
                        focusReticle.showAt(rx, ry);
                        camera.triggerTapToFocus(rx - svL, ry - svT, svW, svH);
                    }
                }
                return true;
            }
        });
        scaleDetector = new ScaleGestureDetector(this, new ScaleGestureDetector.SimpleOnScaleGestureListener() {
            @Override
            public boolean onScale(ScaleGestureDetector d) {
                float next = currentZoom * d.getScaleFactor();
                setZoomFromUi(next, true);
                return true;
            }
        });
    }

    private float[] activeZoomPresets() {
        return Camera2Controller.CAM_MAIN.equals(activeCameraId)
                ? ZOOM_PRESETS_MAIN : ZOOM_PRESETS_OTHER;
    }

    private void selectLensFromUi(String targetCameraId) {
        if (camera != null && camera.isCapturingBurst()) return;
        if (targetCameraId.equals(activeCameraId)) return;
        activeCameraId = targetCameraId;
        currentZoom = 1.0f;
        liveIszActive = false;
        if (camera != null) camera.switchCamera(targetCameraId, 1.0f);
        refreshZoomUi(true);
        updateShutterState();
        updateHudLine();
    }

    private void setZoomFromUi(float z, boolean syncSeek) {
        currentZoom = Math.max(minZoom, Math.min(maxZoom, z));
        if (camera != null) camera.setZoom(currentZoom);
        refreshZoomUi(syncSeek);
        updateHudLine();
    }

    private float progressToZoom(int progress) {
        double t = Math.max(0.0, Math.min(1.0, progress / 1000.0));
        double ratio = Math.max(1.01, maxZoom / Math.max(0.1, minZoom));
        return (float) (minZoom * Math.pow(ratio, t));
    }

    private int zoomToProgress(float z) {
        double ratio = Math.max(1.01, maxZoom / Math.max(0.1, minZoom));
        double t = Math.log(Math.max(minZoom, z) / Math.max(0.1, minZoom)) / Math.log(ratio);
        return (int) Math.round(Math.max(0.0, Math.min(1.0, t)) * 1000.0);
    }

    private void toggleDrawer(int drawer) {
        activeDrawer = (activeDrawer == drawer) ? DRAWER_NONE : drawer;
        refreshProUi();
    }

    private void unlockActiveDrawerParam() {
        if (activeDrawer == DRAWER_ISO) {
            exposureState.isoLocked = false;
        } else if (activeDrawer == DRAWER_SHUTTER) {
            exposureState.shutterLocked = false;
        } else if (activeDrawer == DRAWER_EV) {
            exposureState.evLocked = false;
            exposureState.manualEv = 0.0f;
        }
        if (camera != null) camera.applyExposureState(exposureState);
        refreshProUi();
    }

    private void onProSliderChanged(int progress) {
        if (activeDrawer == DRAWER_ISO) {
            int idx = Math.max(0, Math.min(isoStops.length - 1, progress));
            exposureState.isoLocked = true;
            exposureState.manualIso = isoStops[idx];
        } else if (activeDrawer == DRAWER_SHUTTER) {
            int idx = Math.max(0, Math.min(shutterStops.length - 1, progress));
            exposureState.shutterLocked = true;
            exposureState.manualExpNs = shutterStops[idx];
        } else if (activeDrawer == DRAWER_EV) {
            int idx = Math.max(0, Math.min(ExposureControlState.EV_STOPS.length - 1, progress));
            exposureState.evLocked = true;
            exposureState.manualEv = ExposureControlState.EV_STOPS[idx];
        }
        if (camera != null) camera.applyExposureState(exposureState);
        refreshProUi();
    }

    private LinearLayout.LayoutParams chipLp(float weight, int heightDp) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, dp(heightDp), weight);
        lp.setMargins(dp(2.5f), 0, dp(2.5f), 0);
        return lp;
    }

    private Button makeChip(String text, View.OnClickListener l) {
        Button b = new Button(this);
        b.setText(text);
        b.setAllCaps(false);
        b.setTextSize(10.5f);
        b.setTextColor(Color.WHITE);
        b.setPadding(dp(2), 0, dp(2), 0);
        b.setBackground(pillBg(Color.parseColor("#212121"), Color.parseColor("#37474F"), 8));
        b.setOnClickListener(l);
        return b;
    }

    private void refreshAllUi() {
        rawBtn.setText(saveDng ? "RAW:ON" : "RAW:OFF");
        rawBtn.setBackground(pillBg(
                saveDng ? Color.parseColor("#2E7D32") : Color.parseColor("#212121"),
                saveDng ? Color.parseColor("#66BB6A") : Color.parseColor("#37474F"), 8));
        rawIndicatorBadge.setText(saveDng
                ? ("Q" + jpegQuality + "\n+DNG")
                : ("Q" + jpegQuality + "\nJPEG"));
        rawIndicatorBadge.setTextColor(saveDng ? Color.parseColor("#A5D6A7") : Color.parseColor("#90A4AE"));

        hdrBtn.setText(currentHdrHeadroom > 0.01f
                ? String.format(Locale.US, "HDR:%.1f", currentHdrHeadroom)
                : "SDR:0.0");
        hdrBtn.setBackground(pillBg(
                currentHdrHeadroom > 0.01f ? Color.parseColor("#E65100") : Color.parseColor("#212121"),
                currentHdrHeadroom > 0.01f ? Color.parseColor("#FFB74D") : Color.parseColor("#37474F"), 8));

        if (wbBtn != null) {
            int wm = (wbMode == 1) ? 1 : 0;
            wbBtn.setText(WB_MODE_LABELS[wm]);
            int bg = (wm == 0) ? Color.parseColor("#BF360C") : Color.parseColor("#263238");
            int stroke = (wm == 0) ? Color.parseColor("#FFAB91") : Color.parseColor("#78909C");
            wbBtn.setBackground(pillBg(bg, stroke, 8));
        }

        if (settingsBtn != null) {
            settingsBtn.setBackground(pillBg(Color.parseColor("#1E2025"), Color.parseColor("#546E7A"), 8));
            settingsBtn.setTextColor(Color.parseColor("#ECEFF1"));
        }

        refreshZoomUi(true);
        refreshProUi();
        updateShutterState();
        updateHudLine();
    }

    private boolean isMfsr15xEffective() {
        return mfsr15xEnabled
                && Camera2Controller.CAM_MAIN.equals(activeCameraId)
                && currentZoom < 1.99f;
    }

    private void refreshZoomUi(boolean syncSeek) {
        if (mfsrBtn != null) {
            boolean eff27m = isMfsr15xEffective();
            mfsrBtn.setText(eff27m ? "27M" : "12M");
            mfsrBtn.setBackground(pillBg(
                    eff27m ? Color.parseColor("#00838F") : Color.parseColor("#212121"),
                    eff27m ? Color.parseColor("#4DD0E1")
                           : (mfsr15xEnabled ? Color.parseColor("#26A69A") : Color.parseColor("#37474F")),
                    8));
        }
        for (int i = 0; i < LENS_IDS.length && i < lensButtons.size(); i++) {
            boolean sel = LENS_IDS[i].equals(activeCameraId);
            lensButtons.get(i).setBackground(pillBg(
                    sel ? Color.parseColor("#E65100") : Color.parseColor("#1E1E1E"),
                    sel ? Color.parseColor("#FFB74D") : Color.parseColor("#37474F"), 8));
        }
        float[] presets = activeZoomPresets();
        boolean isMain = Camera2Controller.CAM_MAIN.equals(activeCameraId);
        for (int i = 0; i < zoomPresetButtons.size() && i < presets.length; i++) {
            float z = presets[i];
            String label = (isMain && Math.abs(z - 2.0f) < 0.05f)
                    ? "2.0x ISZ" : String.format(Locale.US, "%.1fx", z);
            Button b = zoomPresetButtons.get(i);
            b.setText(label);
            boolean sel = Math.abs(currentZoom - z) < 0.08f;
            b.setBackground(pillBg(
                    sel ? Color.parseColor("#1976D2") : Color.parseColor("#1E1E1E"),
                    sel ? Color.parseColor("#90CAF9") : Color.parseColor("#37474F"), 8));
        }
        String tag = (isMain && liveIszActive && currentZoom >= 1.95f) ? "★" : "";
        zoomReadout.setText(String.format(Locale.US, "%.1fx%s", currentZoom, tag));
        if (syncSeek && zoomSeekBar != null) {
            suppressZoomSeek = true;
            zoomSeekBar.setProgress(zoomToProgress(currentZoom));
            suppressZoomSeek = false;
        }
    }

    private void refreshProUi() {
        int isoVal = exposureState.isoLocked ? exposureState.manualIso : liveIso;
        long expVal = exposureState.shutterLocked ? exposureState.manualExpNs : liveExpNs;
        float evVal = exposureState.evLocked ? exposureState.manualEv : 0.0f;

        isoPill.setText(exposureState.isoLocked
                ? ("ISO " + isoVal + " \uD83D\uDD12")
                : ("ISO A(" + isoVal + ")"));
        styleProPill(isoPill, exposureState.isoLocked, activeDrawer == DRAWER_ISO);

        shutterPill.setText(exposureState.shutterLocked
                ? ("S " + ExposureControlState.formatShutter(expVal) + " \uD83D\uDD12")
                : ("S A(" + ExposureControlState.formatShutter(expVal) + ")"));
        styleProPill(shutterPill, exposureState.shutterLocked, activeDrawer == DRAWER_SHUTTER);

        evPill.setText(exposureState.evLocked
                ? ("EV " + ExposureControlState.formatEv(evVal) + " \uD83D\uDD12")
                : "EV 0.0");
        styleProPill(evPill, exposureState.evLocked, activeDrawer == DRAWER_EV);

        boolean anyLock = exposureState.hasAnyLock();
        allAutoBtn.setEnabled(anyLock);
        allAutoBtn.setBackground(pillBg(
                anyLock ? Color.parseColor("#B71C1C") : Color.parseColor("#181818"),
                anyLock ? Color.parseColor("#EF9A9A") : Color.parseColor("#2E2E2E"), 8));
        allAutoBtn.setTextColor(anyLock ? Color.WHITE : Color.parseColor("#616161"));

        if (activeDrawer == DRAWER_NONE) {
            proDrawer.setVisibility(View.GONE);
            return;
        }
        proDrawer.setVisibility(View.VISIBLE);
        suppressProSeek = true;
        if (activeDrawer == DRAWER_ISO) {
            proDrawerTitle.setText(exposureState.isoLocked ? "ISO [手动锁定]" : "ISO [自动]");
            proDrawerValue.setText(String.valueOf(isoVal));
            proSeekBar.setMax(Math.max(1, isoStops.length - 1));
            proSeekBar.setProgress(nearestInIntArray(isoStops, isoVal));
            proUnlockBtn.setEnabled(exposureState.isoLocked);
            proUnlockBtn.setAlpha(exposureState.isoLocked ? 1f : 0.4f);
        } else if (activeDrawer == DRAWER_SHUTTER) {
            proDrawerTitle.setText(exposureState.shutterLocked ? "快门速度 [手动锁定]" : "快门速度 [自动]");
            proDrawerValue.setText(ExposureControlState.formatShutter(expVal));
            proSeekBar.setMax(Math.max(1, shutterStops.length - 1));
            proSeekBar.setProgress(nearestInLongArray(shutterStops, expVal));
            proUnlockBtn.setEnabled(exposureState.shutterLocked);
            proUnlockBtn.setAlpha(exposureState.shutterLocked ? 1f : 0.4f);
        } else if (activeDrawer == DRAWER_EV) {
            proDrawerTitle.setText(exposureState.evLocked ? "EV 补偿 [手动锁定]" : "EV 补偿 [自动]");
            proDrawerValue.setText(ExposureControlState.formatEv(evVal) + " EV");
            proSeekBar.setMax(ExposureControlState.EV_STOPS.length - 1);
            proSeekBar.setProgress(ExposureControlState.nearestEvIndex(evVal));
            proUnlockBtn.setEnabled(exposureState.evLocked);
            proUnlockBtn.setAlpha(exposureState.evLocked ? 1f : 0.4f);
        }
        suppressProSeek = false;
    }

    private void styleProPill(Button b, boolean locked, boolean drawerOpen) {
        int bg = locked ? Color.parseColor("#E65100") : Color.parseColor("#1E1E1E");
        int stroke = drawerOpen ? Color.parseColor("#FFCA28")
                : (locked ? Color.parseColor("#FFB74D") : Color.parseColor("#37474F"));
        b.setBackground(pillBg(bg, stroke, 8));
        b.setTextColor(locked ? Color.WHITE : Color.parseColor("#CFD8DC"));
    }

    private static int nearestInIntArray(int[] arr, int val) {
        int best = 0;
        double diff = Double.MAX_VALUE;
        double lt = Math.log(Math.max(1, val));
        for (int i = 0; i < arr.length; i++) {
            double d = Math.abs(Math.log(Math.max(1, arr[i])) - lt);
            if (d < diff) { diff = d; best = i; }
        }
        return best;
    }

    private static int nearestInLongArray(long[] arr, long val) {
        int best = 0;
        double diff = Double.MAX_VALUE;
        double lt = Math.log(Math.max(1L, val));
        for (int i = 0; i < arr.length; i++) {
            double d = Math.abs(Math.log(Math.max(1L, arr[i])) - lt);
            if (d < diff) { diff = d; best = i; }
        }
        return best;
    }

    private void updateHudLine() {
        if (hudText == null) return;
        int q = captureQueue != null ? captureQueue.getInFlight() : 0;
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
        hudText.setText(line);
    }

    private void updateShutterState() {
        if (shutterBtn == null) return;
        boolean ready = captureQueue != null && captureQueue.canAccept()
                && camera != null && !camera.isCapturingBurst() && !camera.isSwitchingCamera();
        shutterBtn.setEnabled(ready);
        shutterBtn.setBackground(makeShutterDrawable(ready));
    }

    private int resolveBurstFrames() {
        if (currentFrames > 0) return currentFrames;
        int iso = exposureState.isoLocked ? exposureState.manualIso : liveIso;
        // P1: 0.7x UW extreme low-light adaptive 10-12 frames (safe under rawReader maxImages=14 & pool=16)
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
            updateShutterState();
        }
    }

    private void openLastPhotoInGallery() {
        if (lastPhotoUri == null) {
            Toast.makeText(this, "暂无成片", Toast.LENGTH_SHORT).show();
            return;
        }
        try {
            Intent view = new Intent(Intent.ACTION_VIEW);
            view.setDataAndType(lastPhotoUri, "image/jpeg");
            view.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            startActivity(view);
        } catch (Exception e) {
            Log.w(TAG, "Open gallery failed: " + e.getMessage());
            Toast.makeText(this, "无法打开系统相册", Toast.LENGTH_SHORT).show();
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
        if (thumbView == null || bmp == null) return;
        Bitmap old = lastThumbBmp;
        lastThumbBmp = bmp;
        thumbView.setImageBitmap(bmp);
        if (old != null && old != bmp && !old.isRecycled()) {
            old.recycle();
        }
    }

    private final CaptureQueue.Listener queueListener = new CaptureQueue.Listener() {
        @Override
        public void onEngineReady(String selfTestReport) {
            hwBadge = selfTestReport.contains("SELF_TEST=PASS") ? "Adreno750+HTP75" : "Engine WARN";
            runOnUiThread(() -> {
                setStatus("Ready (" + hwBadge + ") -> DCIM/SM8650OpenISP/");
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
                Toast.makeText(MainActivity.this, summary, Toast.LENGTH_SHORT).show();
            });
        }

        @Override
        public void onShotFailed(String error) {
            runOnUiThread(() -> setStatus("Shot failed: " + error));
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
                refreshZoomUi(true);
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
                refreshZoomUi(false);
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
            runOnUiThread(() -> {
                setStatus("Processing " + job.frameBuffers.length + "f in background...");
                updateShutterState();
            });
        }

        @Override
        public void onBurstCaptureFailed(String reason) {
            runOnUiThread(() -> {
                setStatus(reason);
                updateShutterState();
            });
        }
    };

    private int minIso = 100;

    private void setStatus(String s) {
        runOnUiThread(() -> {
            if (statusText != null) statusText.setText(s);
        });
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
        if (camera != null) camera.start();
    }

    @Override
    protected void onPause() {
        if (orientationListener != null) orientationListener.disable();
        if (camera != null) camera.stop();
        super.onPause();
    }

    @Override
    protected void onDestroy() {
        if (captureQueue != null) captureQueue.shutdown();
        if (lastThumbBmp != null && !lastThumbBmp.isRecycled()) {
            lastThumbBmp.recycle();
            lastThumbBmp = null;
        }
        super.onDestroy();
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        if (requestCode == REQ_CAMERA && grantResults.length > 0
                && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
            if (camera != null) camera.start();
        } else {
            setStatus("CAMERA permission denied");
        }
    }
}
