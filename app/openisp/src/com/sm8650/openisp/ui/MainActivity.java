package com.sm8650.openisp.ui;

import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.Insets;
import android.hardware.camera2.TotalCaptureResult;
import android.os.Bundle;
import android.util.Log;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.TextureView;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowInsets;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import com.sm8650.openisp.camera.Camera2Controller;
import com.sm8650.openisp.pipeline.BurstJob;
import com.sm8650.openisp.pipeline.CaptureQueue;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

public class MainActivity extends Activity {
    private static final String TAG = "OpenISP";
    private static final int REQ_CAMERA = 1001;

    private static final float[] ZOOM_OPTIONS = {1.0f, 2.1f};
    private static final int[] FRAME_OPTIONS = {6, 8};
    private static final float[] EV_OPTIONS = {-1.0f, -0.5f, 0.0f};
    private static final float[] HDR_STOPS_OPTIONS = {1.8f, 2.0f, 1.5f, 0.0f};
    private static final String[] MODES = {"STANDARD", "FILM", "VIDEO"};

    private float currentZoom = 1.0f;
    private int currentFrames = 8;
    private float currentEvBias = 0.0f;
    private int hdrOptionIdx = 0;
    private float currentHdrHeadroom = HDR_STOPS_OPTIONS[0];
    private boolean fullAiAlpha = false;
    private boolean saveDng = true;
    private String currentMode = "STANDARD";
    private boolean autoCapturePending = false;
    private boolean pendingSelfTest = false;
    private String hwBadge = "Init...";

    private Camera2Controller camera;
    private CaptureQueue captureQueue;

    private TextureView textureView;
    private TextView hudText;
    private TextView statusText;
    private Button shutterBtn;
    private final List<Button> zoomButtons = new ArrayList<>();
    private final List<Button> frameButtons = new ArrayList<>();
    private final List<Button> evButtons = new ArrayList<>();
    private final List<Button> modeButtons = new ArrayList<>();
    private Button alphaBtn;
    private Button dngBtn;
    private Button hdrBtn;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        parseIntent(getIntent());
        buildUi();

        captureQueue = new CaptureQueue(this, queueListener);
        camera = new Camera2Controller(this, textureView, cameraListener);
        camera.setZoom(currentZoom);
        captureQueue.initAsync(pendingSelfTest);
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        parseIntent(intent);
        refreshButtons();
        if (camera != null) {
            camera.setZoom(currentZoom);
            if (autoCapturePending) {
                if (captureQueue.isEngineReady()) {
                    camera.setWantAutoCapture(true);
                }
            }
        }
        if (pendingSelfTest && captureQueue != null) {
            pendingSelfTest = false;
            captureQueue.initAsync(true);
        }
    }

    private void parseIntent(Intent intent) {
        if (intent == null) return;
        if (intent.getBooleanExtra("self_test", false)) pendingSelfTest = true;
        if (intent.hasExtra("zoom")) currentZoom = intent.getFloatExtra("zoom", currentZoom);
        if (intent.hasExtra("frames")) currentFrames = Math.max(2, Math.min(12, intent.getIntExtra("frames", currentFrames)));
        if (intent.hasExtra("ev")) currentEvBias = intent.getFloatExtra("ev", currentEvBias);
        if (intent.hasExtra("hdr_headroom")) {
            currentHdrHeadroom = Math.max(0.0f, Math.min(3.0f, intent.getFloatExtra("hdr_headroom", currentHdrHeadroom)));
            for (int i = 0; i < HDR_STOPS_OPTIONS.length; i++) {
                if (Math.abs(HDR_STOPS_OPTIONS[i] - currentHdrHeadroom) < 0.05f) {
                    hdrOptionIdx = i;
                    break;
                }
            }
        }
        if (intent.hasExtra("save_dng")) saveDng = intent.getBooleanExtra("save_dng", saveDng);
        if (intent.hasExtra("full_ai")) fullAiAlpha = intent.getBooleanExtra("full_ai", fullAiAlpha);
        if (intent.getBooleanExtra("auto_capture", false)) {
            autoCapturePending = true;
        }
    }

    private void buildUi() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.BLACK);
        // Fix targetSdkVersion=35 edge-to-edge overlap with status/nav bars
        root.setOnApplyWindowInsetsListener((v, insets) -> {
            Insets bars = insets.getInsets(WindowInsets.Type.systemBars());
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom);
            return insets;
        });

        hudText = new TextView(this);
        hudText.setTextColor(Color.WHITE);
        hudText.setTextSize(12.5f);
        hudText.setPadding(24, 16, 24, 14);
        hudText.setBackgroundColor(Color.parseColor("#111111"));
        hudText.setText("SM8650 OpenISP | Initializing...");
        root.addView(hudText, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        FrameLayout vfWrap = new FrameLayout(this);
        textureView = new TextureView(this);
        vfWrap.addView(textureView, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT, Gravity.CENTER));
        textureView.setOnTouchListener((v, e) -> {
            if (e.getAction() == MotionEvent.ACTION_UP && camera != null) {
                camera.triggerTapToFocus(e.getX(), e.getY(), v.getWidth(), v.getHeight());
            }
            return true;
        });
        root.addView(vfWrap, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        LinearLayout panel = new LinearLayout(this);
        panel.setOrientation(LinearLayout.VERTICAL);
        panel.setBackgroundColor(Color.parseColor("#111111"));
        panel.setPadding(16, 10, 16, 20);

        // Parameter row 1: Zoom | Frames | DNG | Alpha
        LinearLayout row1 = makeRow();
        for (float z : ZOOM_OPTIONS) {
            final float zf = z;
            Button b = makeChip(String.format(Locale.US, "%.1fx", z), v -> {
                currentZoom = zf;
                refreshButtons();
                if (camera != null) camera.setZoom(zf);
            });
            zoomButtons.add(b);
            row1.addView(b, chipLp(1f));
        }
        for (int f : FRAME_OPTIONS) {
            final int ff = f;
            Button b = makeChip(ff + "f", v -> {
                currentFrames = ff;
                refreshButtons();
            });
            frameButtons.add(b);
            row1.addView(b, chipLp(0.8f));
        }
        dngBtn = makeChip("DNG", v -> {
            saveDng = !saveDng;
            refreshButtons();
        });
        row1.addView(dngBtn, chipLp(1.0f));
        alphaBtn = makeChip("α:Adap", v -> {
            fullAiAlpha = !fullAiAlpha;
            refreshButtons();
        });
        row1.addView(alphaBtn, chipLp(1.2f));
        panel.addView(row1);

        // Parameter row 2: EV bias + HDR headroom toggle
        LinearLayout rowEv = makeRow();
        for (float ev : EV_OPTIONS) {
            final float evf = ev;
            Button b = makeChip(String.format(Locale.US, "EV%+.1f", ev), v -> {
                currentEvBias = evf;
                refreshButtons();
            });
            evButtons.add(b);
            rowEv.addView(b, chipLp(1f));
        }
        hdrBtn = makeChip("HDR:1.8", v -> {
            hdrOptionIdx = (hdrOptionIdx + 1) % HDR_STOPS_OPTIONS.length;
            currentHdrHeadroom = HDR_STOPS_OPTIONS[hdrOptionIdx];
            refreshButtons();
        });
        rowEv.addView(hdrBtn, chipLp(1.1f));
        panel.addView(rowEv);

        // Mode bar: STANDARD | FILM | VIDEO
        LinearLayout rowMode = makeRow();
        for (String m : MODES) {
            final String mf = m;
            Button b = makeChip(m, v -> {
                if ("STANDARD".equals(mf)) {
                    currentMode = mf;
                    refreshButtons();
                } else if ("FILM".equals(mf)) {
                    Toast.makeText(this, "Phase 3C: SpectraLab Film Mode", Toast.LENGTH_SHORT).show();
                } else {
                    Toast.makeText(this, "Phase 3D: Basic Video", Toast.LENGTH_SHORT).show();
                }
            });
            modeButtons.add(b);
            rowMode.addView(b, chipLp(1f));
        }
        panel.addView(rowMode);

        // Shutter button
        shutterBtn = new Button(this);
        shutterBtn.setText("SHUTTER");
        shutterBtn.setTextColor(Color.BLACK);
        shutterBtn.setBackgroundColor(Color.WHITE);
        shutterBtn.setTextSize(16f);
        LinearLayout.LayoutParams slp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 132);
        slp.setMargins(8, 10, 8, 8);
        shutterBtn.setOnClickListener(v -> triggerShot());
        panel.addView(shutterBtn, slp);

        statusText = new TextView(this);
        statusText.setTextColor(Color.parseColor("#B0BEC5"));
        statusText.setTextSize(11.5f);
        statusText.setPadding(8, 2, 8, 0);
        statusText.setText("Initializing OpenCL + QNN HTP v75 ION...");
        panel.addView(statusText);

        root.addView(panel, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        setContentView(root);
        refreshButtons();
    }

    private LinearLayout makeRow() {
        LinearLayout r = new LinearLayout(this);
        r.setOrientation(LinearLayout.HORIZONTAL);
        r.setPadding(0, 4, 0, 4);
        return r;
    }

    private LinearLayout.LayoutParams chipLp(float weight) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, 84, weight);
        lp.setMargins(4, 0, 4, 0);
        return lp;
    }

    private Button makeChip(String text, View.OnClickListener l) {
        Button b = new Button(this);
        b.setText(text);
        b.setAllCaps(false);
        b.setTextSize(11.5f);
        b.setTextColor(Color.WHITE);
        b.setPadding(2, 0, 2, 0);
        b.setOnClickListener(l);
        return b;
    }

    private void refreshButtons() {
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
        dngBtn.setText(saveDng ? "DNG:ON" : "DNG:OFF");
        dngBtn.setBackgroundColor(saveDng ? Color.parseColor("#2E7D32") : Color.parseColor("#2A2A2A"));
        hdrBtn.setText(currentHdrHeadroom > 0.01f
                ? String.format(Locale.US, "HDR:%.1f", currentHdrHeadroom)
                : "SDR:0.0");
        hdrBtn.setBackgroundColor(currentHdrHeadroom > 0.01f
                ? Color.parseColor("#E65100")
                : Color.parseColor("#2A2A2A"));
        alphaBtn.setText(fullAiAlpha ? "α:Full" : "α:0.85");
        alphaBtn.setBackgroundColor(fullAiAlpha ? Color.parseColor("#6A1B9A") : Color.parseColor("#00695C"));
        for (int i = 0; i < MODES.length; i++) {
            boolean sel = currentMode.equals(MODES[i]);
            modeButtons.get(i).setBackgroundColor(sel ? Color.parseColor("#F57C00") : Color.parseColor("#222222"));
        }
        updateShutterState();
    }

    private void updateShutterState() {
        if (shutterBtn == null) return;
        boolean ready = captureQueue != null && captureQueue.canAccept()
                && camera != null && !camera.isCapturingBurst();
        shutterBtn.setEnabled(ready);
        shutterBtn.setBackgroundColor(ready ? Color.WHITE : Color.parseColor("#616161"));
    }

    private void triggerShot() {
        if (captureQueue == null || !captureQueue.canAccept()) {
            setStatus("Busy (Q:" + (captureQueue != null ? captureQueue.getInFlight() : 0) + "/" + CaptureQueue.MAX_IN_FLIGHT + ")");
            return;
        }
        float aSh = fullAiAlpha ? 1.0f : 0.85f;
        float aHi = fullAiAlpha ? 1.0f : 0.15f;
        if (camera.triggerBurstCapture(currentFrames, currentEvBias, aSh, aHi, currentHdrHeadroom, saveDng)) {
            updateShutterState();
        }
    }

    private final CaptureQueue.Listener queueListener = new CaptureQueue.Listener() {
        @Override
        public void onEngineReady(String selfTestReport) {
            hwBadge = selfTestReport.contains("SELF_TEST=PASS") ? "Adreno750+HTP75 ION" : "Engine WARN";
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
            runOnUiThread(MainActivity.this::updateShutterState);
        }

        @Override
        public void onShotCompleted(String summary) {
            runOnUiThread(() -> {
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
        public void onHudUpdate(String hud) {
            int q = captureQueue != null ? captureQueue.getInFlight() : 0;
            String line = hwBadge + " | " + hud + " | Q:" + q + "/" + CaptureQueue.MAX_IN_FLIGHT;
            runOnUiThread(() -> hudText.setText(line));
        }

        @Override
        public void onStatus(String status) {
            setStatus(status);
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

    private void setStatus(String s) {
        runOnUiThread(() -> {
            if (statusText != null) statusText.setText(s);
        });
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.CAMERA}, REQ_CAMERA);
            return;
        }
        if (camera != null) camera.start();
    }

    @Override
    protected void onPause() {
        if (camera != null) camera.stop();
        super.onPause();
    }

    @Override
    protected void onDestroy() {
        if (captureQueue != null) captureQueue.shutdown();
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
