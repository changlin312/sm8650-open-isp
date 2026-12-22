package com.sm8650.openisp.camera;

import android.content.Context;
import android.graphics.ImageFormat;
import android.graphics.Matrix;
import android.graphics.Rect;
import android.graphics.SurfaceTexture;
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
import android.media.ExifInterface;
import android.media.Image;
import android.media.ImageReader;
import android.os.Handler;
import android.os.HandlerThread;
import android.util.Log;
import android.util.Pair;
import android.util.Range;
import android.util.Rational;
import android.util.Size;
import android.view.Surface;
import android.view.TextureView;

import com.sm8650.openisp.pipeline.BurstJob;

import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

public final class Camera2Controller {
    private static final String TAG = "OpenISP";

    public interface Listener {
        void onHudUpdate(String hud);
        void onStatus(String status);
        void onAeConvergedForAutoCapture(TotalCaptureResult res);
        void onBurstReady(BurstJob job);
        void onBurstCaptureFailed(String reason);
    }

    private final CameraManager cameraManager;
    private final TextureView textureView;
    private final Listener listener;
    private final String cameraId = "0";

    private CameraCharacteristics characteristics;
    private CameraDevice cameraDevice;
    private CameraCaptureSession captureSession;
    private ImageReader rawReader;
    private Size rawSize;
    private Size previewSize;

    private HandlerThread camThread;
    private Handler camHandler;
    private HandlerThread copyThread;
    private Handler copyHandler;

    private volatile float currentZoom = 1.0f;
    private volatile TotalCaptureResult lastPreviewResult;
    private volatile boolean isCapturingBurst = false;
    private volatile boolean wantAutoCapture = false;
    private int previewFrameCount = 0;

    private int staticCfaId = 0; // OpenCL: 0=GBRG, 1=RGGB, 2=GRBG, 3=BGGR
    private float staticWhiteLevel = 1023.0f;
    private final float[] staticBlackLevel = {64f, 64f, 64f, 64f};
    private final float[] colorMatrix1 = new float[9];
    private final float[] colorMatrix2 = new float[9];
    private int sensorOrientationDeg = 90;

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
    private float burstAlphaShadow = 0.85f;
    private float burstAlphaHighlight = 0.15f;
    private float burstHdrHeadroomStops = 1.8f;
    private float burstPostRawBoost = 1.0f;
    private boolean burstSaveDng = true;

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

    public Camera2Controller(Context context, TextureView textureView, Listener listener) {
        this.cameraManager = (CameraManager) context.getSystemService(Context.CAMERA_SERVICE);
        this.textureView = textureView;
        this.listener = listener;
    }

    public void setZoom(float zoom) {
        this.currentZoom = zoom;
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
        camThread = new HandlerThread("OpenISP-Cam");
        camThread.start();
        camHandler = new Handler(camThread.getLooper());
        copyThread = new HandlerThread("OpenISP-Copy");
        copyThread.start();
        copyHandler = new Handler(copyThread.getLooper());

        if (textureView.isAvailable()) {
            openCamera();
        } else {
            textureView.setSurfaceTextureListener(surfaceListener);
        }
    }

    public void stop() {
        if (captureSession != null) {
            try { captureSession.close(); } catch (Exception ignored) {}
            captureSession = null;
        }
        if (cameraDevice != null) {
            try { cameraDevice.close(); } catch (Exception ignored) {}
            cameraDevice = null;
        }
        if (rawReader != null) {
            try { rawReader.close(); } catch (Exception ignored) {}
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
        if (camThread != null) {
            camThread.quitSafely();
            try { camThread.join(1000); } catch (InterruptedException ignored) {}
            camThread = null;
            camHandler = null;
        }
        if (copyThread != null) {
            copyThread.quitSafely();
            try { copyThread.join(1000); } catch (InterruptedException ignored) {}
            copyThread = null;
            copyHandler = null;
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
        public void onSurfaceTextureUpdated(SurfaceTexture surface) {}
    };

    private void openCamera() {
        if (cameraDevice != null || camHandler == null) return;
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
            previewSize = pickBestPreview(map.getOutputSizes(SurfaceTexture.class), 1440, 1080);

            rawReader = ImageReader.newInstance(rawSize.getWidth(), rawSize.getHeight(),
                    ImageFormat.RAW_SENSOR, 14);
            rawReader.setOnImageAvailableListener(onRawAvailable, camHandler);

            Log.i(TAG, "Opening cam=" + cameraId + " raw=" + rawSize + " preview=" + previewSize
                    + " cfaId=" + staticCfaId + " orient=" + sensorOrientationDeg);
            cameraManager.openCamera(cameraId, stateCallback, camHandler);
        } catch (Exception e) {
            Log.e(TAG, "openCamera failed", e);
            listener.onStatus("openCamera failed: " + e.getMessage());
        }
    }

    private void cacheStaticCharacteristics() {
        Integer cfa = characteristics.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT);
        // Explicit mapping: Android CFA enum != OpenCL cfa_id!
        // Android: 0=RGGB, 1=GRBG, 2=GBRG, 3=BGGR
        // OpenCL:  0=GBRG, 1=RGGB, 2=GRBG, 3=BGGR
        if (cfa != null) {
            switch (cfa) {
                case 0: staticCfaId = 1; break; // RGGB
                case 1: staticCfaId = 2; break; // GRBG
                case 2: staticCfaId = 0; break; // GBRG
                case 3: staticCfaId = 3; break; // BGGR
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
            listener.onStatus("Camera error: " + error);
        }
    };

    private void createSession() {
        if (cameraDevice == null || !textureView.isAvailable()) return;
        try {
            SurfaceTexture st = textureView.getSurfaceTexture();
            st.setDefaultBufferSize(previewSize.getWidth(), previewSize.getHeight());
            textureView.post(() -> configurePreviewTransform(textureView.getWidth(), textureView.getHeight()));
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
                            listener.onStatus("Session configure failed");
                        }
                    }, camHandler);
        } catch (Exception e) {
            Log.e(TAG, "createSession failed", e);
            listener.onStatus("createSession failed: " + e.getMessage());
        }
    }

    private void configurePreviewTransform(int viewW, int viewH) {
        if (previewSize == null || viewW == 0 || viewH == 0) return;
        float targetAspect = (float) previewSize.getHeight() / (float) previewSize.getWidth();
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
            if (previewFrameCount % 8 == 1) {
                Long expNs = result.get(CaptureResult.SENSOR_EXPOSURE_TIME);
                Integer iso = result.get(CaptureResult.SENSOR_SENSITIVITY);
                Float fd = result.get(CaptureResult.LENS_FOCUS_DISTANCE);
                String expStr = expNs != null ? String.format(Locale.US, "1/%.0fs", 1e9 / Math.max(1L, expNs)) : "-";
                listener.onHudUpdate(String.format(Locale.US, "%.1fx | ISO %s | %s | %.2fD",
                        currentZoom, iso != null ? iso : "-", expStr, fd != null ? fd : 0f));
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
        }
    };

    public void triggerTapToFocus(float x, float y, int viewW, int viewH) {
        if (cameraDevice == null || captureSession == null || isCapturingBurst || characteristics == null) return;
        Rect active = characteristics.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE);
        if (active == null) return;
        float nx = Math.max(0f, Math.min(1f, y / viewH));
        float ny = Math.max(0f, Math.min(1f, 1f - x / viewW));
        int box = Math.min(active.width(), active.height()) / 10;
        int cx = active.left + (int) (nx * active.width());
        int cy = active.top + (int) (ny * active.height());
        int left = Math.max(active.left, Math.min(active.right - box, cx - box / 2));
        int top = Math.max(active.top, Math.min(active.bottom - box, cy - box / 2));
        MeteringRectangle[] areas = {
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
            captureSession.capture(b.build(), previewCallback, camHandler);
            listener.onStatus("AF triggered");
        } catch (Exception e) {
            Log.e(TAG, "AF trigger failed", e);
        }
    }

    public boolean triggerBurstCapture(
            int frameCount,
            float evBias,
            float alphaShadow,
            float alphaHighlight,
            float hdrHeadroomStops,
            boolean saveDng) {
        if (isCapturingBurst || cameraDevice == null || captureSession == null || characteristics == null) {
            return false;
        }
        TotalCaptureResult ref = lastPreviewResult;
        if (ref == null) {
            listener.onStatus("Waiting for preview AE...");
            return false;
        }

        Range<Long> expRange = characteristics.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE);
        Range<Integer> isoRange = characteristics.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE);
        long baseExpNs = ref.get(CaptureResult.SENSOR_EXPOSURE_TIME) != null
                ? ref.get(CaptureResult.SENSOR_EXPOSURE_TIME) : 10_000_000L;
        int baseIso = ref.get(CaptureResult.SENSOR_SENSITIVITY) != null
                ? ref.get(CaptureResult.SENSOR_SENSITIVITY) : 100;
        long expNs = Math.round(baseExpNs * Math.pow(2.0, evBias));
        if (expRange != null) expNs = expRange.clamp(expNs);
        int iso = isoRange != null ? isoRange.clamp(baseIso) : baseIso;
        Float focusDist = ref.get(CaptureResult.LENS_FOCUS_DISTANCE);
        float zoom = clampZoom(currentZoom);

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
            burstAlphaShadow = alphaShadow;
            burstAlphaHighlight = alphaHighlight;
            burstHdrHeadroomStops = hdrHeadroomStops;
            burstPostRawBoost = 1.0f;
            burstSaveDng = saveDng;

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
            Log.i(TAG, String.format(Locale.US, "OPENISP_BURST_START frames=%d zoom=%.1fx iso=%d expNs=%d dng=%s",
                    frameCount, zoom, iso, expNs, saveDng));
            listener.onStatus(String.format(Locale.US, "Capturing %df @ %.1fx ISO%d...", frameCount, zoom, iso));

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
                if (focusDist != null) {
                    b.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF);
                    b.set(CaptureRequest.LENS_FOCUS_DISTANCE, focusDist);
                } else {
                    b.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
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
            captureSession.captureBurst(reqs, burstCallback, camHandler);
            return true;
        } catch (Exception e) {
            Log.e(TAG, "captureBurst failed", e);
            isCapturingBurst = false;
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
            pendingResults.put(ts, result);
            tryDrainPaired(ts);
        }

        @Override
        public void onCaptureFailed(CameraCaptureSession session, CaptureRequest request, CaptureFailure failure) {
            Log.e(TAG, "Burst frame failed reason=" + failure.getReason());
            synchronized (burstLock) { failedFrames++; }
            checkBurstReady();
        }
    };

    private final ImageReader.OnImageAvailableListener onRawAvailable = reader -> {
        Image img = reader.acquireNextImage();
        if (img == null) return;
        if (!isCapturingBurst) {
            img.close();
            return;
        }
        pendingImages.put(img.getTimestamp(), img);
        tryDrainPaired(img.getTimestamp());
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
        try {
            int w = img.getWidth();
            int h = img.getHeight();
            Image.Plane plane = img.getPlanes()[0];
            ByteBuffer src = plane.getBuffer();
            int rowStride = plane.getRowStride();
            int tightRowBytes = w * 2;
            int totalBytes = tightRowBytes * h;

            ByteBuffer dst = ByteBuffer.allocateDirect(totalBytes);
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

            // Extract frame 0 metadata + optional DngCreator template BEFORE closing Image
            byte[] dngTpl = null;
            if (idx == 0 && burstSaveDng) {
                try (DngCreator dng = new DngCreator(characteristics, res);
                     ByteArrayOutputStream baos = new ByteArrayOutputStream(totalBytes + 65536)) {
                    dng.setOrientation(degToExifOrientation(sensorOrientationDeg));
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
                    Integer prb = res.get(CaptureResult.CONTROL_POST_RAW_SENSITIVITY_BOOST);
                    if (prb != null && prb > 0) {
                        burstPostRawBoost = prb / 100.0f;
                    }
                    Rational[] ncp = res.get(CaptureResult.SENSOR_NEUTRAL_COLOR_POINT);
                    if (ncp != null && ncp.length >= 3) {
                        for (int c = 0; c < 3; c++) {
                            burstAsShotNeutral[c] = (ncp[c] != null && ncp[c].getDenominator() != 0)
                                    ? ncp[c].floatValue() : 1.0f;
                        }
                    }
                    // Read per-frame dynamic COLOR_CORRECTION_TRANSFORM (with preview fallback)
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
                copiedFrames++;
            }
        } catch (Throwable t) {
            Log.e(TAG, "Frame copy failed idx=" + idx, t);
            synchronized (burstLock) { failedFrames++; }
        } finally {
            img.close();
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
                // Compact arrays in case any frame failed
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
                        burstAsShotNeutral,
                        colorMatrix1.clone(),
                        colorMatrix2.clone(),
                        burstCct != null ? burstCct.clone() : new float[9],
                        burstLscBuf,
                        burstLscW,
                        burstLscH,
                        sensorOrientationDeg,
                        burstAlphaShadow,
                        burstAlphaHighlight,
                        burstHdrHeadroomStops,
                        burstPostRawBoost,
                        burstSaveDng && burstDngTemplate != null,
                        burstDngTemplate,
                        burstStartMs);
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

    private float clampZoom(float z) {
        Range<Float> r = characteristics != null
                ? characteristics.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE) : null;
        return r != null ? r.clamp(z) : z;
    }

    private static int degToExifOrientation(int deg) {
        switch (((deg % 360) + 360) % 360) {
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
}
