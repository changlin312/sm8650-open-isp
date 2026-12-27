package com.sm8650.openisp.video;

import android.graphics.SurfaceTexture;
import android.opengl.EGL14;
import android.opengl.EGLConfig;
import android.opengl.EGLContext;
import android.opengl.EGLDisplay;
import android.opengl.EGLExt;
import android.opengl.EGLSurface;
import android.opengl.GLES11Ext;
import android.opengl.GLES30;
import android.opengl.Matrix;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.Process;
import android.util.Log;
import android.view.Surface;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;

/**
 * 10-bit BT.2020 HLG zero-copy OpenGL ES 3.2 video shader pipeline for Adreno 750.
 *
 * Camera2 (HLG10 4K60) -> SurfaceTexture (samplerExternalOES)
 *   -> Adreno 750 GLES 3.2 Fragment Shader (Chroma-only denoise + Photo-mode HNCS tone/color parity)
 *   -> MediaCodec HEVC Main10 180Mbps EGLSurface (R10G10B10A2 + BT2020_HLG)
 *   -> SurfaceView Preview EGLSurface
 */
public final class Hlg10GlPipeline {
    private static final String TAG = "OpenISP_VideoGL";

    private static final int EGL_RECORDABLE_ANDROID = 0x3142;
    private static final int EGL_GL_COLORSPACE_KHR = 0x309D;
    private static final int EGL_GL_COLORSPACE_BT2020_HLG_EXT = 0x3540;
    private static final int EGL_OPENGL_ES3_BIT_KHR = 0x00000040;

    private static final String VERT_SHADER =
            "#version 300 es\n" +
            "layout(location = 0) in vec2 aPos;\n" +
            "layout(location = 1) in vec2 aTex;\n" +
            "uniform mat4 uTexMatrix;\n" +
            "uniform mat4 uMvpMatrix;\n" +
            "out vec2 vTex;\n" +
            "void main() {\n" +
            "    gl_Position = uMvpMatrix * vec4(aPos, 0.0, 1.0);\n" +
            "    vTex = (uTexMatrix * vec4(aTex, 0.0, 1.0)).xy;\n" +
            "}\n";

    // Photo-Mode Parity Shader (matches engine/develop/hdr_iso21496.cpp HNCS look):
    // 1. Chroma-only 5-tap edge-aware denoise (luma 100% untouched -> preserves max resolution, saves encoder bits)
    // 2. Inverse HLG OETF -> scene-linear BT.2020
    // 3. Grounded black-toe + HNCS midtone contrast + hybrid 70% luma / 30% per-channel filmic blend
    // 4. Natural saturation convergence + high-chroma/orange-red restraint + gentle highlight desaturation
    // 5. Forward HLG OETF -> 10-bit BT.2020 HLG output
    private static final String FRAG_SHADER =
            "#version 300 es\n" +
            "#extension GL_OES_EGL_image_external_essl3 : require\n" +
            "precision highp float;\n" +
            "in vec2 vTex;\n" +
            "out vec4 outColor;\n" +
            "uniform samplerExternalOES uTex;\n" +
            "uniform vec2 uTexelSize;\n" +
            "uniform int uGradeEnabled;\n" +
            "uniform float uSatScale;\n" +        // default ~0.82 (tames OEM BT.2020 oversaturation)
            "uniform float uContrastGamma;\n" +   // default ~1.10 (grounded shadow/midtone contrast)
            "uniform float uChromaNr;\n" +        // default ~0.55 (chroma-only bilateral strength)
            "uniform float uExposureGain;\n" +    // default ~0.95 (subtle anti-bright-lift)
            "\n" +
            "const vec3 BT2020_Y = vec3(0.2627, 0.6780, 0.0593);\n" +
            "const float HLG_A = 0.17883277;\n" +
            "const float HLG_B = 0.28466892;\n" +
            "const float HLG_C = 0.55991073;\n" +
            "\n" +
            "float hlgInv(float e) {\n" +
            "    e = clamp(e, 0.0, 1.0);\n" +
            "    return (e <= 0.5) ? (e * e / 3.0) : ((exp((e - HLG_C) / HLG_A) + HLG_B) / 12.0);\n" +
            "}\n" +
            "\n" +
            "vec3 hlgToLinear(vec3 e) {\n" +
            "    return vec3(hlgInv(e.r), hlgInv(e.g), hlgInv(e.b));\n" +
            "}\n" +
            "\n" +
            "float hlgFwd(float x) {\n" +
            "    x = max(x, 0.0);\n" +
            "    return (x <= 1.0 / 12.0) ? sqrt(3.0 * x) : (HLG_A * log(12.0 * x - HLG_B) + HLG_C);\n" +
            "}\n" +
            "\n" +
            "vec3 linearToHlg(vec3 x) {\n" +
            "    return clamp(vec3(hlgFwd(x.r), hlgFwd(x.g), hlgFwd(x.b)), 0.0, 1.0);\n" +
            "}\n" +
            "\n" +
            "// Natural Photo-Parity Soft-Shoulder Tone Curve in HLG scene-linear domain [0..1]\n" +
            "// Note: Camera2 HLG10 already has ISP base tone applied, so we MUST NOT double-crush\n" +
            "// shadows or boost highlights. Keep shadows/dark-grays open & organic, and apply a\n" +
            "// gentle C1 filmic soft-shoulder roll-off on upper highlights.\n" +
            "float hncsVideoTone(float x, float contrastAmt) {\n" +
            "    if (x <= 0.0) return 0.0;\n" +
            "    // Gentle midtone curve (contrastAmt=1.0 is neutral, <1.0 slightly opens dark grays)\n" +
            "    const float xPivot = 0.08;\n" +
            "    float xs = (abs(contrastAmt - 1.0) < 1e-3)\n" +
            "        ? x\n" +
            "        : (xPivot * pow(max(x, 1e-6) / xPivot, contrastAmt));\n" +
            "    // Smooth C1 soft-shoulder starting at k=0.14 (upper midtones -> silky HDR roll-off)\n" +
            "    const float k = 0.14;\n" +
            "    if (xs <= k) return xs;\n" +
            "    float head = 1.0 - k;\n" +
            "    float t = xs - k;\n" +
            "    // Rational C1 roll-off (exact slope=1.0 at k, strictly <= 1.0 above k)\n" +
            "    return k + head * (t / (t + head));\n" +
            "}\n" +
            "\n" +
            "void main() {\n" +
            "    vec3 c0 = texture(uTex, vTex).rgb;\n" +
            "    if (uGradeEnabled == 0) {\n" +
            "        outColor = vec4(c0, 1.0);\n" +
            "        return;\n" +
            "    }\n" +
            "\n" +
            "    // 1. Ultra-light 5-tap chroma-only bilateral filter in HLG space\n" +
            "    //    Keeps 100% of original luma detail while cleaning color noise speckles.\n" +
            "    vec3 hlg = c0;\n" +
            "    if (uChromaNr > 0.01) {\n" +
            "        float y0 = dot(c0, BT2020_Y);\n" +
            "        vec3 ch0 = c0 - vec3(y0);\n" +
            "        vec2 dx = vec2(uTexelSize.x, 0.0);\n" +
            "        vec2 dy = vec2(0.0, uTexelSize.y);\n" +
            "        vec3 cL = texture(uTex, vTex - dx).rgb;\n" +
            "        vec3 cR = texture(uTex, vTex + dx).rgb;\n" +
            "        vec3 cU = texture(uTex, vTex - dy).rgb;\n" +
            "        vec3 cD = texture(uTex, vTex + dy).rgb;\n" +
            "        float yL = dot(cL, BT2020_Y);\n" +
            "        float yR = dot(cR, BT2020_Y);\n" +
            "        float yU = dot(cU, BT2020_Y);\n" +
            "        float yD = dot(cD, BT2020_Y);\n" +
            "        float invSig = 1.0 / (0.045 * 0.045);\n" +
            "        float wL = exp(-(yL - y0) * (yL - y0) * invSig);\n" +
            "        float wR = exp(-(yR - y0) * (yR - y0) * invSig);\n" +
            "        float wU = exp(-(yU - y0) * (yU - y0) * invSig);\n" +
            "        float wD = exp(-(yD - y0) * (yD - y0) * invSig);\n" +
            "        float wSum = 1.0 + wL + wR + wU + wD;\n" +
            "        vec3 chAvg = (ch0 + wL*(cL - vec3(yL)) + wR*(cR - vec3(yR)) + wU*(cU - vec3(yU)) + wD*(cD - vec3(yD))) / wSum;\n" +
            "        hlg = clamp(vec3(y0) + mix(ch0, chAvg, uChromaNr), 0.0, 1.0);\n" +
            "    }\n" +
            "\n" +
            "    // 2. Inverse HLG -> Scene-Linear BT.2020\n" +
            "    vec3 lin = hlgToLinear(hlg) * uExposureGain;\n" +
            "\n" +
            "    // 3. Soft-shoulder tone mapping: 88% luma-preserving + 12% per-channel filmic\n" +
            "    float yLin = max(dot(lin, BT2020_Y), 1e-6);\n" +
            "    float yMapped = hncsVideoTone(yLin, uContrastGamma);\n" +
            "    vec3 rgbLum = lin * (yMapped / yLin);\n" +
            "    vec3 rgbCh = vec3(\n" +
            "        hncsVideoTone(lin.r, uContrastGamma),\n" +
            "        hncsVideoTone(lin.g, uContrastGamma),\n" +
            "        hncsVideoTone(lin.b, uContrastGamma)\n" +
            "    );\n" +
            "    vec3 rgb = mix(rgbLum, rgbCh, 0.12);\n" +
            "\n" +
            "    // 4. Natural saturation convergence (matches Photo-mode restrained color)\n" +
            "    float yCur = max(dot(rgb, BT2020_Y), 1e-6);\n" +
            "    float mx = max(rgb.r, max(rgb.g, rgb.b));\n" +
            "    float mn = min(rgb.r, min(rgb.g, rgb.b));\n" +
            "    float chroma = (mx > 1e-4) ? ((mx - mn) / mx) : 0.0;\n" +
            "\n" +
            "    // Extra gentle restraint on very high-chroma reds/oranges (prevents neon toys/skin)\n" +
            "    float highSatDamp = 1.0 - 0.14 * smoothstep(0.45, 0.90, chroma);\n" +
            "    // Gentle highlight desaturation above diffuse white (like hdr_iso21496.cpp)\n" +
            "    float hiDesat = 1.0 - 0.20 * smoothstep(0.24, 0.72, yCur);\n" +
            "    float effSat = uSatScale * highSatDamp * hiDesat;\n" +
            "    rgb = max(vec3(0.0), vec3(yCur) + (rgb - vec3(yCur)) * effSat);\n" +
            "\n" +
            "    // 5. Encode back to standard BT.2020 HLG\n" +
            "    outColor = vec4(linearToHlg(rgb), 1.0);\n" +
            "}\n";

    private static final float[] QUAD_POS = {
            -1f, -1f,  1f, -1f,  -1f,  1f,  1f,  1f
    };
    private static final float[] QUAD_TEX = {
             0f,  0f,  1f,  0f,   0f,  1f,  1f,  1f
    };

    private final int width;
    private final int height;
    private final int sensorOrientationDeg;
    private final boolean isFrontCamera;

    private HandlerThread glThread;
    private Handler glHandler;

    private EGLDisplay eglDisplay = EGL14.EGL_NO_DISPLAY;
    private EGLContext eglContext = EGL14.EGL_NO_CONTEXT;
    private EGLConfig eglConfig10;
    private EGLSurface pbufferSurface = EGL14.EGL_NO_SURFACE;
    private EGLSurface previewEglSurface = EGL14.EGL_NO_SURFACE;
    private EGLSurface encoderEglSurface = EGL14.EGL_NO_SURFACE;
    private boolean isTenBitConfig = false;
    private boolean hasHlgColorspaceExt = false;

    private int programId = 0;
    private int oesTexId = 0;
    private int uTexMatrixLoc = -1;
    private int uMvpMatrixLoc = -1;
    private int uTexelSizeLoc = -1;
    private int uGradeEnabledLoc = -1;
    private int uSatScaleLoc = -1;
    private int uContrastGammaLoc = -1;
    private int uChromaNrLoc = -1;
    private int uExposureGainLoc = -1;

    private FloatBuffer posBuf;
    private FloatBuffer texBuf;
    private final float[] texMatrix = new float[16];
    private final float[] identityMvp = new float[16];
    private final float[] encMvp = new float[16];
    private final float[] prevMvp = new float[16];
    private final int[] surfSize = new int[2];

    private SurfaceTexture cameraSurfaceTexture;
    private Surface cameraInputSurface;

    private volatile int previewViewportW = 1080;
    private volatile int previewViewportH = 1920;
    private volatile boolean recordingActive = false;
    private volatile boolean gradeEnabled = true;
    private volatile float satScale = 0.82f;
    private volatile float contrastGamma = 0.96f;
    private volatile float chromaNr = 0.45f;
    private volatile float exposureGain = 1.00f;
    private volatile long renderedFrames = 0;

    public Hlg10GlPipeline(int videoWidth, int videoHeight, int sensorOrientationDeg, boolean isFrontCamera) {
        this.width = videoWidth;
        this.height = videoHeight;
        this.sensorOrientationDeg = sensorOrientationDeg;
        this.isFrontCamera = isFrontCamera;
        Matrix.setIdentityM(identityMvp, 0);
        posBuf = ByteBuffer.allocateDirect(QUAD_POS.length * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
        posBuf.put(QUAD_POS).position(0);
        texBuf = ByteBuffer.allocateDirect(QUAD_TEX.length * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
        texBuf.put(QUAD_TEX).position(0);
    }

    public void setGradeParams(boolean enabled, float satScale, float contrastGamma,
                               float chromaNr, float exposureGain) {
        this.gradeEnabled = enabled;
        this.satScale = satScale;
        this.contrastGamma = contrastGamma;
        this.chromaNr = chromaNr;
        this.exposureGain = exposureGain;
    }

    public boolean isTenBitActive() {
        return isTenBitConfig;
    }

    public boolean hasHlgColorspace() {
        return hasHlgColorspaceExt;
    }

    public Surface init(Surface previewSurface, int previewW, int previewH) {
        this.previewViewportW = previewW;
        this.previewViewportH = previewH;
        glThread = new HandlerThread("OpenISP-VideoGL", Process.THREAD_PRIORITY_DISPLAY);
        glThread.start();
        glHandler = new Handler(glThread.getLooper());

        CountDownLatch latch = new CountDownLatch(1);
        final Surface[] result = new Surface[1];
        glHandler.post(() -> {
            try {
                initEglAndGl(previewSurface);
                result[0] = cameraInputSurface;
            } catch (Exception e) {
                Log.e(TAG, "initEglAndGl failed", e);
            } finally {
                latch.countDown();
            }
        });
        try {
            latch.await(3, TimeUnit.SECONDS);
        } catch (InterruptedException ignored) {}
        return result[0];
    }

    public void setEncoderSurface(Surface encSurface) {
        if (glHandler == null) return;
        CountDownLatch latch = new CountDownLatch(1);
        glHandler.post(() -> {
            try {
                if (encoderEglSurface != EGL14.EGL_NO_SURFACE) {
                    EGL14.eglDestroySurface(eglDisplay, encoderEglSurface);
                    encoderEglSurface = EGL14.EGL_NO_SURFACE;
                }
                if (encSurface != null && encSurface.isValid()) {
                    encoderEglSurface = createWindowSurface(encSurface, true);
                    recordingActive = (encoderEglSurface != EGL14.EGL_NO_SURFACE);
                    Log.i(TAG, "OPENISP_GL_ENCODER_SURFACE ready=" + recordingActive
                            + " 10bit=" + isTenBitConfig + " hlgExt=" + hasHlgColorspaceExt);
                } else {
                    recordingActive = false;
                }
            } catch (Exception e) {
                Log.e(TAG, "setEncoderSurface failed", e);
                recordingActive = false;
            } finally {
                latch.countDown();
            }
        });
        try {
            latch.await(2, TimeUnit.SECONDS);
        } catch (InterruptedException ignored) {}
    }

    public void stopEncoderOutput() {
        recordingActive = false;
        setEncoderSurface(null);
    }

    public void updatePreviewSurface(Surface previewSurface, int w, int h) {
        this.previewViewportW = Math.max(1, w);
        this.previewViewportH = Math.max(1, h);
        if (glHandler == null) return;
        glHandler.post(() -> {
            if (eglDisplay == EGL14.EGL_NO_DISPLAY || eglContext == EGL14.EGL_NO_CONTEXT) return;
            EGL14.eglMakeCurrent(eglDisplay, pbufferSurface, pbufferSurface, eglContext);
            if (previewEglSurface != EGL14.EGL_NO_SURFACE) {
                EGL14.eglDestroySurface(eglDisplay, previewEglSurface);
                previewEglSurface = EGL14.EGL_NO_SURFACE;
            }
            if (previewSurface != null && previewSurface.isValid()) {
                previewEglSurface = createWindowSurface(previewSurface, true);
                Log.i(TAG, "OPENISP_GL_PREVIEW_RESIZED " + w + "x" + h);
            }
        });
    }

    public void release() {
        if (glHandler == null) return;
        recordingActive = false;
        CountDownLatch latch = new CountDownLatch(1);
        glHandler.post(() -> {
            try {
                if (cameraSurfaceTexture != null) {
                    cameraSurfaceTexture.setOnFrameAvailableListener(null);
                    cameraSurfaceTexture.release();
                    cameraSurfaceTexture = null;
                }
                if (cameraInputSurface != null) {
                    cameraInputSurface.release();
                    cameraInputSurface = null;
                }
                if (oesTexId != 0) {
                    GLES30.glDeleteTextures(1, new int[]{oesTexId}, 0);
                    oesTexId = 0;
                }
                if (programId != 0) {
                    GLES30.glDeleteProgram(programId);
                    programId = 0;
                }
                if (eglDisplay != EGL14.EGL_NO_DISPLAY) {
                    EGL14.eglMakeCurrent(eglDisplay, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT);
                    if (encoderEglSurface != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(eglDisplay, encoderEglSurface);
                    if (previewEglSurface != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(eglDisplay, previewEglSurface);
                    if (pbufferSurface != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(eglDisplay, pbufferSurface);
                    if (eglContext != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(eglDisplay, eglContext);
                    EGL14.eglTerminate(eglDisplay);
                }
            } catch (Exception e) {
                Log.w(TAG, "release error", e);
            } finally {
                encoderEglSurface = EGL14.EGL_NO_SURFACE;
                previewEglSurface = EGL14.EGL_NO_SURFACE;
                pbufferSurface = EGL14.EGL_NO_SURFACE;
                eglContext = EGL14.EGL_NO_CONTEXT;
                eglDisplay = EGL14.EGL_NO_DISPLAY;
                latch.countDown();
            }
        });
        try {
            latch.await(2, TimeUnit.SECONDS);
        } catch (InterruptedException ignored) {}
        if (glThread != null) {
            glThread.quitSafely();
            try { glThread.join(1000); } catch (InterruptedException ignored) {}
            glThread = null;
            glHandler = null;
        }
    }

    private void initEglAndGl(Surface previewSurface) {
        eglDisplay = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY);
        int[] ver = new int[2];
        if (!EGL14.eglInitialize(eglDisplay, ver, 0, ver, 1)) {
            throw new RuntimeException("eglInitialize failed");
        }
        String exts = EGL14.eglQueryString(eglDisplay, EGL14.EGL_EXTENSIONS);
        hasHlgColorspaceExt = exts != null && exts.contains("EGL_EXT_gl_colorspace_bt2020_hlg");

        // Prefer 10-bit R10G10B10A2 config
        int[] attribs10 = {
                EGL14.EGL_RED_SIZE, 10,
                EGL14.EGL_GREEN_SIZE, 10,
                EGL14.EGL_BLUE_SIZE, 10,
                EGL14.EGL_ALPHA_SIZE, 2,
                EGL14.EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT_KHR,
                EGL_RECORDABLE_ANDROID, 1,
                EGL14.EGL_NONE
        };
        EGLConfig[] configs = new EGLConfig[1];
        int[] num = new int[1];
        if (EGL14.eglChooseConfig(eglDisplay, attribs10, 0, configs, 0, 1, num, 0) && num[0] > 0) {
            eglConfig10 = configs[0];
            isTenBitConfig = true;
        } else {
            int[] attribs8 = {
                    EGL14.EGL_RED_SIZE, 8,
                    EGL14.EGL_GREEN_SIZE, 8,
                    EGL14.EGL_BLUE_SIZE, 8,
                    EGL14.EGL_ALPHA_SIZE, 8,
                    EGL14.EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT_KHR,
                    EGL_RECORDABLE_ANDROID, 1,
                    EGL14.EGL_NONE
            };
            if (!EGL14.eglChooseConfig(eglDisplay, attribs8, 0, configs, 0, 1, num, 0) || num[0] == 0) {
                throw new RuntimeException("No suitable EGLConfig found");
            }
            eglConfig10 = configs[0];
            isTenBitConfig = false;
        }

        int[] ctxAttribs = {EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE};
        eglContext = EGL14.eglCreateContext(eglDisplay, eglConfig10, EGL14.EGL_NO_CONTEXT, ctxAttribs, 0);
        if (eglContext == EGL14.EGL_NO_CONTEXT) {
            throw new RuntimeException("eglCreateContext failed");
        }

        pbufferSurface = EGL14.eglCreatePbufferSurface(eglDisplay, eglConfig10,
                new int[]{EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE}, 0);
        EGL14.eglMakeCurrent(eglDisplay, pbufferSurface, pbufferSurface, eglContext);

        if (previewSurface != null && previewSurface.isValid()) {
            previewEglSurface = createWindowSurface(previewSurface, true);
        }

        Log.i(TAG, "OPENISP_GL_INIT 10bit=" + isTenBitConfig + " hlgExt=" + hasHlgColorspaceExt
                + " renderer=" + GLES30.glGetString(GLES30.GL_RENDERER));

        programId = buildProgram(VERT_SHADER, FRAG_SHADER);
        uTexMatrixLoc = GLES30.glGetUniformLocation(programId, "uTexMatrix");
        uMvpMatrixLoc = GLES30.glGetUniformLocation(programId, "uMvpMatrix");
        uTexelSizeLoc = GLES30.glGetUniformLocation(programId, "uTexelSize");
        uGradeEnabledLoc = GLES30.glGetUniformLocation(programId, "uGradeEnabled");
        uSatScaleLoc = GLES30.glGetUniformLocation(programId, "uSatScale");
        uContrastGammaLoc = GLES30.glGetUniformLocation(programId, "uContrastGamma");
        uChromaNrLoc = GLES30.glGetUniformLocation(programId, "uChromaNr");
        uExposureGainLoc = GLES30.glGetUniformLocation(programId, "uExposureGain");

        int[] tex = new int[1];
        GLES30.glGenTextures(1, tex, 0);
        oesTexId = tex[0];
        GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexId);
        GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR);
        GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR);
        GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE);
        GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE);

        cameraSurfaceTexture = new SurfaceTexture(oesTexId);
        cameraSurfaceTexture.setDefaultBufferSize(width, height);
        cameraSurfaceTexture.setOnFrameAvailableListener(this::onCameraFrameAvailable, glHandler);
        cameraInputSurface = new Surface(cameraSurfaceTexture);
    }

    private EGLSurface createWindowSurface(Surface surface, boolean preferHlg) {
        if (preferHlg && hasHlgColorspaceExt) {
            int[] hlgAttribs = {
                    EGL_GL_COLORSPACE_KHR, EGL_GL_COLORSPACE_BT2020_HLG_EXT,
                    EGL14.EGL_NONE
            };
            EGLSurface s = EGL14.eglCreateWindowSurface(eglDisplay, eglConfig10, surface, hlgAttribs, 0);
            if (s != null && s != EGL14.EGL_NO_SURFACE) return s;
            Log.w(TAG, "BT2020_HLG EGLSurface creation failed, falling back to default colorspace");
        }
        return EGL14.eglCreateWindowSurface(eglDisplay, eglConfig10, surface,
                new int[]{EGL14.EGL_NONE}, 0);
    }

    private void onCameraFrameAvailable(SurfaceTexture st) {
        if (eglDisplay == EGL14.EGL_NO_DISPLAY || eglContext == EGL14.EGL_NO_CONTEXT) return;
        EGL14.eglMakeCurrent(eglDisplay, pbufferSurface, pbufferSurface, eglContext);
        try {
            st.updateTexImage();
            st.getTransformMatrix(texMatrix);
        } catch (Exception e) {
            return;
        }
        long tsNs = st.getTimestamp();
        renderedFrames++;

        // 1. Render to MediaCodec 4K60 10-bit HLG10 encoder surface (priority!)
        // Camera2 SurfaceTexture texMatrix already bakes in the 90/270 deg portrait rotation
        // (|texMatrix[0]| < 0.5 && |texMatrix[1]| > 0.5). Undo that rotation for the landscape
        // 3840x2160 encoder surface so pixels map 1:1 with zero aspect distortion, and let
        // MediaMuxer orientationHint handle playback rotation.
        boolean texHas90Rot = Math.abs(texMatrix[0]) < 0.5f && Math.abs(texMatrix[1]) > 0.5f;
        if (recordingActive && encoderEglSurface != EGL14.EGL_NO_SURFACE) {
            if (EGL14.eglMakeCurrent(eglDisplay, encoderEglSurface, encoderEglSurface, eglContext)) {
                GLES30.glViewport(0, 0, width, height);
                Matrix.setIdentityM(encMvp, 0);
                if (texHas90Rot) {
                    Matrix.rotateM(encMvp, 0, sensorOrientationDeg, 0f, 0f, 1f);
                }
                drawQuad(encMvp);
                EGLExt.eglPresentationTimeANDROID(eglDisplay, encoderEglSurface, tsNs);
                EGL14.eglSwapBuffers(eglDisplay, encoderEglSurface);
            }
        }

        // 2. Render to live SurfaceView preview (aspect-locked + orientation-correct)
        if (previewEglSurface != EGL14.EGL_NO_SURFACE) {
            if (EGL14.eglMakeCurrent(eglDisplay, previewEglSurface, previewEglSurface, eglContext)) {
                EGL14.eglQuerySurface(eglDisplay, previewEglSurface, EGL14.EGL_WIDTH, surfSize, 0);
                EGL14.eglQuerySurface(eglDisplay, previewEglSurface, EGL14.EGL_HEIGHT, surfSize, 1);
                int vw = surfSize[0] > 0 ? surfSize[0] : previewViewportW;
                int vh = surfSize[1] > 0 ? surfSize[1] : previewViewportH;
                GLES30.glViewport(0, 0, vw, vh);
                GLES30.glClearColor(0f, 0f, 0f, 1f);
                GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT);

                // Compute aspect-preserving MVP so preview can NEVER stretch even during layout transitions
                boolean swapAxes = (sensorOrientationDeg == 90 || sensorOrientationDeg == 270);
                float contentAspect = swapAxes ? ((float) height / (float) width) : ((float) width / (float) height);
                float viewAspect = (float) vw / (float) Math.max(1, vh);
                float sx = 1f;
                float sy = 1f;
                if (viewAspect > contentAspect) {
                    sx = contentAspect / viewAspect;
                } else {
                    sy = viewAspect / contentAspect;
                }

                Matrix.setIdentityM(prevMvp, 0);
                Matrix.scaleM(prevMvp, 0, isFrontCamera ? -sx : sx, sy, 1f);
                // Only rotate in MVP if SurfaceTexture did NOT already bake the sensor rotation
                if (!texHas90Rot && sensorOrientationDeg != 0) {
                    Matrix.rotateM(prevMvp, 0, -sensorOrientationDeg, 0f, 0f, 1f);
                }
                if (renderedFrames == 1) {
                    Log.i(TAG, String.format(java.util.Locale.US,
                            "OPENISP_GL_FIRST_FRAME surf=%dx%d orient=%d front=%b texHas90=%b contentAR=%.3f viewAR=%.3f scale=(%.3f,%.3f) texM=[%.1f,%.1f,%.1f,%.1f]",
                            vw, vh, sensorOrientationDeg, isFrontCamera, texHas90Rot, contentAspect, viewAspect, sx, sy,
                            texMatrix[0], texMatrix[1], texMatrix[4], texMatrix[5]));
                }
                drawQuad(prevMvp);
                EGL14.eglSwapBuffers(eglDisplay, previewEglSurface);
            }
        }
    }

    private void drawQuad(float[] mvp) {
        GLES30.glUseProgram(programId);
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0);
        GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexId);

        GLES30.glUniformMatrix4fv(uTexMatrixLoc, 1, false, texMatrix, 0);
        GLES30.glUniformMatrix4fv(uMvpMatrixLoc, 1, false, mvp, 0);
        GLES30.glUniform2f(uTexelSizeLoc, 1.0f / width, 1.0f / height);
        GLES30.glUniform1i(uGradeEnabledLoc, gradeEnabled ? 1 : 0);
        GLES30.glUniform1f(uSatScaleLoc, satScale);
        GLES30.glUniform1f(uContrastGammaLoc, contrastGamma);
        GLES30.glUniform1f(uChromaNrLoc, chromaNr);
        GLES30.glUniform1f(uExposureGainLoc, exposureGain);

        GLES30.glEnableVertexAttribArray(0);
        GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 0, posBuf);
        GLES30.glEnableVertexAttribArray(1);
        GLES30.glVertexAttribPointer(1, 2, GLES30.GL_FLOAT, false, 0, texBuf);

        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4);

        GLES30.glDisableVertexAttribArray(0);
        GLES30.glDisableVertexAttribArray(1);
    }

    private static int compileShader(int type, String src) {
        int id = GLES30.glCreateShader(type);
        GLES30.glShaderSource(id, src);
        GLES30.glCompileShader(id);
        int[] ok = new int[1];
        GLES30.glGetShaderiv(id, GLES30.GL_COMPILE_STATUS, ok, 0);
        if (ok[0] == 0) {
            String log = GLES30.glGetShaderInfoLog(id);
            GLES30.glDeleteShader(id);
            throw new RuntimeException("Shader compile failed: " + log);
        }
        return id;
    }

    private static int buildProgram(String vs, String fs) {
        int v = compileShader(GLES30.GL_VERTEX_SHADER, vs);
        int f = compileShader(GLES30.GL_FRAGMENT_SHADER, fs);
        int p = GLES30.glCreateProgram();
        GLES30.glAttachShader(p, v);
        GLES30.glAttachShader(p, f);
        GLES30.glLinkProgram(p);
        int[] ok = new int[1];
        GLES30.glGetProgramiv(p, GLES30.GL_LINK_STATUS, ok, 0);
        GLES30.glDeleteShader(v);
        GLES30.glDeleteShader(f);
        if (ok[0] == 0) {
            String log = GLES30.glGetProgramInfoLog(p);
            GLES30.glDeleteProgram(p);
            throw new RuntimeException("Program link failed: " + log);
        }
        return p;
    }
}
