package com.sm8650.openisp.video;

import android.opengl.GLES30;
import android.util.Log;

import com.sm8650.openisp.jni.RawPipeNative;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;

/**
 * Reusable GLES 3.2 <-> Hexagon HTP v75 zero-copy video denoiser stage.
 *
 * Uses frozen c24_nhwc W8A8 residual contract:
 *   input_curr / input_prev : [1, 540, 960, 12] uint8 (scale=1/255, offset=0)
 *   output_curr (delta)     : [1, 540, 960, 12] uint8 (scale=0.15/127, offset=-128)
 *
 * Packed NHWC memory maps bit-for-bit identically to linear 2880 x 540 RGBA8:
 *   texel (3*qx + 0, qy) = [R(2qy,2qx), R(2qy,2qx+1), R(2qy+1,2qx), R(2qy+1,2qx+1)]
 *   texel (3*qx + 1, qy) = [G(2qy,2qx), G(2qy,2qx+1), G(2qy+1,2qx), G(2qy+1,2qx+1)]
 *   texel (3*qx + 2, qy) = [B(2qy,2qx), B(2qy,2qx+1), B(2qy+1,2qx), B(2qy+1,2qx+1)]
 *
 * Pass 3 adds decoded delta directly onto the FULL-RES 10-bit HLG10 FBO texture:
 *   out = clamp(x_10bit + uAlpha * delta, 0.0, 1.0)
 * -> Preserves 100% of 10-bit smooth gradients (zero banding) and native 4K/OG detail!
 */
public final class VideoNpuDenoiserStage {
    private static final String TAG = "OpenISP_VideoNPU";

    public static final int PACK_W = 960;
    public static final int PACK_H = 540;
    public static final int TEX_W = PACK_W * 3; // 2880
    public static final int TEX_H = PACK_H;     // 540
    private static final float DELTA_SCALE = 0.15f / 127.0f;

    private static final String VERT_SHADER =
            "#version 300 es\n" +
            "layout(location = 0) in vec2 aPos;\n" +
            "layout(location = 1) in vec2 aTex;\n" +
            "uniform mat4 uMvp;\n" +
            "out vec2 vTex;\n" +
            "void main() {\n" +
            "    gl_Position = uMvp * vec4(aPos, 0.0, 1.0);\n" +
            "    vTex = aTex;\n" +
            "}\n";

    // Pack 10-bit HLG10 RGB texture -> linear 2880x540 RGBA8 (NHWC [1,540,960,12])
    private static final String PACK_FRAG =
            "#version 300 es\n" +
            "precision highp float;\n" +
            "out vec4 outPack;\n" +
            "uniform sampler2D uHlgTex;\n" +
            "void main() {\n" +
            "    ivec2 p = ivec2(gl_FragCoord.xy);\n" +
            "    int qx = p.x / 3;\n" +
            "    int ch = p.x - qx * 3;\n" +
            "    int qy = p.y;\n" +
            "    vec2 inv = vec2(1.0 / 1920.0, 1.0 / 1080.0);\n" +
            "    vec2 u00 = (vec2(float(qx * 2) + 0.5, float(qy * 2) + 0.5)) * inv;\n" +
            "    vec2 u01 = (vec2(float(qx * 2 + 1) + 0.5, float(qy * 2) + 0.5)) * inv;\n" +
            "    vec2 u10 = (vec2(float(qx * 2) + 0.5, float(qy * 2 + 1) + 0.5)) * inv;\n" +
            "    vec2 u11 = (vec2(float(qx * 2 + 1) + 0.5, float(qy * 2 + 1) + 0.5)) * inv;\n" +
            "    vec3 c00 = texture(uHlgTex, u00).rgb;\n" +
            "    vec3 c01 = texture(uHlgTex, u01).rgb;\n" +
            "    vec3 c10 = texture(uHlgTex, u10).rgb;\n" +
            "    vec3 c11 = texture(uHlgTex, u11).rgb;\n" +
            "    if (ch == 0) outPack = vec4(c00.r, c01.r, c10.r, c11.r);\n" +
            "    else if (ch == 1) outPack = vec4(c00.g, c01.g, c10.g, c11.g);\n" +
            "    else outPack = vec4(c00.b, c01.b, c10.b, c11.b);\n" +
            "}\n";

    // Update next temporal history slot: prev_next = clamp(curr + alpha * decode_delta(delta), 0, 1)
    private static final String UPDATE_PREV_FRAG =
            "#version 300 es\n" +
            "precision highp float;\n" +
            "out vec4 outPrev;\n" +
            "uniform sampler2D uCurrPack;\n" +
            "uniform sampler2D uDeltaPack;\n" +
            "uniform float uAlpha;\n" +
            "uniform float uDeltaScale;\n" +
            "uniform float uDeltaZero;\n" +
            "void main() {\n" +
            "    ivec2 p = ivec2(gl_FragCoord.xy);\n" +
            "    vec4 curr = texelFetch(uCurrPack, p, 0);\n" +
            "    vec4 dRaw = texelFetch(uDeltaPack, p, 0);\n" +
            "    vec4 delta = (dRaw * 255.0 - uDeltaZero) * uDeltaScale;\n" +
            "    outPrev = clamp(curr + uAlpha * delta, 0.0, 1.0);\n" +
            "}\n";

    // Unpack residual delta onto full-res 10-bit HLG10 texture (zero banding, native HF detail preserved)
    private static final String UNPACK_APPLY_FRAG =
            "#version 300 es\n" +
            "precision highp float;\n" +
            "in vec2 vTex;\n" +
            "out vec4 outColor;\n" +
            "uniform sampler2D uHlgTex;\n" +
            "uniform sampler2D uDeltaPack;\n" +
            "uniform float uAlpha;\n" +
            "uniform float uDeltaScale;\n" +
            "uniform float uDeltaZero;\n" +
            "void main() {\n" +
            "    vec3 x10 = texture(uHlgTex, vTex).rgb;\n" +
            "    vec2 g = clamp(vTex, 0.0, 0.99999) * vec2(1920.0, 1080.0);\n" +
            "    ivec2 px = ivec2(floor(g));\n" +
            "    int qx = min(959, px.x >> 1);\n" +
            "    int qy = min(539, px.y >> 1);\n" +
            "    int sub = ((px.y & 1) << 1) | (px.x & 1);\n" +
            "    vec4 dR = texelFetch(uDeltaPack, ivec2(qx * 3,     qy), 0);\n" +
            "    vec4 dG = texelFetch(uDeltaPack, ivec2(qx * 3 + 1, qy), 0);\n" +
            "    vec4 dB = texelFetch(uDeltaPack, ivec2(qx * 3 + 2, qy), 0);\n" +
            "    float dr = (sub == 0) ? dR.r : ((sub == 1) ? dR.g : ((sub == 2) ? dR.b : dR.a));\n" +
            "    float dg = (sub == 0) ? dG.r : ((sub == 1) ? dG.g : ((sub == 2) ? dG.b : dG.a));\n" +
            "    float db = (sub == 0) ? dB.r : ((sub == 1) ? dB.g : ((sub == 2) ? dB.b : dB.a));\n" +
            "    vec3 delta = (vec3(dr, dg, db) * 255.0 - uDeltaZero) * uDeltaScale;\n" +
            "    outColor = vec4(clamp(x10 + uAlpha * delta, 0.0, 1.0), 1.0);\n" +
            "}\n";

    private static final float[] QUAD_POS = {-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f};
    private static final float[] QUAD_TEX_UNIT = {0f, 0f, 1f, 0f, 0f, 1f, 1f, 1f};

    private long nativeHandle = 0L;
    private int fboCurr = 0, fboPrev0 = 0, fboPrev1 = 0;
    private int texCurr = 0, texPrev0 = 0, texPrev1 = 0, texDelta = 0;
    private int pingSlot = 0;
    private boolean coldStart = true;
    private String memInfo = "DISABLED";
    private volatile double lastNpuMs = 0.0;
    private final double[] npuMsOut = new double[1];

    private float deltaScale = DELTA_SCALE;
    private float deltaZero = 128.0f;
    private int progPack = 0, progUpdatePrev = 0, progApply = 0;
    private int pkMvp, pkHlg;
    private int upMvp, upCurr, upDelta, upAlpha, upScale, upZero;
    private int apMvp, apHlg, apDelta, apAlpha, apScale, apZero;

    private final FloatBuffer posBuf;
    private final FloatBuffer texUnitBuf;
    private final float[] identityMvp = new float[16];

    public VideoNpuDenoiserStage() {
        android.opengl.Matrix.setIdentityM(identityMvp, 0);
        posBuf = makeFloatBuf(QUAD_POS);
        texUnitBuf = makeFloatBuf(QUAD_TEX_UNIT);
    }

    private static FloatBuffer makeFloatBuf(float[] a) {
        FloatBuffer fb = ByteBuffer.allocateDirect(a.length * 4)
                .order(ByteOrder.nativeOrder()).asFloatBuffer();
        fb.put(a).position(0);
        return fb;
    }

    /** Must be called on the GL thread with a valid current EGLContext. */
    public boolean init(String nativeLibDir, String modelBinPath) {
        release();
        try {
            nativeHandle = RawPipeNative.nativeVideoDenoiseCreate(nativeLibDir, modelBinPath);
            if (nativeHandle == 0L) {
                Log.w(TAG, "nativeVideoDenoiseCreate returned 0");
                return false;
            }
            int[] h = new int[8];
            if (!RawPipeNative.nativeVideoDenoiseGetGlHandles(nativeHandle, h)) {
                release();
                return false;
            }
            fboCurr = h[0]; fboPrev0 = h[1]; fboPrev1 = h[2];
            texCurr = h[3]; texPrev0 = h[4]; texPrev1 = h[5];
            texDelta = h[6]; pingSlot = h[7];
            memInfo = RawPipeNative.nativeVideoDenoiseGetInfo(nativeHandle);
            double[] dq = new double[2];
            if (RawPipeNative.nativeVideoDenoiseGetDeltaQuant(nativeHandle, dq) && dq[0] > 0.0) {
                deltaScale = (float) dq[0];
                deltaZero = (float) dq[1];
            }

            progPack = buildProgram(VERT_SHADER, PACK_FRAG);
            pkMvp = GLES30.glGetUniformLocation(progPack, "uMvp");
            pkHlg = GLES30.glGetUniformLocation(progPack, "uHlgTex");

            progUpdatePrev = buildProgram(VERT_SHADER, UPDATE_PREV_FRAG);
            upMvp = GLES30.glGetUniformLocation(progUpdatePrev, "uMvp");
            upCurr = GLES30.glGetUniformLocation(progUpdatePrev, "uCurrPack");
            upDelta = GLES30.glGetUniformLocation(progUpdatePrev, "uDeltaPack");
            upAlpha = GLES30.glGetUniformLocation(progUpdatePrev, "uAlpha");
            upScale = GLES30.glGetUniformLocation(progUpdatePrev, "uDeltaScale");
            upZero = GLES30.glGetUniformLocation(progUpdatePrev, "uDeltaZero");

            progApply = buildProgram(VERT_SHADER, UNPACK_APPLY_FRAG);
            apMvp = GLES30.glGetUniformLocation(progApply, "uMvp");
            apHlg = GLES30.glGetUniformLocation(progApply, "uHlgTex");
            apDelta = GLES30.glGetUniformLocation(progApply, "uDeltaPack");
            apAlpha = GLES30.glGetUniformLocation(progApply, "uAlpha");
            apScale = GLES30.glGetUniformLocation(progApply, "uDeltaScale");
            apZero = GLES30.glGetUniformLocation(progApply, "uDeltaZero");

            coldStart = true;
            Log.i(TAG, "VIDEO_NPU_STAGE ready: " + memInfo);
            return true;
        } catch (Throwable t) {
            Log.e(TAG, "VideoNpuDenoiserStage init failed: " + t.getMessage(), t);
            release();
            return false;
        }
    }

    public boolean isReady() { return nativeHandle != 0L; }
    public double getLastNpuMs() { return lastNpuMs; }
    public String getMemInfo() { return memInfo; }
    public void resetTemporal() {
        coldStart = true;
        if (nativeHandle != 0L) RawPipeNative.nativeVideoDenoiseReset(nativeHandle);
    }

    /**
     * Pack 10-bit HLG10 FBO texture -> run HTP v75 denoiser -> update ping-pong history buffer.
     * Leaves texDelta populated for subsequent blitDenoisedToCurrentSurface() calls.
     */
    public boolean processFrame(int hlgFboTexId, float alpha) {
        if (nativeHandle == 0L || hlgFboTexId == 0) return false;

        // 1. Pack hlgFboTex -> fboCurr (2880x540 RGBA8 == [1,540,960,12] NHWC)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fboCurr);
        GLES30.glViewport(0, 0, TEX_W, TEX_H);
        GLES30.glUseProgram(progPack);
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0);
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, hlgFboTexId);
        GLES30.glUniform1i(pkHlg, 0);
        GLES30.glUniformMatrix4fv(pkMvp, 1, false, identityMvp, 0);
        drawQuad(texUnitBuf);
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);

        // 2. Execute HTP v75 W8A8 residual denoiser (zero-copy via AHB DMA-BUF)
        boolean ok = RawPipeNative.nativeVideoDenoiseExecute(nativeHandle, coldStart, npuMsOut);
        if (!ok) return false;
        lastNpuMs = npuMsOut[0];
        coldStart = false;

        // 3. Update next history buffer: prev[1 - ping] = clamp(curr + alpha * delta, 0, 1)
        int nextFbo = (pingSlot == 0) ? fboPrev1 : fboPrev0;
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, nextFbo);
        GLES30.glViewport(0, 0, TEX_W, TEX_H);
        GLES30.glUseProgram(progUpdatePrev);
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0);
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texCurr);
        GLES30.glUniform1i(upCurr, 0);
        GLES30.glActiveTexture(GLES30.GL_TEXTURE1);
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texDelta);
        GLES30.glUniform1i(upDelta, 1);
        GLES30.glUniformMatrix4fv(upMvp, 1, false, identityMvp, 0);
        GLES30.glUniform1f(upAlpha, alpha);
        GLES30.glUniform1f(upScale, deltaScale);
        GLES30.glUniform1f(upZero, deltaZero);
        drawQuad(texUnitBuf);
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);

        pingSlot = RawPipeNative.nativeVideoDenoiseSwapPrev(nativeHandle);
        return true;
    }

    /**
     * Draw full-res 10-bit HLG10 + decoded NPU residual delta to the currently bound EGLSurface.
     */
    public void blitDenoisedToCurrentSurface(int hlgFboTexId, float[] mvp, FloatBuffer texBuf, float alpha) {
        GLES30.glUseProgram(progApply);
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0);
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, hlgFboTexId);
        GLES30.glUniform1i(apHlg, 0);
        GLES30.glActiveTexture(GLES30.GL_TEXTURE1);
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texDelta);
        GLES30.glUniform1i(apDelta, 1);
        GLES30.glUniformMatrix4fv(apMvp, 1, false, mvp, 0);
        GLES30.glUniform1f(apAlpha, alpha);
        GLES30.glUniform1f(apScale, deltaScale);
        GLES30.glUniform1f(apZero, deltaZero);
        drawQuad(texBuf);
    }

    /** Must be called on the GL thread with the owning EGLContext current. */
    public void release() {
        if (progPack != 0) { GLES30.glDeleteProgram(progPack); progPack = 0; }
        if (progUpdatePrev != 0) { GLES30.glDeleteProgram(progUpdatePrev); progUpdatePrev = 0; }
        if (progApply != 0) { GLES30.glDeleteProgram(progApply); progApply = 0; }
        if (nativeHandle != 0L) {
            RawPipeNative.nativeVideoDenoiseDestroy(nativeHandle);
            nativeHandle = 0L;
        }
        fboCurr = fboPrev0 = fboPrev1 = 0;
        texCurr = texPrev0 = texPrev1 = texDelta = 0;
        coldStart = true;
        memInfo = "DISABLED";
    }

    private void drawQuad(FloatBuffer texBuf) {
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
            throw new RuntimeException("VideoNPU shader compile failed: " + log);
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
            throw new RuntimeException("VideoNPU program link failed: " + log);
        }
        return p;
    }
}
