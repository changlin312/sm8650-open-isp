package com.sm8650.openisp.livephoto;

import android.opengl.EGL14;
import android.opengl.EGLConfig;
import android.opengl.EGLContext;
import android.opengl.EGLDisplay;
import android.opengl.EGLExt;
import android.opengl.EGLSurface;
import android.opengl.GLES30;
import android.opengl.GLES31;
import android.opengl.Matrix;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.Process;
import android.util.Log;
import android.view.Surface;

import com.sm8650.openisp.video.VideoNpuDenoiserStage;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.Locale;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Adreno 750 GLES 3.2 Full-Sensor 4:3 Open Gate 10-bit HLG10 Live Photo GPU Pipeline.
 *
 *   - Full 4000x3000 sensor FOV (zero crop -> 100% FOV match with 12MP/27MP Ultra HDR cover).
 *   - Pass 0 (GL_R16F, 4000x3000): MIPI RAW10 unpack + Dynamic 4ch BLC + 17x13 LSC.
 *   - Pass 1 (GL_RGBA16F, 4000x3000): Malvar 5x5 Demosaic (clamped border) + Highlight Recovery
 *     + WB_Cam -> Linear BT.2020 (D65).
 *   - Pass 2 (GL_RGB10_A2, 2560x1920): Supersampled downscale + Chroma-only NR
 *     + BT.2408 calibrated HNCS Soft-Shoulder + BT.2100 HLG OETF.
 *   - Pass 3 (Blit): Continuous HEVC Main10 HLG10 encoder surface (2560x1920) + 10-bit 4:3 Preview.
 */
public final class LiveVideoGlPipeline {
    private static final String TAG = "OpenISP_LiveGL";

    private static final int EGL_RECORDABLE_ANDROID = 0x3142;
    private static final int EGL_GL_COLORSPACE_KHR = 0x309D;
    private static final int EGL_GL_COLORSPACE_BT2020_HLG_EXT = 0x3540;
    private static final int EGL_OPENGL_ES3_BIT_KHR = 0x00000040;
    private static final int EGL_CONTEXT_PRIORITY_LEVEL_IMG = 0x3100;
    private static final int EGL_CONTEXT_PRIORITY_HIGH_IMG = 0x3101;

    private static final String FULLSCREEN_VERT =
            "#version 300 es\n" +
            "layout(location = 0) in vec2 aPos;\n" +
            "layout(location = 1) in vec2 aTex;\n" +
            "uniform mat4 uMvp;\n" +
            "out vec2 vTex;\n" +
            "void main() {\n" +
            "    gl_Position = uMvp * vec4(aPos, 0.0, 1.0);\n" +
            "    vTex = aTex;\n" +
            "}\n";

    private static String buildPass0ComputeShader() {
        return "#version 310 es\n" +
                "layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;\n" +
                "layout(rgba16f, binding = 0) writeonly uniform highp image2D uOutBayer;\n" +
                "uniform highp usampler2D uRawTex;\n" +
                "uniform highp sampler2D uLscTex;\n" +
                "uniform int uIsRaw10;\n" +
                "uniform int uCfaId;\n" +
                "uniform vec4 uBlackLevel;\n" +
                "uniform float uWhiteLevel;\n" +
                "uniform int uHasLsc;\n" +
                "uniform vec2 uSensorSize;\n" +
                "uniform ivec2 uRawSize;\n" +
                "shared float sTile[20][20];\n" +
                "int cfaPhase(int y, int x, int cid) {\n" +
                "    int idx = ((y & 1) << 1) | (x & 1);\n" +
                "    if (cid == 0) { if (idx == 0) return 2; if (idx == 1) return 3; if (idx == 2) return 0; return 1; }\n" +
                "    if (cid == 1) { if (idx == 0) return 0; if (idx == 1) return 1; if (idx == 2) return 2; return 3; }\n" +
                "    if (cid == 2) { if (idx == 0) return 1; if (idx == 1) return 0; if (idx == 2) return 3; return 2; }\n" +
                "    if (idx == 0) return 3; if (idx == 1) return 2; if (idx == 2) return 1; return 0;\n" +
                "}\n" +
                "float fetchLin(int x, int y) {\n" +
                "    uint dn;\n" +
                "    if (uIsRaw10 == 1) {\n" +
                "        int grp = x >> 2;\n" +
                "        int rem = x & 3;\n" +
                "        int bx = grp * 5;\n" +
                "        uint hi = texelFetch(uRawTex, ivec2(bx + rem, y), 0).r;\n" +
                "        uint loByte = texelFetch(uRawTex, ivec2(bx + 4, y), 0).r;\n" +
                "        uint lo = (loByte >> uint(rem * 2)) & 3u;\n" +
                "        dn = (hi << 2u) | lo;\n" +
                "    } else {\n" +
                "        dn = texelFetch(uRawTex, ivec2(x, y), 0).r;\n" +
                "    }\n" +
                "    int ph = cfaPhase(y, x, uCfaId);\n" +
                "    float bl = (ph == 0) ? uBlackLevel.x : ((ph == 1) ? uBlackLevel.y : ((ph == 2) ? uBlackLevel.z : uBlackLevel.w));\n" +
                "    return max(0.0, (float(dn) - bl) / max(1.0, uWhiteLevel - bl));\n" +
                "}\n" +
                "float dpc8nb(float c, float n, float s, float w, float e,\n" +
                "             float nw, float ne, float sw, float se) {\n" +
                "    float mn4 = min(min(n, s), min(w, e));\n" +
                "    float mx4 = max(max(n, s), max(w, e));\n" +
                "    float mn8 = min(mn4, min(min(nw, ne), min(sw, se)));\n" +
                "    float mx8 = max(mx4, max(max(nw, ne), max(sw, se)));\n" +
                "    float med4 = 0.5 * ((n + s + w + e) - mn4 - mx4);\n" +
                "    float thr = max(0.018, 0.85 * (mx8 - mn8) + 0.12 * med4);\n" +
                "    if (c > mx8 + thr || c < mn8 - thr) return med4;\n" +
                "    return c;\n" +
                "}\n" +
                "float dpcAt(int x, int y) {\n" +
                "    return dpc8nb(\n" +
                "        sTile[y][x],\n" +
                "        sTile[y - 2][x], sTile[y + 2][x],\n" +
                "        sTile[y][x - 2], sTile[y][x + 2],\n" +
                "        sTile[y - 2][x - 2], sTile[y - 2][x + 2],\n" +
                "        sTile[y + 2][x - 2], sTile[y + 2][x + 2]);\n" +
                "}\n" +
                "float lscGain(vec4 g, int ph) {\n" +
                "    return max(0.25, (ph == 0) ? g.r : ((ph == 1) ? g.g : ((ph == 2) ? g.b : g.a)));\n" +
                "}\n" +
                "void main() {\n" +
                "    ivec2 base = ivec2(gl_WorkGroupID.xy) * 16 - ivec2(2);\n" +
                "    int lid = int(gl_LocalInvocationIndex);\n" +
                "    for (int i = lid; i < 400; i += 64) {\n" +
                "        int ty = i / 20;\n" +
                "        int tx = i - ty * 20;\n" +
                "        int gx = base.x + tx;\n" +
                "        int gy = base.y + ty;\n" +
                "        int px0 = gx & 1;\n" +
                "        int py0 = gy & 1;\n" +
                "        int cx = clamp(gx, px0, uRawSize.x - 2 + px0);\n" +
                "        int cy = clamp(gy, py0, uRawSize.y - 2 + py0);\n" +
                "        sTile[ty][tx] = fetchLin(cx, cy);\n" +
                "    }\n" +
                "    barrier();\n" +
                "    ivec2 q = ivec2(gl_GlobalInvocationID.xy);\n" +
                "    int gx = q.x * 2;\n" +
                "    int gy = q.y * 2;\n" +
                "    if (gx >= uRawSize.x || gy >= uRawSize.y) return;\n" +
                "    int lx = int(gl_LocalInvocationID.x) * 2 + 2;\n" +
                "    int ly = int(gl_LocalInvocationID.y) * 2 + 2;\n" +
                "    float v00 = dpcAt(lx,     ly);\n" +
                "    float v10 = dpcAt(lx + 1, ly);\n" +
                "    float v01 = dpcAt(lx,     ly + 1);\n" +
                "    float v11 = dpcAt(lx + 1, ly + 1);\n" +
                "    if (uHasLsc == 1) {\n" +
                "        vec2 uv = (vec2(float(gx) + 0.5, float(gy) + 0.5)) / max(uSensorSize, vec2(1.0));\n" +
                "        vec4 g = texture(uLscTex, clamp(uv, 0.0, 1.0));\n" +
                "        v00 *= lscGain(g, cfaPhase(gy,     gx,     uCfaId));\n" +
                "        v10 *= lscGain(g, cfaPhase(gy,     gx + 1, uCfaId));\n" +
                "        v01 *= lscGain(g, cfaPhase(gy + 1, gx,     uCfaId));\n" +
                "        v11 *= lscGain(g, cfaPhase(gy + 1, gx + 1, uCfaId));\n" +
                "    }\n" +
                "    imageStore(uOutBayer, q, vec4(v00, v10, v01, v11));\n" +
                "}\n";
    }

    // Pass 0: Full 4000x3000 MIPI RAW10 (or RAW16) unpack + Dynamic BLC + 17x13 LSC -> GL_R16F
    private static final String PASS0_UNPACK_FRAG =
            "#version 300 es\n" +
            "precision highp float;\n" +
            "precision highp int;\n" +
            "precision highp usampler2D;\n" +
            "out float outLin;\n" +
            "uniform usampler2D uRawTex;\n" +
            "uniform sampler2D uLscTex;\n" +
            "uniform int uIsRaw10;\n" +
            "uniform int uCfaId;\n" +
            "uniform vec4 uBlackLevel;\n" +
            "uniform float uWhiteLevel;\n" +
            "uniform int uHasLsc;\n" +
            "uniform vec2 uSensorSize;\n" +
            "uniform ivec2 uRawSize;\n" +
            "\n" +
            "int cfaPhase(int y, int x, int cid) {\n" +
            "    int idx = ((y & 1) << 1) | (x & 1);\n" +
            "    if (cid == 0) {\n" +
            "        if (idx == 0) return 2; if (idx == 1) return 3; if (idx == 2) return 0; return 1;\n" +
            "    } else if (cid == 1) {\n" +
            "        if (idx == 0) return 0; if (idx == 1) return 1; if (idx == 2) return 2; return 3;\n" +
            "    } else if (cid == 2) {\n" +
            "        if (idx == 0) return 1; if (idx == 1) return 0; if (idx == 2) return 3; return 2;\n" +
            "    } else {\n" +
            "        if (idx == 0) return 3; if (idx == 1) return 2; if (idx == 2) return 1; return 0;\n" +
            "    }\n" +
            "}\n" +
            "\n" +
            "float fetchLin(int x, int y, float bl, float invDenom) {\n" +
            "    uint dn;\n" +
            "    if (uIsRaw10 == 1) {\n" +
            "        int grp = x >> 2;\n" +
            "        int rem = x & 3;\n" +
            "        int bx = grp * 5;\n" +
            "        uint hi = texelFetch(uRawTex, ivec2(bx + rem, y), 0).r;\n" +
            "        uint loByte = texelFetch(uRawTex, ivec2(bx + 4, y), 0).r;\n" +
            "        uint lo = (loByte >> uint(rem * 2)) & 3u;\n" +
            "        dn = (hi << 2u) | lo;\n" +
            "    } else {\n" +
            "        dn = texelFetch(uRawTex, ivec2(x, y), 0).r;\n" +
            "    }\n" +
            "    return max(0.0, (float(dn) - bl) * invDenom);\n" +
            "}\n" +
            "\n" +
            "float dpc8nb(float c, float n, float s, float w, float e,\n" +
            "             float nw, float ne, float sw, float se) {\n" +
            "    float mn4 = min(min(n, s), min(w, e));\n" +
            "    float mx4 = max(max(n, s), max(w, e));\n" +
            "    float mn8 = min(mn4, min(min(nw, ne), min(sw, se)));\n" +
            "    float mx8 = max(mx4, max(max(nw, ne), max(sw, se)));\n" +
            "    float med4 = 0.5 * ((n + s + w + e) - mn4 - mx4);\n" +
            "    float thr = max(0.018, 0.85 * (mx8 - mn8) + 0.12 * med4);\n" +
            "    if (c > mx8 + thr || c < mn8 - thr) return med4;\n" +
            "    return c;\n" +
            "}\n" +
            "\n" +
            "void main() {\n" +
            "    ivec2 p = ivec2(gl_FragCoord.xy);\n" +
            "    int ph = cfaPhase(p.y, p.x, uCfaId);\n" +
            "    float bl = (ph == 0) ? uBlackLevel.x : ((ph == 1) ? uBlackLevel.y : ((ph == 2) ? uBlackLevel.z : uBlackLevel.w));\n" +
            "    float invDenom = 1.0 / max(1.0, uWhiteLevel - bl);\n" +
            "    float c = fetchLin(p.x, p.y, bl, invDenom);\n" +
            "    int py0 = p.y & 1;\n" +
            "    int px0 = p.x & 1;\n" +
            "    int ym = max(py0, p.y - 2);\n" +
            "    int yp = min(uRawSize.y - 2 + py0, p.y + 2);\n" +
            "    int xm = max(px0, p.x - 2);\n" +
            "    int xp = min(uRawSize.x - 2 + px0, p.x + 2);\n" +
            "    float v = dpc8nb(\n" +
            "        c,\n" +
            "        fetchLin(p.x, ym, bl, invDenom), fetchLin(p.x, yp, bl, invDenom),\n" +
            "        fetchLin(xm, p.y, bl, invDenom), fetchLin(xp, p.y, bl, invDenom),\n" +
            "        fetchLin(xm, ym, bl, invDenom), fetchLin(xp, ym, bl, invDenom),\n" +
            "        fetchLin(xm, yp, bl, invDenom), fetchLin(xp, yp, bl, invDenom));\n" +
            "    if (uHasLsc == 1) {\n" +
            "        vec2 uv = vec2(p) / max(uSensorSize, vec2(1.0));\n" +
            "        vec4 g = texture(uLscTex, clamp(uv, 0.0, 1.0));\n" +
            "        float lsc = (ph == 0) ? g.r : ((ph == 1) ? g.g : ((ph == 2) ? g.b : g.a));\n" +
            "        v *= max(0.25, lsc);\n" +
            "    }\n" +
            "    outLin = v;\n" +
            "}\n";

    // Fused Half-Res Pass (for Photo Preview when outW<=rawW/2 & outH<=rawH/2):
    // Directly reads each 2x2 Bayer quad from uRawTex -> BLC + LSC + WB + Highlight Recovery -> Linear BT.2020.
    // Eliminates Pass 0 completely and cuts Pass 1 shading & RGBA16F bandwidth by 4x with identical color science.
    private static final String PASS1_HALF_DEMOSAIC_FRAG =
            "#version 300 es\n" +
            "precision highp float;\n" +
            "precision highp int;\n" +
            "precision highp usampler2D;\n" +
            "out vec4 outBt2020;\n" +
            "uniform usampler2D uRawTex;\n" +
            "uniform sampler2D uLscTex;\n" +
            "uniform int uIsRaw10;\n" +
            "uniform int uCfaId;\n" +
            "uniform vec4 uBlackLevel;\n" +
            "uniform float uWhiteLevel;\n" +
            "uniform int uHasLsc;\n" +
            "uniform vec2 uSensorSize;\n" +
            "uniform ivec2 uRawSize;\n" +
            "uniform vec3 uWbGains;\n" +
            "uniform mat3 uCamToBt2020;\n" +
            "\n" +
            "uint fetchDn(int x, int y) {\n" +
            "    if (uIsRaw10 == 1) {\n" +
            "        int grp = x >> 2;\n" +
            "        int rem = x & 3;\n" +
            "        int bx = grp * 5;\n" +
            "        uint hi = texelFetch(uRawTex, ivec2(bx + rem, y), 0).r;\n" +
            "        uint loByte = texelFetch(uRawTex, ivec2(bx + 4, y), 0).r;\n" +
            "        uint lo = (loByte >> uint(rem * 2)) & 3u;\n" +
            "        return (hi << 2u) | lo;\n" +
            "    }\n" +
            "    return texelFetch(uRawTex, ivec2(x, y), 0).r;\n" +
            "}\n" +
            "\n" +
            "float dpc8nb(float c, float n, float s, float w, float e,\n" +
            "             float nw, float ne, float sw, float se) {\n" +
            "    float mn4 = min(min(n, s), min(w, e));\n" +
            "    float mx4 = max(max(n, s), max(w, e));\n" +
            "    float mn8 = min(mn4, min(min(nw, ne), min(sw, se)));\n" +
            "    float mx8 = max(mx4, max(max(nw, ne), max(sw, se)));\n" +
            "    float med4 = 0.5 * ((n + s + w + e) - mn4 - mx4);\n" +
            "    float thr = max(0.018, 0.85 * (mx8 - mn8) + 0.12 * med4);\n" +
            "    if (c > mx8 + thr || c < mn8 - thr) return med4;\n" +
            "    return c;\n" +
            "}\n" +
            "\n" +
            "float sampleDpc(int x, int y, float bl, float invDenom) {\n" +
            "    float c = max(0.0, (float(fetchDn(x, y)) - bl) * invDenom);\n" +
            "    int py0 = y & 1;\n" +
            "    int px0 = x & 1;\n" +
            "    int ym = max(py0, y - 2);\n" +
            "    int yp = min(uRawSize.y - 2 + py0, y + 2);\n" +
            "    int xm = max(px0, x - 2);\n" +
            "    int xp = min(uRawSize.x - 2 + px0, x + 2);\n" +
            "    return dpc8nb(\n" +
            "        c,\n" +
            "        max(0.0, (float(fetchDn(x, ym)) - bl) * invDenom),\n" +
            "        max(0.0, (float(fetchDn(x, yp)) - bl) * invDenom),\n" +
            "        max(0.0, (float(fetchDn(xm, y)) - bl) * invDenom),\n" +
            "        max(0.0, (float(fetchDn(xp, y)) - bl) * invDenom),\n" +
            "        max(0.0, (float(fetchDn(xm, ym)) - bl) * invDenom),\n" +
            "        max(0.0, (float(fetchDn(xp, ym)) - bl) * invDenom),\n" +
            "        max(0.0, (float(fetchDn(xm, yp)) - bl) * invDenom),\n" +
            "        max(0.0, (float(fetchDn(xp, yp)) - bl) * invDenom));\n" +
            "}\n" +
            "\n" +
            "void main() {\n" +
            "    ivec2 q = ivec2(gl_FragCoord.xy);\n" +
            "    int bx = q.x * 2;\n" +
            "    int by = q.y * 2;\n" +
            "    ivec2 pR, pGr, pGb, pB;\n" +
            "    if (uCfaId == 0) { pGb = ivec2(bx, by); pB = ivec2(bx + 1, by); pR = ivec2(bx, by + 1); pGr = ivec2(bx + 1, by + 1); }\n" +
            "    else if (uCfaId == 1) { pR = ivec2(bx, by); pGr = ivec2(bx + 1, by); pGb = ivec2(bx, by + 1); pB = ivec2(bx + 1, by + 1); }\n" +
            "    else if (uCfaId == 2) { pGr = ivec2(bx, by); pR = ivec2(bx + 1, by); pB = ivec2(bx, by + 1); pGb = ivec2(bx + 1, by + 1); }\n" +
            "    else { pB = ivec2(bx, by); pGb = ivec2(bx + 1, by); pGr = ivec2(bx, by + 1); pR = ivec2(bx + 1, by + 1); }\n" +
            "    float rCam  = sampleDpc(pR.x,  pR.y,  uBlackLevel.x, 1.0 / max(1.0, uWhiteLevel - uBlackLevel.x));\n" +
            "    float grCam = sampleDpc(pGr.x, pGr.y, uBlackLevel.y, 1.0 / max(1.0, uWhiteLevel - uBlackLevel.y));\n" +
            "    float gbCam = sampleDpc(pGb.x, pGb.y, uBlackLevel.z, 1.0 / max(1.0, uWhiteLevel - uBlackLevel.z));\n" +
            "    float bCam  = sampleDpc(pB.x,  pB.y,  uBlackLevel.w, 1.0 / max(1.0, uWhiteLevel - uBlackLevel.w));\n" +
            "    vec3 lscRgb = vec3(1.0);\n" +
            "    if (uHasLsc == 1) {\n" +
            "        vec2 uv = (vec2(bx, by) + vec2(0.5)) / max(uSensorSize, vec2(1.0));\n" +
            "        vec4 g = texture(uLscTex, clamp(uv, 0.0, 1.0));\n" +
            "        float lr = max(0.25, g.r);\n" +
            "        float lgr = max(0.25, g.g);\n" +
            "        float lgb = max(0.25, g.b);\n" +
            "        float lb = max(0.25, g.a);\n" +
            "        rCam *= lr; grCam *= lgr; gbCam *= lgb; bCam *= lb;\n" +
            "        lscRgb = vec3(lr, 0.5 * (lgr + lgb), lb);\n" +
            "    }\n" +
            "    vec3 rgbWb = vec3(rCam, 0.5 * (grCam + gbCam), bCam) * uWbGains;\n" +
            "    float maxWb = max(rgbWb.r, max(rgbWb.g, rgbWb.b));\n" +
            "    if (maxWb > 0.85) {\n" +
            "        vec3 pre = (rgbWb / max(uWbGains, vec3(1e-4))) / lscRgb;\n" +
            "        float cr = smoothstep(0.92, 0.985, pre.r);\n" +
            "        float cg = smoothstep(0.92, 0.985, pre.g);\n" +
            "        float cb = smoothstep(0.92, 0.985, pre.b);\n" +
            "        if (cr > 0.0 || cg > 0.0 || cb > 0.0) {\n" +
            "            float maxCh = maxWb;\n" +
            "            float cAll = min(cr, min(cg, cb));\n" +
            "            float rRec = rgbWb.r, gRec = rgbWb.g, bRec = rgbWb.b;\n" +
            "            if (cg > 0.0) {\n" +
            "                float gMid = max(rgbWb.g, 0.5 * (rgbWb.r + rgbWb.b));\n" +
            "                gRec = mix(rgbWb.g, mix(gMid, maxCh, max(cr, cb)), cg);\n" +
            "            }\n" +
            "            if (cr > 0.0) {\n" +
            "                float rTgt = max(rgbWb.r, mix(max(gRec, rgbWb.b), maxCh, cb));\n" +
            "                rRec = mix(rgbWb.r, rTgt, cr);\n" +
            "            }\n" +
            "            if (cb > 0.0) {\n" +
            "                float bTgt = max(rgbWb.b, mix(max(gRec, rgbWb.r), maxCh, cr));\n" +
            "                bRec = mix(rgbWb.b, bTgt, cb);\n" +
            "            }\n" +
            "            if (cAll > 0.0) {\n" +
            "                float wl = max(rRec, max(gRec, bRec));\n" +
            "                rRec = mix(rRec, wl, cAll); gRec = mix(gRec, wl, cAll); bRec = mix(bRec, wl, cAll);\n" +
            "            }\n" +
            "            rgbWb = vec3(rRec, gRec, bRec);\n" +
            "        }\n" +
            "    }\n" +
            "    vec3 bt2020 = max(uCamToBt2020 * rgbWb, vec3(0.0));\n" +
            "    outBt2020 = vec4(bt2020, 1.0);\n" +
            "}\n";

    // Pass 1: Full 4000x3000 Malvar 5x5 Demosaic + Highlight Recovery + WB_Cam -> Linear BT.2020 (D65)
    private static String buildPass1DemosaicShader(boolean bayerIsQuad) {
        String tapBody = bayerIsQuad
                ? "    ivec2 cp = clamp(p, ivec2(0), uMaxCoord);\n" +
                  "    vec4 q = texelFetch(uBayerTex, cp >> 1, 0);\n" +
                  "    int sel = ((cp.y & 1) << 1) | (cp.x & 1);\n" +
                  "    return (sel == 0) ? q.r : ((sel == 1) ? q.g : ((sel == 2) ? q.b : q.a));\n"
                : "    return texelFetch(uBayerTex, clamp(p, ivec2(0), uMaxCoord), 0).r;\n";
        return "#version 300 es\n" +
            "precision highp float;\n" +
            "precision highp int;\n" +
            "out vec4 outBt2020;\n" +
            "uniform sampler2D uBayerTex;\n" +
            "uniform sampler2D uLscTex;\n" +
            "uniform int uCfaId;\n" +
            "uniform int uHasLsc;\n" +
            "uniform ivec2 uMaxCoord;\n" +
            "uniform vec2 uSensorSize;\n" +
            "uniform vec3 uWbGains;\n" +
            "uniform mat3 uCamToBt2020;\n" +
            "\n" +
            "int cfaPhase(int y, int x, int cid) {\n" +
            "    int idx = ((y & 1) << 1) | (x & 1);\n" +
            "    if (cid == 0) {\n" +
            "        if (idx == 0) return 2; if (idx == 1) return 3; if (idx == 2) return 0; return 1;\n" +
            "    } else if (cid == 1) {\n" +
            "        if (idx == 0) return 0; if (idx == 1) return 1; if (idx == 2) return 2; return 3;\n" +
            "    } else if (cid == 2) {\n" +
            "        if (idx == 0) return 1; if (idx == 1) return 0; if (idx == 2) return 3; return 2;\n" +
            "    } else {\n" +
            "        if (idx == 0) return 3; if (idx == 1) return 2; if (idx == 2) return 1; return 0;\n" +
            "    }\n" +
            "}\n" +
            "\n" +
            "float tap(ivec2 p) {\n" +
            tapBody +
            "}\n" +
            "\n" +
            "void main() {\n" +
            "    ivec2 p = ivec2(gl_FragCoord.xy);\n" +
            "    float C  = tap(p);\n" +
            "    float N  = tap(p + ivec2( 0, -1));\n" +
            "    float S  = tap(p + ivec2( 0,  1));\n" +
            "    float W  = tap(p + ivec2(-1,  0));\n" +
            "    float E  = tap(p + ivec2( 1,  0));\n" +
            "    float NN = tap(p + ivec2( 0, -2));\n" +
            "    float SS = tap(p + ivec2( 0,  2));\n" +
            "    float WW = tap(p + ivec2(-2,  0));\n" +
            "    float EE = tap(p + ivec2( 2,  0));\n" +
            "    float NW = tap(p + ivec2(-1, -1));\n" +
            "    float NE = tap(p + ivec2( 1, -1));\n" +
            "    float SW = tap(p + ivec2(-1,  1));\n" +
            "    float SE = tap(p + ivec2( 1,  1));\n" +
            "\n" +
            "    int ph = cfaPhase(p.y, p.x, uCfaId);\n" +
            "    float rCam, gCam, bCam;\n" +
            "    if (ph == 0) {\n" +
            "        rCam = C;\n" +
            "        gCam = (4.0 * C + 2.0 * (N + S + E + W) - (NN + SS + EE + WW)) * 0.125;\n" +
            "        bCam = (12.0 * C + 4.0 * (NW + NE + SW + SE) - 3.0 * (NN + SS + EE + WW)) * 0.0625;\n" +
            "    } else if (ph == 1) {\n" +
            "        gCam = C;\n" +
            "        rCam = (10.0 * C + 8.0 * (W + E) - 2.0 * (NW + NE + SW + SE + WW + EE) + (NN + SS)) * 0.0625;\n" +
            "        bCam = (10.0 * C + 8.0 * (N + S) - 2.0 * (NW + NE + SW + SE + NN + SS) + (WW + EE)) * 0.0625;\n" +
            "    } else if (ph == 2) {\n" +
            "        gCam = C;\n" +
            "        rCam = (10.0 * C + 8.0 * (N + S) - 2.0 * (NW + NE + SW + SE + NN + SS) + (WW + EE)) * 0.0625;\n" +
            "        bCam = (10.0 * C + 8.0 * (W + E) - 2.0 * (NW + NE + SW + SE + WW + EE) + (NN + SS)) * 0.0625;\n" +
            "    } else {\n" +
            "        bCam = C;\n" +
            "        gCam = (4.0 * C + 2.0 * (N + S + E + W) - (NN + SS + EE + WW)) * 0.125;\n" +
            "        rCam = (12.0 * C + 4.0 * (NW + NE + SW + SE) - 3.0 * (NN + SS + EE + WW)) * 0.0625;\n" +
            "    }\n" +
            "\n" +
            "    vec3 rgbWb = max(vec3(rCam, gCam, bCam), vec3(0.0)) * uWbGains;\n" +
            "    float maxWb = max(rgbWb.r, max(rgbWb.g, rgbWb.b));\n" +
            "    if (maxWb > 0.85) {\n" +
            "        vec3 invLsc = vec3(1.0);\n" +
            "        if (uHasLsc == 1) {\n" +
            "            vec2 uv = vec2(p) / max(uSensorSize, vec2(1.0));\n" +
            "            vec4 g = texture(uLscTex, clamp(uv, 0.0, 1.0));\n" +
            "            invLsc = 1.0 / max(vec3(g.r, 0.5 * (g.g + g.b), g.a), vec3(0.25));\n" +
            "        }\n" +
            "        vec3 pre = (rgbWb / max(uWbGains, vec3(1e-4))) * invLsc;\n" +
            "        float cr = smoothstep(0.92, 0.985, pre.r);\n" +
            "        float cg = smoothstep(0.92, 0.985, pre.g);\n" +
            "        float cb = smoothstep(0.92, 0.985, pre.b);\n" +
            "        if (cr > 0.0 || cg > 0.0 || cb > 0.0) {\n" +
            "            float maxCh = maxWb;\n" +
            "            float cAll = min(cr, min(cg, cb));\n" +
            "            float rRec = rgbWb.r, gRec = rgbWb.g, bRec = rgbWb.b;\n" +
            "            if (cg > 0.0) {\n" +
            "                float gMid = max(rgbWb.g, 0.5 * (rgbWb.r + rgbWb.b));\n" +
            "                gRec = mix(rgbWb.g, mix(gMid, maxCh, max(cr, cb)), cg);\n" +
            "            }\n" +
            "            if (cr > 0.0) {\n" +
            "                float rTgt = max(rgbWb.r, mix(max(gRec, rgbWb.b), maxCh, cb));\n" +
            "                rRec = mix(rgbWb.r, rTgt, cr);\n" +
            "            }\n" +
            "            if (cb > 0.0) {\n" +
            "                float bTgt = max(rgbWb.b, mix(max(gRec, rgbWb.r), maxCh, cr));\n" +
            "                bRec = mix(rgbWb.b, bTgt, cb);\n" +
            "            }\n" +
            "            if (cAll > 0.0) {\n" +
            "                float wl = max(rRec, max(gRec, bRec));\n" +
            "                rRec = mix(rRec, wl, cAll); gRec = mix(gRec, wl, cAll); bRec = mix(bRec, wl, cAll);\n" +
            "            }\n" +
            "            rgbWb = vec3(rRec, gRec, bRec);\n" +
            "        }\n" +
            "    }\n" +
            "\n" +
            "    vec3 bt2020 = max(uCamToBt2020 * rgbWb, vec3(0.0));\n" +
            "    outBt2020 = vec4(bt2020, 1.0);\n" +
            "}\n";
    }

    // Pass 2 (2560x1920): Edge-aware Chroma-only NR + BT.2408 HNCS Soft-Shoulder + BT.2100 HLG OETF
    private static final String PASS2_DEVELOP_HLG_FRAG =
            "#version 300 es\n" +
            "precision highp float;\n" +
            "in vec2 vTex;\n" +
            "out vec4 outHlg;\n" +
            "uniform sampler2D uLinBt2020Tex;\n" +
            "uniform vec2 uTexelSize;\n" +
            "uniform float uExposureGain;\n" +
            "uniform float uChromaNr;\n" +
            "uniform float uSatScale;\n" +
            "uniform float uVibrance;\n" +
            "uniform int uLdcEnable;\n" +
            "uniform vec2 uLdcSensorSize;\n" +
            "\n" +
            "vec2 applyUwLdc(vec2 uv) {\n" +
            "    if (uLdcEnable == 0) return uv;\n" +
            "    vec2 uS = uv * uLdcSensorSize;\n" +
            "    vec2 xn = (uS - vec2(2117.67, 1558.68)) / (0.985 * vec2(1921.73, 1922.49));\n" +
            "    float r2 = dot(xn, xn);\n" +
            "    float r4 = r2 * r2;\n" +
            "    float r6 = r4 * r2;\n" +
            "    float rad = (1.0 - 2.234250 * r2 + 2.310043 * r4 - 0.331342 * r6)\n" +
            "              / max(0.1, 1.0 - 2.180980 * r2 + 2.187322 * r4 - 0.236779 * r6);\n" +
            "    vec2 sS = vec2(2117.67, 1558.68) + vec2(1921.73, 1922.49) * xn * rad;\n" +
            "    return clamp(sS / max(uLdcSensorSize, vec2(1.0)), 0.0, 1.0);\n" +
            "}\n" +
            "\n" +
            "const vec3 BT2020_Y = vec3(0.2627, 0.6780, 0.0593);\n" +
            "const float HLG_A = 0.17883277;\n" +
            "const float HLG_B = 0.28466892;\n" +
            "const float HLG_C = 0.55991073;\n" +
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
            "// Calibrated BT.2408 HLG10 curve (matches RawVideoGlPipeline & Photo OLED brightness)\n" +
            "float hncsRawToHlgLinear(float x) {\n" +
            "    if (x <= 0.0) return 0.0;\n" +
            "    const float xPivot = 0.082;\n" +
            "    const float gammaS = 1.12;\n" +
            "    float xs = xPivot * pow(max(x, 1e-6) / xPivot, gammaS);\n" +
            "    const float k = 0.25;\n" +
            "    if (xs <= k) return xs;\n" +
            "    float head = 1.0 - k;\n" +
            "    float t = xs - k;\n" +
            "    return k + head * (t / (t + head));\n" +
            "}\n" +
            "\n" +
            "void main() {\n" +
            "    vec2 uv = applyUwLdc(vTex);\n" +
            "    vec3 c0 = texture(uLinBt2020Tex, uv).rgb * uExposureGain;\n" +
            "\n" +
            "    if (uChromaNr > 0.01) {\n" +
            "        vec3 p0 = sqrt(max(c0, vec3(0.0)));\n" +
            "        float y0 = dot(p0, BT2020_Y);\n" +
            "        vec3 ch0 = p0 - vec3(y0);\n" +
            "        vec2 dx = vec2(uTexelSize.x, 0.0);\n" +
            "        vec2 dy = vec2(0.0, uTexelSize.y);\n" +
            "        vec3 pL = sqrt(max(texture(uLinBt2020Tex, uv - dx).rgb * uExposureGain, vec3(0.0)));\n" +
            "        vec3 pR = sqrt(max(texture(uLinBt2020Tex, uv + dx).rgb * uExposureGain, vec3(0.0)));\n" +
            "        vec3 pU = sqrt(max(texture(uLinBt2020Tex, uv - dy).rgb * uExposureGain, vec3(0.0)));\n" +
            "        vec3 pD = sqrt(max(texture(uLinBt2020Tex, uv + dy).rgb * uExposureGain, vec3(0.0)));\n" +
            "        float yL = dot(pL, BT2020_Y), yR = dot(pR, BT2020_Y);\n" +
            "        float yU = dot(pU, BT2020_Y), yD = dot(pD, BT2020_Y);\n" +
            "        float invSig = 1.0 / (0.035 * 0.035);\n" +
            "        float wL = exp(-(yL - y0) * (yL - y0) * invSig);\n" +
            "        float wR = exp(-(yR - y0) * (yR - y0) * invSig);\n" +
            "        float wU = exp(-(yU - y0) * (yU - y0) * invSig);\n" +
            "        float wD = exp(-(yD - y0) * (yD - y0) * invSig);\n" +
            "        float wSum = 1.0 + wL + wR + wU + wD;\n" +
            "        vec3 chAvg = (ch0 + wL*(pL - vec3(yL)) + wR*(pR - vec3(yR)) + wU*(pU - vec3(yU)) + wD*(pD - vec3(yD))) / wSum;\n" +
            "        vec3 pClean = max(vec3(y0) + mix(ch0, chAvg, uChromaNr), vec3(0.0));\n" +
            "        c0 = pClean * pClean;\n" +
            "    }\n" +
            "\n" +
            "    float yLin = max(dot(c0, BT2020_Y), 1e-6);\n" +
            "    float yMapped = hncsRawToHlgLinear(yLin);\n" +
            "    vec3 rgbLum = c0 * (yMapped / yLin);\n" +
            "    vec3 rgbCh = vec3(hncsRawToHlgLinear(c0.r), hncsRawToHlgLinear(c0.g), hncsRawToHlgLinear(c0.b));\n" +
            "    vec3 rgb = mix(rgbLum, rgbCh, 0.26);\n" +
            "\n" +
            "    // Match Photo Stage-3 base midtone saturation + skin-tone restraint\n" +
            "    float yCur = max(dot(rgb, BT2020_Y), 1e-6);\n" +
            "    float mx = max(rgb.r, max(rgb.g, rgb.b));\n" +
            "    float mn = min(rgb.r, min(rgb.g, rgb.b));\n" +
            "    float chroma = (mx > 1e-4) ? ((mx - mn) / mx) : 0.0;\n" +
            "    float baseTone = smoothstep(0.015, 0.07, yCur) * (1.0 - smoothstep(0.30, 0.65, yCur));\n" +
            "    float baseBoost = (0.035 + 0.035 * (1.0 - smoothstep(0.45, 0.88, chroma))) * baseTone;\n" +
            "    if (rgb.r > rgb.g && rgb.g > rgb.b && chroma < 0.55) {\n" +
            "        float hRg = (rgb.r - rgb.g) / max(1e-4, rgb.r - rgb.b);\n" +
            "        if (hRg >= 0.25 && hRg <= 0.55) baseBoost *= 0.78;\n" +
            "    }\n" +
            "    float highSatDamp = 1.0 - 0.10 * smoothstep(0.55, 0.95, chroma);\n" +
            "    float hiDesat = 1.0 - 0.22 * smoothstep(0.28, 0.80, yCur);\n" +
            "    float effSat = (uSatScale + baseBoost) * highSatDamp * hiDesat;\n" +
            "    rgb = max(vec3(0.0), vec3(yCur) + (rgb - vec3(yCur)) * effSat);\n" +
            "\n" +
            "    if (uVibrance > 0.001) {\n" +
            "        float yv = max(dot(rgb, BT2020_Y), 1e-6);\n" +
            "        float mxv = max(rgb.r, max(rgb.g, rgb.b));\n" +
            "        float mnv = min(rgb.r, min(rgb.g, rgb.b));\n" +
            "        float chv = (mxv > 1e-4) ? ((mxv - mnv) / mxv) : 0.0;\n" +
            "        float mutedW = 1.0 - smoothstep(0.15, 0.85, chv);\n" +
            "        float toneW = smoothstep(0.01, 0.06, yv) * (1.0 - smoothstep(0.28, 0.72, yv));\n" +
            "        float skinGuard = 1.0;\n" +
            "        if (rgb.r > rgb.g && rgb.g > rgb.b && chv < 0.58) {\n" +
            "            float hueRg = (rgb.r - rgb.g) / max(1e-4, rgb.r - rgb.b);\n" +
            "            if (hueRg >= 0.22 && hueRg <= 0.58) skinGuard = 0.55;\n" +
            "        }\n" +
            "        float sMax = 1.0 + uVibrance * 0.65 * (0.35 + 0.65 * mutedW) * toneW * skinGuard;\n" +
            "        if (rgb.r < yv - 1e-5) sMax = min(sMax, yv / (yv - rgb.r));\n" +
            "        else if (rgb.r > yv + 1e-5) sMax = min(sMax, (1.0 - yv) / (rgb.r - yv));\n" +
            "        if (rgb.g < yv - 1e-5) sMax = min(sMax, yv / (yv - rgb.g));\n" +
            "        else if (rgb.g > yv + 1e-5) sMax = min(sMax, (1.0 - yv) / (rgb.g - yv));\n" +
            "        if (rgb.b < yv - 1e-5) sMax = min(sMax, yv / (yv - rgb.b));\n" +
            "        else if (rgb.b > yv + 1e-5) sMax = min(sMax, (1.0 - yv) / (rgb.b - yv));\n" +
            "        float sSafe = max(1.0, sMax);\n" +
            "        rgb = vec3(yv) + (rgb - vec3(yv)) * sSafe;\n" +
            "    }\n" +
            "\n" +
            "    // Restrained yellow-wood purity (anti-green tint in pale yellow wood grain)\n" +
            "    if (rgb.r > rgb.b && rgb.g > rgb.b) {\n" +
            "        float yw = dot(rgb, BT2020_Y);\n" +
            "        float mxw = max(rgb.r, rgb.g);\n" +
            "        float chw = (mxw > 1e-4) ? ((mxw - rgb.b) / mxw) : 0.0;\n" +
            "        float grR = rgb.g / max(rgb.r, 1e-4);\n" +
            "        float wWood = smoothstep(0.86, 0.94, grR) * (1.0 - smoothstep(1.02, 1.10, grR))\n" +
            "                    * smoothstep(0.06, 0.16, chw) * (1.0 - smoothstep(0.45, 0.65, chw))\n" +
            "                    * smoothstep(0.02, 0.07, yw) * (1.0 - smoothstep(0.32, 0.60, yw));\n" +
            "        rgb.g = max(rgb.b, rgb.g - 0.022 * wWood * (min(rgb.r, rgb.g) - rgb.b));\n" +
            "    }\n" +
            "\n" +
            "    // Restrained light cyan-blue clarity + targeted aqua hue rotation (blue-cyan -> green-cyan)\n" +
            "    if (rgb.b > rgb.r && rgb.g > rgb.r) {\n" +
            "        float yc = dot(rgb, BT2020_Y);\n" +
            "        float mxc = max(rgb.g, rgb.b);\n" +
            "        float chc = (mxc > 1e-4) ? ((mxc - rgb.r) / mxc) : 0.0;\n" +
            "        float cbBal = min(rgb.g - rgb.r, rgb.b - rgb.r) / max(mxc - rgb.r, 1e-4);\n" +
            "        float wCyan = smoothstep(0.08, 0.22, chc) * (1.0 - smoothstep(0.75, 0.95, chc))\n" +
            "                    * smoothstep(0.12, 0.45, cbBal)\n" +
            "                    * smoothstep(0.03, 0.09, yc) * (1.0 - smoothstep(0.35, 0.62, yc));\n" +
            "        float wAqua = wCyan * smoothstep(0.80, 1.02, rgb.b / max(rgb.g, 1e-4));\n" +
            "        float span = rgb.b - rgb.r;\n" +
            "        rgb.g = min(1.0, rgb.g + 0.084 * wAqua * span);\n" +
            "        rgb.b = max(rgb.r, rgb.b - 0.114 * wAqua * span);\n" +
            "        float mxc2 = max(rgb.g, rgb.b);\n" +
            "        float lift = 1.0 + (0.045 + 0.035 * uVibrance) * wCyan;\n" +
            "        rgb *= min(lift, 1.0 / max(mxc2, 1e-4));\n" +
            "    }\n" +
            "\n" +
            "    outHlg = vec4(linearToHlg(rgb), 1.0);\n" +
            "}\n";

    private static final String PASS3_BLIT_FRAG =
            "#version 300 es\n" +
            "precision highp float;\n" +
            "in vec2 vTex;\n" +
            "out vec4 outColor;\n" +
            "uniform sampler2D uHlgTex;\n" +
            "void main() {\n" +
            "    outColor = vec4(texture(uHlgTex, vTex).rgb, 1.0);\n" +
            "}\n";

    private static final float[] QUAD_POS = {-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f};
    private static final float[] QUAD_TEX_UNIT = {0f, 0f, 1f, 0f, 0f, 1f, 1f, 1f};
    private static final float[] QUAD_TEX_FLIP_Y = {0f, 1f, 1f, 1f, 0f, 0f, 1f, 0f};

    private final int outW;
    private final int outH;
    private final int rawW;
    private final int rawH;
    private final boolean isRaw10;
    private final int cfaId;
    private final int sensorOrientationDeg;
    private final boolean isFrontCamera;
    private final boolean uwLdcEnabled;
    private final int rawUploadW;
    private final boolean halfResDemosaic;
    private final int rgbW;
    private final int rgbH;

    private HandlerThread glThread;
    private Handler glHandler;
    private final AtomicInteger inFlight = new AtomicInteger(0);
    private static final int MAX_IN_FLIGHT = 2;

    private EGLDisplay eglDisplay = EGL14.EGL_NO_DISPLAY;
    private EGLContext eglContext = EGL14.EGL_NO_CONTEXT;
    private EGLConfig eglConfig10;
    private EGLSurface pbufferSurface = EGL14.EGL_NO_SURFACE;
    private EGLSurface previewEglSurface = EGL14.EGL_NO_SURFACE;
    private EGLSurface encoderEglSurface = EGL14.EGL_NO_SURFACE;
    private boolean isTenBitConfig = false;
    private boolean hasHlgColorspaceExt = false;
    private boolean hasHighPriorityCtx = false;
    private long lastPreviewSwapNs = 0L;

    private int progPass0 = 0, progPass0Cs = 0, progPass1 = 0, progPass1Half = 0, progPass2 = 0, progPass3 = 0;
    private int bayerImgFmt = GLES30.GL_R16F;
    private String pass0Mode = "FRAG_FALLBACK";
    private int c0RawTex, c0LscTex, c0IsRaw10, c0CfaId, c0Bl, c0Wl, c0HasLsc, c0SensorSize, c0RawSize;
    private int rawTex = 0, lscTex = 0, bayerLinTex = 0, rgbLinTex = 0, hlgOutTex = 0;
    private int fboBayer = 0, fboRgb = 0, fboHlg = 0;
    private int lscTexW = 0, lscTexH = 0;

    private int p0Mvp, p0RawTex, p0LscTex, p0IsRaw10, p0CfaId, p0Bl, p0Wl, p0HasLsc, p0SensorSize, p0RawSize;
    private int p1Mvp, p1BayerTex, p1LscTex, p1CfaId, p1HasLsc, p1MaxCoord, p1SensorSize, p1Wb, p1Ccm;
    private int phMvp, phRawTex, phLscTex, phIsRaw10, phCfaId, phBl, phWl, phHasLsc, phSensorSize, phRawSize, phWb, phCcm;
    private int p2Mvp, p2LinTex, p2TexelSize, p2ExpGain, p2ChromaNr, p2SatScale, p2Vibrance, p2LdcEnable, p2LdcSensorSize;
    private int p3Mvp, p3HlgTex;

    private final FloatBuffer posBuf;
    private final FloatBuffer texUnitBuf;
    private final FloatBuffer texFlipBuf;
    private final float[] identityMvp = new float[16];
    private final float[] colMajorCcm = new float[9];
    private final float[] prevMvp = new float[16];
    private final int[] surfSize = new int[2];
    private final float[][] blSlots = new float[MAX_IN_FLIGHT][4];
    private final float[][] wbSlots = new float[MAX_IN_FLIGHT][3];
    private final float[][] ccmSlots = new float[MAX_IN_FLIGHT][9];
    private final AtomicInteger slotCursor = new AtomicInteger(0);

    private volatile int previewViewportW = 1080;
    private volatile int previewViewportH = 1440;
    private volatile float previewDigitalZoom = 1.0f;
    private volatile float vibrance = 0.0f;
    private volatile boolean encoderActive = false;
    private volatile double lastGpuMs = 0.0;
    private VideoNpuDenoiserStage npuStage;
    private volatile float npuAlpha = 1.0f;
    private volatile boolean npuEnabled = false;

    public LiveVideoGlPipeline(int outW, int outH, int rawW, int rawH,
                               boolean isRaw10, int cfaId,
                               int sensorOrientationDeg, boolean isFrontCamera) {
        this.outW = outW;
        this.outH = outH;
        this.rawW = rawW;
        this.rawH = rawH;
        this.isRaw10 = isRaw10;
        this.cfaId = cfaId & 3;
        this.sensorOrientationDeg = sensorOrientationDeg;
        this.isFrontCamera = isFrontCamera;
        this.uwLdcEnabled = (rawW == 4208 && rawH == 3120);
        this.rawUploadW = isRaw10 ? ((rawW / 4) * 5) : rawW;
        // Photo viewfinder (outW=1440, outH=1080) fits inside raw/2 (2000x1500): use fused 2x2 quad demosaic
        // for 4x lower GPU fillrate & bandwidth + cleaner anti-aliasing; Live Photo (2560x1920) stays full-res.
        this.halfResDemosaic = (outW <= (rawW / 2) && outH <= (rawH / 2));
        this.rgbW = halfResDemosaic ? (rawW / 2) : rawW;
        this.rgbH = halfResDemosaic ? (rawH / 2) : rawH;

        Matrix.setIdentityM(identityMvp, 0);
        posBuf = makeFloatBuf(QUAD_POS);
        texUnitBuf = makeFloatBuf(QUAD_TEX_UNIT);
        texFlipBuf = makeFloatBuf(QUAD_TEX_FLIP_Y);
    }

    private static FloatBuffer makeFloatBuf(float[] a) {
        FloatBuffer fb = ByteBuffer.allocateDirect(a.length * 4)
                .order(ByteOrder.nativeOrder()).asFloatBuffer();
        fb.put(a).position(0);
        return fb;
    }

    public boolean isTenBitActive() { return isTenBitConfig; }
    public boolean hasHlgColorspace() { return hasHlgColorspaceExt; }
    public double getLastGpuMs() { return lastGpuMs; }
    public double getLastNpuMs() { return npuStage != null ? npuStage.getLastNpuMs() : 0.0; }
    public String getNpuMemInfo() { return npuStage != null ? npuStage.getMemInfo() : "DISABLED"; }
    public void resetNpuTemporal() {
        if (glHandler != null) glHandler.post(() -> { if (npuStage != null) npuStage.resetTemporal(); });
    }
    public void enableVideoNpuDenoise(String nativeLibDir, String modelBinPath, float alpha) {
        this.npuAlpha = Math.max(0.0f, Math.min(1.0f, alpha));
        if (glHandler == null || halfResDemosaic) return;
        glHandler.post(() -> {
            if (eglDisplay == EGL14.EGL_NO_DISPLAY || eglContext == EGL14.EGL_NO_CONTEXT) return;
            EGL14.eglMakeCurrent(eglDisplay, pbufferSurface, pbufferSurface, eglContext);
            if (fboHlg == 0) {
                GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, hlgOutTex);
                setTexLinearClamp();
                GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGB10_A2,
                        outW, outH, 0, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_INT_2_10_10_10_REV, null);
                int[] fb = new int[1];
                GLES30.glGenFramebuffers(1, fb, 0);
                fboHlg = fb[0];
                attachFbo(fboHlg, hlgOutTex, "fboHlg(RGB10_A2)");
                GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
            }
            if (npuStage == null) npuStage = new VideoNpuDenoiserStage();
            npuEnabled = npuStage.init(nativeLibDir, modelBinPath);
            Log.i(TAG, "LIVE_GL_NPU enabled=" + npuEnabled + " info=" + npuStage.getMemInfo());
        });
    }
    public void setPreviewDigitalZoom(float dz) {
        this.previewDigitalZoom = Math.max(1.0f, Math.min(8.0f, dz));
    }
    public void setVibrance(float v) {
        this.vibrance = Math.max(0.0f, Math.min(1.0f, v));
    }

    public boolean init(Surface previewSurface, int previewW, int previewH) {
        this.previewViewportW = Math.max(1, previewW);
        this.previewViewportH = Math.max(1, previewH);
        glThread = new HandlerThread("OpenISP-LiveGL", Process.THREAD_PRIORITY_DISPLAY);
        glThread.start();
        glHandler = new Handler(glThread.getLooper());

        CountDownLatch latch = new CountDownLatch(1);
        final boolean[] ok = {false};
        glHandler.post(() -> {
            try {
                initEglAndGl(previewSurface);
                ok[0] = true;
            } catch (Exception e) {
                Log.e(TAG, "initEglAndGl failed", e);
            } finally {
                latch.countDown();
            }
        });
        try { latch.await(4, TimeUnit.SECONDS); } catch (InterruptedException ignored) {}
        return ok[0];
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
                    encoderActive = (encoderEglSurface != EGL14.EGL_NO_SURFACE);
                } else {
                    encoderActive = false;
                }
            } catch (Exception e) {
                Log.e(TAG, "setEncoderSurface failed", e);
                encoderActive = false;
            } finally {
                latch.countDown();
            }
        });
        try { latch.await(2, TimeUnit.SECONDS); } catch (InterruptedException ignored) {}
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
            }
            lastPreviewSwapNs = 0L;
        });
    }

    public boolean submitRawFrame(ByteBuffer rawBuf, int rowStrideBytes, long timestampNs,
                                  float[] blackLevel4, float whiteLevel,
                                  float[] wbGains3, float[] camToBt2020RowMajor9,
                                  FloatBuffer lscBuf, int lscW, int lscH,
                                  float exposureGain, float chromaNr, float satScale,
                                  Runnable onDone) {
        if (glHandler == null || rawBuf == null) return false;
        while (true) {
            int cur = inFlight.get();
            if (cur >= MAX_IN_FLIGHT) return false;
            if (inFlight.compareAndSet(cur, cur + 1)) break;
        }
        final int s = slotCursor.getAndIncrement() & (MAX_IN_FLIGHT - 1);
        final float[] blCopy = blSlots[s];
        final float[] wbCopy = wbSlots[s];
        final float[] ccmCopy = ccmSlots[s];
        System.arraycopy(blackLevel4, 0, blCopy, 0, 4);
        System.arraycopy(wbGains3, 0, wbCopy, 0, 3);
        System.arraycopy(camToBt2020RowMajor9, 0, ccmCopy, 0, 9);
        glHandler.post(() -> {
            try {
                processFrameOnGlThread(rawBuf, rowStrideBytes, timestampNs,
                        blCopy, whiteLevel, wbCopy, ccmCopy,
                        lscBuf, lscW, lscH, exposureGain, chromaNr, satScale);
            } catch (Exception e) {
                Log.e(TAG, "processFrameOnGlThread failed", e);
            } finally {
                inFlight.decrementAndGet();
                if (onDone != null) onDone.run();
            }
        });
        return true;
    }

    public void release() {
        if (glHandler == null) return;
        encoderActive = false;
        CountDownLatch latch = new CountDownLatch(1);
        glHandler.post(() -> {
            try {
                if (npuStage != null) { npuStage.release(); npuStage = null; npuEnabled = false; }
                int[] texs = {rawTex, lscTex, bayerLinTex, rgbLinTex, hlgOutTex};
                GLES30.glDeleteTextures(texs.length, texs, 0);
                int[] fbos = {fboBayer, fboRgb, fboHlg};
                GLES30.glDeleteFramebuffers(fbos.length, fbos, 0);
                if (progPass0 != 0) GLES30.glDeleteProgram(progPass0);
                if (progPass0Cs != 0) GLES30.glDeleteProgram(progPass0Cs);
                if (progPass1 != 0) GLES30.glDeleteProgram(progPass1);
                if (progPass1Half != 0) GLES30.glDeleteProgram(progPass1Half);
                if (progPass2 != 0) GLES30.glDeleteProgram(progPass2);
                if (progPass3 != 0) GLES30.glDeleteProgram(progPass3);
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
                hasHighPriorityCtx = false;
                lastPreviewSwapNs = 0L;
                latch.countDown();
            }
        });
        try { latch.await(2, TimeUnit.SECONDS); } catch (InterruptedException ignored) {}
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

        boolean hasPrioExt = exts != null && exts.contains("EGL_IMG_context_priority");
        hasHighPriorityCtx = false;
        eglContext = EGL14.EGL_NO_CONTEXT;
        if (hasPrioExt) {
            int[] prioCtxAttribs = {
                    EGL14.EGL_CONTEXT_CLIENT_VERSION, 3,
                    EGL_CONTEXT_PRIORITY_LEVEL_IMG, EGL_CONTEXT_PRIORITY_HIGH_IMG,
                    EGL14.EGL_NONE
            };
            eglContext = EGL14.eglCreateContext(eglDisplay, eglConfig10, EGL14.EGL_NO_CONTEXT, prioCtxAttribs, 0);
            if (eglContext != EGL14.EGL_NO_CONTEXT) {
                hasHighPriorityCtx = true;
            }
        }
        if (eglContext == EGL14.EGL_NO_CONTEXT) {
            int[] ctxAttribs = {EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE};
            eglContext = EGL14.eglCreateContext(eglDisplay, eglConfig10, EGL14.EGL_NO_CONTEXT, ctxAttribs, 0);
        }
        if (eglContext == EGL14.EGL_NO_CONTEXT) throw new RuntimeException("eglCreateContext failed");

        pbufferSurface = EGL14.eglCreatePbufferSurface(eglDisplay, eglConfig10,
                new int[]{EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE}, 0);
        EGL14.eglMakeCurrent(eglDisplay, pbufferSurface, pbufferSurface, eglContext);

        if (previewSurface != null && previewSurface.isValid()) {
            previewEglSurface = createWindowSurface(previewSurface, true);
        }

        if (halfResDemosaic) {
            pass0Mode = "HALF_FUSED";
            progPass1Half = buildProgram(FULLSCREEN_VERT, PASS1_HALF_DEMOSAIC_FRAG);
            phMvp = GLES30.glGetUniformLocation(progPass1Half, "uMvp");
            phRawTex = GLES30.glGetUniformLocation(progPass1Half, "uRawTex");
            phLscTex = GLES30.glGetUniformLocation(progPass1Half, "uLscTex");
            phIsRaw10 = GLES30.glGetUniformLocation(progPass1Half, "uIsRaw10");
            phCfaId = GLES30.glGetUniformLocation(progPass1Half, "uCfaId");
            phBl = GLES30.glGetUniformLocation(progPass1Half, "uBlackLevel");
            phWl = GLES30.glGetUniformLocation(progPass1Half, "uWhiteLevel");
            phHasLsc = GLES30.glGetUniformLocation(progPass1Half, "uHasLsc");
            phSensorSize = GLES30.glGetUniformLocation(progPass1Half, "uSensorSize");
            phRawSize = GLES30.glGetUniformLocation(progPass1Half, "uRawSize");
            phWb = GLES30.glGetUniformLocation(progPass1Half, "uWbGains");
            phCcm = GLES30.glGetUniformLocation(progPass1Half, "uCamToBt2020");
        } else {
            progPass0Cs = tryBuildComputeProgram(buildPass0ComputeShader());
            if (progPass0Cs != 0) {
                bayerImgFmt = GLES30.GL_RGBA16F;
                pass0Mode = "CS_RGBA16F";
                progPass0 = 0;
                progPass1 = buildProgram(FULLSCREEN_VERT, buildPass1DemosaicShader(true));
                c0RawTex = GLES30.glGetUniformLocation(progPass0Cs, "uRawTex");
                c0LscTex = GLES30.glGetUniformLocation(progPass0Cs, "uLscTex");
                c0IsRaw10 = GLES30.glGetUniformLocation(progPass0Cs, "uIsRaw10");
                c0CfaId = GLES30.glGetUniformLocation(progPass0Cs, "uCfaId");
                c0Bl = GLES30.glGetUniformLocation(progPass0Cs, "uBlackLevel");
                c0Wl = GLES30.glGetUniformLocation(progPass0Cs, "uWhiteLevel");
                c0HasLsc = GLES30.glGetUniformLocation(progPass0Cs, "uHasLsc");
                c0SensorSize = GLES30.glGetUniformLocation(progPass0Cs, "uSensorSize");
                c0RawSize = GLES30.glGetUniformLocation(progPass0Cs, "uRawSize");
            } else {
                bayerImgFmt = GLES30.GL_R16F;
                pass0Mode = "FRAG_FALLBACK";
                progPass0 = buildProgram(FULLSCREEN_VERT, PASS0_UNPACK_FRAG);
                progPass1 = buildProgram(FULLSCREEN_VERT, buildPass1DemosaicShader(false));
                p0Mvp = GLES30.glGetUniformLocation(progPass0, "uMvp");
                p0RawTex = GLES30.glGetUniformLocation(progPass0, "uRawTex");
                p0LscTex = GLES30.glGetUniformLocation(progPass0, "uLscTex");
                p0IsRaw10 = GLES30.glGetUniformLocation(progPass0, "uIsRaw10");
                p0CfaId = GLES30.glGetUniformLocation(progPass0, "uCfaId");
                p0Bl = GLES30.glGetUniformLocation(progPass0, "uBlackLevel");
                p0Wl = GLES30.glGetUniformLocation(progPass0, "uWhiteLevel");
                p0HasLsc = GLES30.glGetUniformLocation(progPass0, "uHasLsc");
                p0SensorSize = GLES30.glGetUniformLocation(progPass0, "uSensorSize");
                p0RawSize = GLES30.glGetUniformLocation(progPass0, "uRawSize");
            }

            p1Mvp = GLES30.glGetUniformLocation(progPass1, "uMvp");
            p1BayerTex = GLES30.glGetUniformLocation(progPass1, "uBayerTex");
            p1LscTex = GLES30.glGetUniformLocation(progPass1, "uLscTex");
            p1CfaId = GLES30.glGetUniformLocation(progPass1, "uCfaId");
            p1HasLsc = GLES30.glGetUniformLocation(progPass1, "uHasLsc");
            p1MaxCoord = GLES30.glGetUniformLocation(progPass1, "uMaxCoord");
            p1SensorSize = GLES30.glGetUniformLocation(progPass1, "uSensorSize");
            p1Wb = GLES30.glGetUniformLocation(progPass1, "uWbGains");
            p1Ccm = GLES30.glGetUniformLocation(progPass1, "uCamToBt2020");
        }
        progPass2 = buildProgram(FULLSCREEN_VERT, PASS2_DEVELOP_HLG_FRAG);
        progPass3 = buildProgram(FULLSCREEN_VERT, PASS3_BLIT_FRAG);

        p2Mvp = GLES30.glGetUniformLocation(progPass2, "uMvp");
        p2LinTex = GLES30.glGetUniformLocation(progPass2, "uLinBt2020Tex");
        p2TexelSize = GLES30.glGetUniformLocation(progPass2, "uTexelSize");
        p2ExpGain = GLES30.glGetUniformLocation(progPass2, "uExposureGain");
        p2ChromaNr = GLES30.glGetUniformLocation(progPass2, "uChromaNr");
        p2SatScale = GLES30.glGetUniformLocation(progPass2, "uSatScale");
        p2Vibrance = GLES30.glGetUniformLocation(progPass2, "uVibrance");
        p2LdcEnable = GLES30.glGetUniformLocation(progPass2, "uLdcEnable");
        p2LdcSensorSize = GLES30.glGetUniformLocation(progPass2, "uLdcSensorSize");

        p3Mvp = GLES30.glGetUniformLocation(progPass3, "uMvp");
        p3HlgTex = GLES30.glGetUniformLocation(progPass3, "uHlgTex");

        int[] texs = new int[5];
        GLES30.glGenTextures(5, texs, 0);
        rawTex = texs[0]; lscTex = texs[1]; bayerLinTex = texs[2]; rgbLinTex = texs[3]; hlgOutTex = texs[4];

        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, rawTex);
        setTexNearestClamp();
        if (isRaw10) {
            GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_R8UI,
                    rawUploadW, rawH, 0, GLES30.GL_RED_INTEGER, GLES30.GL_UNSIGNED_BYTE, null);
        } else {
            GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_R16UI,
                    rawUploadW, rawH, 0, GLES30.GL_RED_INTEGER, GLES30.GL_UNSIGNED_SHORT, null);
        }

        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, lscTex);
        setTexLinearClamp();

        if (!halfResDemosaic) {
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, bayerLinTex);
            setTexNearestClamp();
            if (progPass0Cs != 0) {
                GLES30.glTexStorage2D(GLES30.GL_TEXTURE_2D, 1, bayerImgFmt, rawW / 2, rawH / 2);
            } else {
                GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_R16F,
                        rawW, rawH, 0, GLES30.GL_RED, GLES30.GL_HALF_FLOAT, null);
            }
        }

        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, rgbLinTex);
        setTexLinearClamp();
        GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA16F,
                rgbW, rgbH, 0, GLES30.GL_RGBA, GLES30.GL_HALF_FLOAT, null);

        // Pass 2 renders directly into encoderEglSurface and previewEglSurface,
        // eliminating redundant 20MB hlgOutTex FBO + Pass 3 blit (~39 MB/frame saved in Live Photo).
        int[] fbos = new int[2];
        GLES30.glGenFramebuffers(2, fbos, 0);
        fboBayer = (!halfResDemosaic && progPass0Cs == 0) ? fbos[0] : 0;
        fboRgb = fbos[1];
        fboHlg = 0;
        if (fboBayer != 0) {
            attachFbo(fboBayer, bayerLinTex, "fboBayer(R16F)");
        } else {
            GLES30.glDeleteFramebuffers(1, fbos, 0);
        }
        attachFbo(fboRgb, rgbLinTex, "fboRgb(RGBA16F)");
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);

        Log.i(TAG, String.format(Locale.US,
                "LIVE_GL_INIT ok 10bit=%b hlgExt=%b prioHigh=%b pass0=%s fmt=%s raw=%dx%d rgb=%dx%d(half=%b) out=%dx%d cfa=%d",
                isTenBitConfig, hasHlgColorspaceExt, hasHighPriorityCtx, pass0Mode, isRaw10 ? "RAW10" : "RAW16", rawW, rawH, rgbW, rgbH, halfResDemosaic, outW, outH, cfaId));
    }

    private void attachFbo(int fbo, int tex, String name) {
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fbo);
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0,
                GLES30.GL_TEXTURE_2D, tex, 0);
        int st = GLES30.glCheckFramebufferStatus(GLES30.GL_FRAMEBUFFER);
        if (st != GLES30.GL_FRAMEBUFFER_COMPLETE) {
            throw new RuntimeException("FBO incomplete: " + name + " status=0x" + Integer.toHexString(st));
        }
    }

    private void processFrameOnGlThread(ByteBuffer rawBuf, int rowStrideBytes, long tsNs,
                                        float[] bl, float whiteLevel,
                                        float[] wbGains, float[] ccmRowMajor,
                                        FloatBuffer lscBuf, int lscW, int lscH,
                                        float exposureGain, float chromaNr, float satScale) {
        if (eglDisplay == EGL14.EGL_NO_DISPLAY || eglContext == EGL14.EGL_NO_CONTEXT) return;
        long t0 = System.nanoTime();

        EGL14.eglMakeCurrent(eglDisplay, pbufferSurface, pbufferSurface, eglContext);

        // 0. Full-sensor DMA upload (4000x3000)
        GLES30.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 1);
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, rawTex);
        ByteBuffer dup = rawBuf.duplicate();
        dup.position(0);
        if (isRaw10) {
            GLES30.glPixelStorei(GLES30.GL_UNPACK_ROW_LENGTH, rowStrideBytes);
            GLES30.glTexSubImage2D(GLES30.GL_TEXTURE_2D, 0, 0, 0, rawUploadW, rawH,
                    GLES30.GL_RED_INTEGER, GLES30.GL_UNSIGNED_BYTE, dup);
        } else {
            GLES30.glPixelStorei(GLES30.GL_UNPACK_ROW_LENGTH, rowStrideBytes / 2);
            GLES30.glTexSubImage2D(GLES30.GL_TEXTURE_2D, 0, 0, 0, rawUploadW, rawH,
                    GLES30.GL_RED_INTEGER, GLES30.GL_UNSIGNED_SHORT, dup);
        }
        GLES30.glPixelStorei(GLES30.GL_UNPACK_ROW_LENGTH, 0);

        boolean hasLsc = (lscBuf != null && lscW >= 2 && lscH >= 2);
        if (hasLsc) {
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, lscTex);
            lscBuf.position(0);
            if (lscTexW != lscW || lscTexH != lscH) {
                GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA16F,
                        lscW, lscH, 0, GLES30.GL_RGBA, GLES30.GL_FLOAT, lscBuf);
                lscTexW = lscW; lscTexH = lscH;
            } else {
                GLES30.glTexSubImage2D(GLES30.GL_TEXTURE_2D, 0, 0, 0, lscW, lscH,
                        GLES30.GL_RGBA, GLES30.GL_FLOAT, lscBuf);
            }
        }

        colMajorCcm[0] = ccmRowMajor[0]; colMajorCcm[1] = ccmRowMajor[3]; colMajorCcm[2] = ccmRowMajor[6];
        colMajorCcm[3] = ccmRowMajor[1]; colMajorCcm[4] = ccmRowMajor[4]; colMajorCcm[5] = ccmRowMajor[7];
        colMajorCcm[6] = ccmRowMajor[2]; colMajorCcm[7] = ccmRowMajor[5]; colMajorCcm[8] = ccmRowMajor[8];

        if (halfResDemosaic) {
            // Fused Pass 0+1 at half-res (rawW/2 x rawH/2): 4x lower fillrate & RGBA16F bandwidth
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fboRgb);
            GLES30.glViewport(0, 0, rgbW, rgbH);
            GLES30.glUseProgram(progPass1Half);
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0);
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, rawTex);
            GLES30.glUniform1i(phRawTex, 0);
            GLES30.glActiveTexture(GLES30.GL_TEXTURE1);
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, lscTex);
            GLES30.glUniform1i(phLscTex, 1);
            GLES30.glUniformMatrix4fv(phMvp, 1, false, identityMvp, 0);
            GLES30.glUniform1i(phIsRaw10, isRaw10 ? 1 : 0);
            GLES30.glUniform1i(phCfaId, cfaId);
            GLES30.glUniform4f(phBl, bl[0], bl[1], bl[2], bl[3]);
            GLES30.glUniform1f(phWl, whiteLevel);
            GLES30.glUniform1i(phHasLsc, hasLsc ? 1 : 0);
            GLES30.glUniform2f(phSensorSize, Math.max(1, rawW - 1), Math.max(1, rawH - 1));
            GLES30.glUniform2i(phRawSize, rawW, rawH);
            GLES30.glUniform3f(phWb, wbGains[0], wbGains[1], wbGains[2]);
            GLES30.glUniformMatrix3fv(phCcm, 1, false, colMajorCcm, 0);
            drawQuad(texUnitBuf);
        } else {
            // Pass 0
            if (progPass0Cs != 0) {
                GLES30.glUseProgram(progPass0Cs);
                GLES30.glActiveTexture(GLES30.GL_TEXTURE0);
                GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, rawTex);
                GLES30.glUniform1i(c0RawTex, 0);
                GLES30.glActiveTexture(GLES30.GL_TEXTURE1);
                GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, lscTex);
                GLES30.glUniform1i(c0LscTex, 1);
                GLES30.glUniform1i(c0IsRaw10, isRaw10 ? 1 : 0);
                GLES30.glUniform1i(c0CfaId, cfaId);
                GLES30.glUniform4f(c0Bl, bl[0], bl[1], bl[2], bl[3]);
                GLES30.glUniform1f(c0Wl, whiteLevel);
                GLES30.glUniform1i(c0HasLsc, hasLsc ? 1 : 0);
                GLES30.glUniform2f(c0SensorSize, Math.max(1, rawW - 1), Math.max(1, rawH - 1));
                GLES30.glUniform2i(c0RawSize, rawW, rawH);
                GLES31.glBindImageTexture(0, bayerLinTex, 0, false, 0, GLES31.GL_WRITE_ONLY, bayerImgFmt);
                GLES31.glDispatchCompute((rawW / 2 + 7) / 8, (rawH / 2 + 7) / 8, 1);
                GLES31.glMemoryBarrier(GLES31.GL_TEXTURE_FETCH_BARRIER_BIT);
            } else {
                GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fboBayer);
                GLES30.glViewport(0, 0, rawW, rawH);
                GLES30.glUseProgram(progPass0);
                GLES30.glActiveTexture(GLES30.GL_TEXTURE0);
                GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, rawTex);
                GLES30.glUniform1i(p0RawTex, 0);
                GLES30.glActiveTexture(GLES30.GL_TEXTURE1);
                GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, lscTex);
                GLES30.glUniform1i(p0LscTex, 1);
                GLES30.glUniformMatrix4fv(p0Mvp, 1, false, identityMvp, 0);
                GLES30.glUniform1i(p0IsRaw10, isRaw10 ? 1 : 0);
                GLES30.glUniform1i(p0CfaId, cfaId);
                GLES30.glUniform4f(p0Bl, bl[0], bl[1], bl[2], bl[3]);
                GLES30.glUniform1f(p0Wl, whiteLevel);
                GLES30.glUniform1i(p0HasLsc, hasLsc ? 1 : 0);
                GLES30.glUniform2f(p0SensorSize, Math.max(1, rawW - 1), Math.max(1, rawH - 1));
                GLES30.glUniform2i(p0RawSize, rawW, rawH);
                drawQuad(texUnitBuf);
            }

            // Pass 1
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fboRgb);
            GLES30.glViewport(0, 0, rawW, rawH);
            GLES30.glUseProgram(progPass1);
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0);
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, bayerLinTex);
            GLES30.glUniform1i(p1BayerTex, 0);
            GLES30.glActiveTexture(GLES30.GL_TEXTURE1);
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, lscTex);
            GLES30.glUniform1i(p1LscTex, 1);
            GLES30.glUniformMatrix4fv(p1Mvp, 1, false, identityMvp, 0);
            GLES30.glUniform1i(p1CfaId, cfaId);
            GLES30.glUniform1i(p1HasLsc, hasLsc ? 1 : 0);
            GLES30.glUniform2i(p1MaxCoord, rawW - 1, rawH - 1);
            GLES30.glUniform2f(p1SensorSize, Math.max(1, rawW - 1), Math.max(1, rawH - 1));
            GLES30.glUniform3f(p1Wb, wbGains[0], wbGains[1], wbGains[2]);
            GLES30.glUniformMatrix3fv(p1Ccm, 1, false, colMajorCcm, 0);
            drawQuad(texUnitBuf);
        }

        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);

        // Optional HTP v75 zero-copy residual denoiser path (Live Photo only)
        boolean npuRan = false;
        if (npuEnabled && npuStage != null && npuStage.isReady() && fboHlg != 0) {
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fboHlg);
            GLES30.glViewport(0, 0, outW, outH);
            GLES30.glUseProgram(progPass2);
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0);
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, rgbLinTex);
            GLES30.glUniform1i(p2LinTex, 0);
            GLES30.glUniformMatrix4fv(p2Mvp, 1, false, identityMvp, 0);
            GLES30.glUniform2f(p2TexelSize, 1.0f / rgbW, 1.0f / rgbH);
            GLES30.glUniform1f(p2ExpGain, exposureGain);
            GLES30.glUniform1f(p2ChromaNr, 0.0f);
            GLES30.glUniform1f(p2SatScale, satScale);
            GLES30.glUniform1f(p2Vibrance, vibrance);
            GLES30.glUniform1i(p2LdcEnable, uwLdcEnabled ? 1 : 0);
            GLES30.glUniform2f(p2LdcSensorSize, rawW, rawH);
            drawQuad(texFlipBuf);
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
            npuRan = npuStage.processFrame(hlgOutTex, npuAlpha);
        }

        // Pass 2A: Continuous 10-bit HEVC Main10 HLG10 directly to encoder surface
        if (encoderActive && encoderEglSurface != EGL14.EGL_NO_SURFACE) {
            if (EGL14.eglMakeCurrent(eglDisplay, encoderEglSurface, encoderEglSurface, eglContext)) {
                GLES30.glViewport(0, 0, outW, outH);
                if (npuRan) {
                    npuStage.blitDenoisedToCurrentSurface(hlgOutTex, identityMvp, texUnitBuf, npuAlpha);
                } else {
                    GLES30.glUseProgram(progPass2);
                    GLES30.glActiveTexture(GLES30.GL_TEXTURE0);
                    GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, rgbLinTex);
                    GLES30.glUniform1i(p2LinTex, 0);
                    GLES30.glUniformMatrix4fv(p2Mvp, 1, false, identityMvp, 0);
                    GLES30.glUniform2f(p2TexelSize, 1.0f / rgbW, 1.0f / rgbH);
                    GLES30.glUniform1f(p2ExpGain, exposureGain);
                    GLES30.glUniform1f(p2ChromaNr, chromaNr);
                    GLES30.glUniform1f(p2SatScale, satScale);
                    GLES30.glUniform1f(p2Vibrance, vibrance);
                    GLES30.glUniform1i(p2LdcEnable, uwLdcEnabled ? 1 : 0);
                    GLES30.glUniform2f(p2LdcSensorSize, rawW, rawH);
                    drawQuad(texFlipBuf);
                }
                EGLExt.eglPresentationTimeANDROID(eglDisplay, encoderEglSurface, tsNs);
                EGL14.eglSwapBuffers(eglDisplay, encoderEglSurface);
            }
        }

        // Pass 2B: 10-bit HLG 4:3 directly to Live Preview SurfaceView
        if (previewEglSurface != EGL14.EGL_NO_SURFACE) {
            if (EGL14.eglMakeCurrent(eglDisplay, previewEglSurface, previewEglSurface, eglContext)) {
                EGL14.eglQuerySurface(eglDisplay, previewEglSurface, EGL14.EGL_WIDTH, surfSize, 0);
                EGL14.eglQuerySurface(eglDisplay, previewEglSurface, EGL14.EGL_HEIGHT, surfSize, 1);
                int vw = surfSize[0] > 0 ? surfSize[0] : previewViewportW;
                int vh = surfSize[1] > 0 ? surfSize[1] : previewViewportH;
                GLES30.glViewport(0, 0, vw, vh);
                GLES30.glClearColor(0f, 0f, 0f, 1f);
                GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT);

                boolean swapAxes = (sensorOrientationDeg == 90 || sensorOrientationDeg == 270);
                float contentAspect = swapAxes ? ((float) outH / (float) outW) : ((float) outW / (float) outH);
                float viewAspect = (float) vw / (float) Math.max(1, vh);
                float sx = 1f, sy = 1f;
                if (viewAspect > contentAspect) sx = contentAspect / viewAspect;
                else sy = viewAspect / contentAspect;

                float dz = previewDigitalZoom;
                Matrix.setIdentityM(prevMvp, 0);
                Matrix.scaleM(prevMvp, 0, (isFrontCamera ? -sx : sx) * dz, sy * dz, 1f);
                if (sensorOrientationDeg != 0) {
                    Matrix.rotateM(prevMvp, 0, -sensorOrientationDeg, 0f, 0f, 1f);
                }

                if (npuRan) {
                    npuStage.blitDenoisedToCurrentSurface(hlgOutTex, prevMvp, texUnitBuf, npuAlpha);
                } else {
                    GLES30.glUseProgram(progPass2);
                    GLES30.glActiveTexture(GLES30.GL_TEXTURE0);
                    GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, rgbLinTex);
                    GLES30.glUniform1i(p2LinTex, 0);
                    GLES30.glUniformMatrix4fv(p2Mvp, 1, false, prevMvp, 0);
                    GLES30.glUniform2f(p2TexelSize, 1.0f / rgbW, 1.0f / rgbH);
                    GLES30.glUniform1f(p2ExpGain, exposureGain);
                    GLES30.glUniform1f(p2ChromaNr, 0.0f);
                    GLES30.glUniform1f(p2SatScale, satScale);
                    GLES30.glUniform1f(p2Vibrance, vibrance);
                    GLES30.glUniform1i(p2LdcEnable, uwLdcEnabled ? 1 : 0);
                    GLES30.glUniform2f(p2LdcSensorSize, rawW, rawH);
                    drawQuad(texFlipBuf);
                }
                EGL14.eglSwapBuffers(eglDisplay, previewEglSurface);
                long swapNs = System.nanoTime();
                if (lastPreviewSwapNs > 0L) {
                    double gapMs = (swapNs - lastPreviewSwapNs) / 1e6;
                    if (gapMs > 95.0) {
                        Log.i(TAG, String.format(Locale.US,
                                "PREVIEW_GAP gap_ms=%.1f gl_ms=%.1f inFlight=%d",
                                gapMs, (swapNs - t0) / 1e6, inFlight.get()));
                    }
                }
                lastPreviewSwapNs = swapNs;
            }
        }

        lastGpuMs = (System.nanoTime() - t0) / 1e6;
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

    private EGLSurface createWindowSurface(Surface surface, boolean preferHlg) {
        if (preferHlg && hasHlgColorspaceExt) {
            int[] hlgAttribs = {
                    EGL_GL_COLORSPACE_KHR, EGL_GL_COLORSPACE_BT2020_HLG_EXT,
                    EGL14.EGL_NONE
            };
            EGLSurface s = EGL14.eglCreateWindowSurface(eglDisplay, eglConfig10, surface, hlgAttribs, 0);
            if (s != null && s != EGL14.EGL_NO_SURFACE) return s;
        }
        return EGL14.eglCreateWindowSurface(eglDisplay, eglConfig10, surface,
                new int[]{EGL14.EGL_NONE}, 0);
    }

    private static void setTexNearestClamp() {
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_NEAREST);
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_NEAREST);
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE);
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE);
    }

    private static void setTexLinearClamp() {
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR);
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR);
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE);
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE);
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

    private static int tryBuildComputeProgram(String csSrc) {
        int cs = GLES30.glCreateShader(GLES31.GL_COMPUTE_SHADER);
        if (cs == 0) return 0;
        GLES30.glShaderSource(cs, csSrc);
        GLES30.glCompileShader(cs);
        int[] ok = new int[1];
        GLES30.glGetShaderiv(cs, GLES30.GL_COMPILE_STATUS, ok, 0);
        if (ok[0] == 0) {
            Log.w(TAG, "Compute shader compile failed: " + GLES30.glGetShaderInfoLog(cs));
            GLES30.glDeleteShader(cs);
            return 0;
        }
        int p = GLES30.glCreateProgram();
        GLES30.glAttachShader(p, cs);
        GLES30.glLinkProgram(p);
        GLES30.glGetProgramiv(p, GLES30.GL_LINK_STATUS, ok, 0);
        GLES30.glDeleteShader(cs);
        if (ok[0] == 0) {
            Log.w(TAG, "Compute program link failed: " + GLES30.glGetProgramInfoLog(p));
            GLES30.glDeleteProgram(p);
            return 0;
        }
        return p;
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
