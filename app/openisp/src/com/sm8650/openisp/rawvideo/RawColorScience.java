package com.sm8650.openisp.rawvideo;

import java.util.Arrays;

/**
 * Clean-room Java port of OpenISP Photo-Mode color science (engine/develop/hdr_iso21496.cpp)
 * targeted at Linear BT.2020 (D65) for 10-bit HLG10 RAW video.
 *
 * Includes:
 *   1. Atmosphere WB ("WB 自然" incomplete chromatic adaptation in Mired/Planckian space
 *      vs "WB 还原" pure Camera2 AWB).
 *   2. WB_Camera -> Linear BT.2020 (D65) 3x3 matrix:
 *        Priority 1: Dynamic COLOR_CORRECTION_TRANSFORM * M_sRGB_to_BT2020
 *        Priority 2: DNG Ch.6 CM1<->CM2 inverse-CCT + Bradford D50 + M_XYZ_D50_to_BT2020
 *        Priority 3: Fallback M_sRGB_to_BT2020
 *   3. Temporal EMA smoothing so video WB & CCM never flicker across frames.
 */
public final class RawColorScience {

    public static final int WB_MODE_ATMOSPHERE = 0; // 自然
    public static final int WB_MODE_RESTORE    = 1; // 还原

    // Exact ITU-R BT.2087 Linear sRGB (D65) -> Linear BT.2020 (D65)
    private static final double[] M_SRGB_TO_BT2020 = {
            0.6274039, 0.3292830, 0.0433131,
            0.0690973, 0.9195404, 0.0113623,
            0.0163914, 0.0880133, 0.8955953
    };

    // Exact XYZ (D50) -> Linear sRGB (D65) (matches hdr_iso21496.cpp)
    private static final double[] M_XYZ_D50_TO_SRGB_D65 = {
             3.1338561, -1.6168667, -0.4906146,
            -0.9787684,  1.9161415,  0.0334540,
             0.0719453, -0.2289914,  1.4052427
    };

    private static final double[] M_XYZ_D50_TO_BT2020_D65 = new double[9];

    private static final double[] M_BRADFORD = {
             0.8951,  0.2664, -0.1614,
            -0.7502,  1.7135,  0.0367,
             0.0389, -0.0685,  1.0296
    };

    private static final double[] M_BRADFORD_INV = {
             0.9869929, -0.1470543,  0.1599627,
             0.4323053,  0.5183603,  0.0492912,
            -0.0085287,  0.0400428,  0.9684867
    };

    static {
        mat3Mul(M_SRGB_TO_BT2020, M_XYZ_D50_TO_SRGB_D65, M_XYZ_D50_TO_BT2020_D65);
    }

    // Temporal EMA state (per-session)
    private boolean hasHistory = false;
    private final float[] smoothWbGains = {1.0f, 1.0f, 1.0f};
    private final float[] smoothCamToBt2020 = {
            1f, 0f, 0f,
            0f, 1f, 0f,
            0f, 0f, 1f
    };
    // Preallocated scratch for zero-alloc Global ROI metering (20x15 = 300 cells)
    private static final int METER_GW = 20;
    private static final int METER_GH = 15;
    private final float[] meterGrid = new float[METER_GW * METER_GH];
    private final float[] meterSorted = new float[METER_GW * METER_GH];
    private boolean hasGlobalEvHistory = false;
    private float smoothGlobalEv = 0.0f;

    public static final class FrameColorParams {
        public final float[] wbGains = {1.0f, 1.0f, 1.0f};     // Highlight-safe min-normalized [R, G, B]
        public final float[] camToBt2020 = new float[9];        // Row-major 3x3 (WB_Cam -> Linear BT.2020)
        public float awbCctK = 5200f;
        public float finalCctK = 5200f;
        public int matrixSource = 0; // 1=DYNAMIC_CCT, 2=DNG_CM, 0=FALLBACK
    }

    public void resetTemporalState() {
        hasHistory = false;
        hasGlobalEvHistory = false;
        smoothGlobalEv = 0.0f;
    }

    /**
     * Compute temporally-smoothed WB gains and 3x3 WB_Cam -> Linear BT.2020 matrix for a RAW frame.
     */
    public void resolveFrameColor(float[] asShotNeutral,
                                  float[] colorMatrix1,
                                  float[] colorMatrix2,
                                  float[] dynamicCct,
                                  int wbMode,
                                  float wbNaturalStrength,
                                  float sceneBv,
                                  float emaAlpha,
                                  FrameColorParams out) {
        double[] asn = {
                Math.max(1e-4, asShotNeutral != null && asShotNeutral.length >= 3 ? asShotNeutral[0] : 0.5),
                Math.max(1e-4, asShotNeutral != null && asShotNeutral.length >= 3 ? asShotNeutral[1] : 1.0),
                Math.max(1e-4, asShotNeutral != null && asShotNeutral.length >= 3 ? asShotNeutral[2] : 0.6)
        };

        // 1. Resolve atmosphere WB (matches hdr_iso21496.cpp resolve_atmosphere_wb)
        double[] finalNeutral = Arrays.copyOf(asn, 3);
        double[] awbCctOut = {5200.0};
        double[] finalCctOut = {5200.0};
        resolveAtmosphereWb(asn, colorMatrix1, colorMatrix2, wbMode, wbNaturalStrength, sceneBv,
                finalNeutral, awbCctOut, finalCctOut);
        out.awbCctK = (float) awbCctOut[0];
        out.finalCctK = (float) finalCctOut[0];

        // 2. Highlight-safe min-normalized WB gains (so G = 1.0 on HP3)
        float wbR = (float) (1.0 / Math.max(finalNeutral[0], 1e-4));
        float wbG = (float) (1.0 / Math.max(finalNeutral[1], 1e-4));
        float wbB = (float) (1.0 / Math.max(finalNeutral[2], 1e-4));
        float wbMin = Math.min(wbR, Math.min(wbG, wbB));
        if (wbMin > 1e-6f) {
            wbR /= wbMin;
            wbG /= wbMin;
            wbB /= wbMin;
        }

        // 3. Build WB_Cam -> Linear BT.2020 (D65) matrix
        float[] mat = new float[9];
        out.matrixSource = buildWbCamToBt2020Matrix(
                dynamicCct, colorMatrix1, colorMatrix2, finalNeutral, awbCctOut[0], mat);

        // 4. Smooth temporally with EMA to eliminate frame-to-frame WB/CCM flicker
        float a = Math.max(0.02f, Math.min(1.0f, emaAlpha));
        if (!hasHistory) {
            smoothWbGains[0] = wbR;
            smoothWbGains[1] = wbG;
            smoothWbGains[2] = wbB;
            System.arraycopy(mat, 0, smoothCamToBt2020, 0, 9);
            hasHistory = true;
        } else {
            smoothWbGains[0] += a * (wbR - smoothWbGains[0]);
            smoothWbGains[1] += a * (wbG - smoothWbGains[1]);
            smoothWbGains[2] += a * (wbB - smoothWbGains[2]);
            for (int i = 0; i < 9; i++) {
                smoothCamToBt2020[i] += a * (mat[i] - smoothCamToBt2020[i]);
            }
        }

        System.arraycopy(smoothWbGains, 0, out.wbGains, 0, 3);
        System.arraycopy(smoothCamToBt2020, 0, out.camToBt2020, 0, 9);
    }

    private static int buildWbCamToBt2020Matrix(float[] dynamicCct,
                                                float[] colorMatrix1,
                                                float[] colorMatrix2,
                                                double[] wbNeutral,
                                                double sceneAwbCctK,
                                                float[] outM) {
        // Priority 1: Camera2 dynamic COLOR_CORRECTION_TRANSFORM (WB_Cam -> Linear sRGB)
        if (dynamicCct != null && dynamicCct.length >= 9) {
            boolean finite = true;
            double l1FromId = 0.0;
            double[] cct = new double[9];
            double[] rowSums = new double[3];
            for (int i = 0; i < 9; i++) {
                cct[i] = dynamicCct[i];
                if (!Double.isFinite(cct[i])) finite = false;
            }
            if (finite) {
                for (int r = 0; r < 3; r++) {
                    double rs = cct[r * 3] + cct[r * 3 + 1] + cct[r * 3 + 2];
                    rowSums[r] = rs;
                    for (int c = 0; c < 3; c++) {
                        l1FromId += Math.abs(cct[r * 3 + c] - (r == c ? 1.0 : 0.0));
                    }
                }
                boolean validRows = rowSums[0] >= 0.80 && rowSums[0] <= 1.20
                        && rowSums[1] >= 0.80 && rowSums[1] <= 1.20
                        && rowSums[2] >= 0.80 && rowSums[2] <= 1.20;
                if (validRows && l1FromId > 0.05) {
                    double[] cctN = new double[9];
                    for (int r = 0; r < 3; r++) {
                        double irs = 1.0 / rowSums[r];
                        cctN[r * 3]     = cct[r * 3] * irs;
                        cctN[r * 3 + 1] = cct[r * 3 + 1] * irs;
                        cctN[r * 3 + 2] = cct[r * 3 + 2] * irs;
                    }
                    double[] prod = new double[9];
                    mat3Mul(M_SRGB_TO_BT2020, cctN, prod);
                    for (int i = 0; i < 9; i++) outM[i] = (float) prod[i];
                    return 1;
                }
            }
        }

        // Priority 2: DNG Ch.6 CM1<->CM2 inverse-CCT interpolation + Bradford -> BT.2020
        boolean hasCm1 = hasNonZero(colorMatrix1);
        boolean hasCm2 = hasNonZero(colorMatrix2);
        if (hasCm1) {
            double[] cm1 = toDouble9(colorMatrix1);
            double[] cm2 = hasCm2 ? toDouble9(colorMatrix2) : null;
            double[] cm = Arrays.copyOf(cm1, 9);
            double[] cmInv = new double[9];

            if (hasCm2) {
                double invT1 = 1.0 / 6504.0;
                double invT2 = 1.0 / 2856.0;
                double T = (sceneAwbCctK >= 1500.0 && sceneAwbCctK <= 20000.0) ? sceneAwbCctK : 5000.0;
                double g = clamp((1.0 / T - invT1) / (invT2 - invT1), 0.0, 1.0);
                for (int i = 0; i < 9; i++) {
                    cm[i] = (1.0 - g) * cm1[i] + g * cm2[i];
                }
            }

            if (invert3x3(cm, cmInv)) {
                double[] xyzW = {
                        cmInv[0] * wbNeutral[0] + cmInv[1] * wbNeutral[1] + cmInv[2] * wbNeutral[2],
                        cmInv[3] * wbNeutral[0] + cmInv[4] * wbNeutral[1] + cmInv[5] * wbNeutral[2],
                        cmInv[6] * wbNeutral[0] + cmInv[7] * wbNeutral[1] + cmInv[8] * wbNeutral[2]
                };
                if (Math.abs(xyzW[1]) > 1e-6) {
                    xyzW[0] /= xyzW[1];
                    xyzW[2] /= xyzW[1];
                    xyzW[1] = 1.0;

                    double[] d50 = {0.96422, 1.0, 0.82521};
                    double[] srcC = new double[3];
                    double[] dstC = new double[3];
                    for (int r = 0; r < 3; r++) {
                        srcC[r] = M_BRADFORD[r * 3] * xyzW[0] + M_BRADFORD[r * 3 + 1] * xyzW[1] + M_BRADFORD[r * 3 + 2] * xyzW[2];
                        dstC[r] = M_BRADFORD[r * 3] * d50[0] + M_BRADFORD[r * 3 + 1] * d50[1] + M_BRADFORD[r * 3 + 2] * d50[2];
                    }
                    if (Math.abs(srcC[0]) > 1e-6 && Math.abs(srcC[1]) > 1e-6 && Math.abs(srcC[2]) > 1e-6) {
                        double[] diagB = new double[9];
                        for (int r = 0; r < 3; r++) {
                            double s = dstC[r] / srcC[r];
                            diagB[r * 3]     = s * M_BRADFORD[r * 3];
                            diagB[r * 3 + 1] = s * M_BRADFORD[r * 3 + 1];
                            diagB[r * 3 + 2] = s * M_BRADFORD[r * 3 + 2];
                        }
                        double[] mCa = new double[9];
                        double[] mCamD50 = new double[9];
                        double[] mBtUnwb = new double[9];
                        mat3Mul(M_BRADFORD_INV, diagB, mCa);
                        mat3Mul(mCa, cmInv, mCamD50);
                        mat3Mul(M_XYZ_D50_TO_BT2020_D65, mCamD50, mBtUnwb);

                        double[] prod = new double[9];
                        for (int r = 0; r < 3; r++) {
                            prod[r * 3]     = mBtUnwb[r * 3] * wbNeutral[0];
                            prod[r * 3 + 1] = mBtUnwb[r * 3 + 1] * wbNeutral[1];
                            prod[r * 3 + 2] = mBtUnwb[r * 3 + 2] * wbNeutral[2];
                        }
                        double meanRs = ((prod[0] + prod[1] + prod[2])
                                + (prod[3] + prod[4] + prod[5])
                                + (prod[6] + prod[7] + prod[8])) / 3.0;
                        if (Math.abs(meanRs) > 1e-6) {
                            double scale = 1.0 / meanRs;
                            for (int i = 0; i < 9; i++) outM[i] = (float) (prod[i] * scale);
                            return 2;
                        }
                    }
                }
            }
        }

        // Priority 3: Fallback M_SRGB_TO_BT2020
        for (int i = 0; i < 9; i++) outM[i] = (float) M_SRGB_TO_BT2020[i];
        return 0;
    }

    private static void resolveAtmosphereWb(double[] asn,
                                            float[] colorMatrix1,
                                            float[] colorMatrix2,
                                            int wbMode,
                                            float wbNaturalStrength,
                                            float sceneBv,
                                            double[] outFinalNeutral,
                                            double[] outAwbCct,
                                            double[] outFinalCct) {
        boolean hasCm1 = hasNonZero(colorMatrix1);
        boolean hasCm2 = hasNonZero(colorMatrix2);
        double[] cm1 = hasCm1 ? toDouble9(colorMatrix1) : M_XYZ_D50_TO_SRGB_D65;
        double[] cm2 = hasCm2 ? toDouble9(colorMatrix2) : null;

        double[] cm = Arrays.copyOf(cm1, 9);
        double[] cmInv = new double[9];
        double T = 5000.0;
        if (hasCm1 && hasCm2) {
            double invT1 = 1.0 / 6504.0;
            double invT2 = 1.0 / 2856.0;
            for (int it = 0; it < 6; it++) {
                double g = clamp((1.0 / T - invT1) / (invT2 - invT1), 0.0, 1.0);
                for (int i = 0; i < 9; i++) cm[i] = (1.0 - g) * cm1[i] + g * cm2[i];
                if (!invert3x3(cm, cmInv)) break;
                double[] xyzW = {
                        cmInv[0] * asn[0] + cmInv[1] * asn[1] + cmInv[2] * asn[2],
                        cmInv[3] * asn[0] + cmInv[4] * asn[1] + cmInv[5] * asn[2],
                        cmInv[6] * asn[0] + cmInv[7] * asn[1] + cmInv[8] * asn[2]
                };
                T = xyzToCctMcCamy(xyzW);
            }
        }
        if (!invert3x3(cm, cmInv)) return;
        double[] xyzAwb = {
                cmInv[0] * asn[0] + cmInv[1] * asn[1] + cmInv[2] * asn[2],
                cmInv[3] * asn[0] + cmInv[4] * asn[1] + cmInv[5] * asn[2],
                cmInv[6] * asn[0] + cmInv[7] * asn[1] + cmInv[8] * asn[2]
        };
        double[] cctDuv = new double[2];
        xyzToCctDuv(xyzAwb, cctDuv);
        double cctAwb = cctDuv[0];
        double duvAwb = cctDuv[1];
        outAwbCct[0] = cctAwb;
        outFinalCct[0] = cctAwb;

        if (wbMode == WB_MODE_RESTORE) return;

        double strScale = clamp(wbNaturalStrength, 0.0, 1.0) * 2.0;
        if (strScale <= 1e-4) return;

        double bv = (sceneBv > -90f) ? sceneBv : 6.0;
        double anchorM = 1e6 / 5200.0;
        double mAwb = 1e6 / clamp(cctAwb, 1800.0, 15000.0);
        double diffM = anchorM - mAwb;
        double beta0;
        double dmSat;
        if (mAwb >= anchorM) {
            double wOut = smoothstep(5.5, 8.5, bv);
            beta0 = lerp(0.16, 0.36, wOut) * strScale;
            dmSat = lerp(22.0, 55.0, wOut) * strScale;
        } else {
            double wCool = smoothstep(5600.0, 6600.0, cctAwb);
            beta0 = 0.10 * wCool * strScale;
            dmSat = 16.0 * strScale;
        }
        double dm = (dmSat > 1e-4) ? (dmSat * Math.tanh((beta0 * diffM) / dmSat)) : 0.0;
        double finalT = clamp(1e6 / (mAwb + dm), 1800.0, 15000.0);
        double finalDuv = duvAwb;
        if (dm < 0.0) {
            double duvCap = 0.0022 * Math.max(1.0, strScale);
            finalDuv = duvAwb + Math.min(duvCap, 0.000075 * (-dm));
        }
        outFinalCct[0] = finalT;

        double[] xyzFinal = new double[3];
        cctDuvToXyz(finalT, finalDuv, xyzFinal);
        double[] nCam = {
                cm[0] * xyzFinal[0] + cm[1] * xyzFinal[1] + cm[2] * xyzFinal[2],
                cm[3] * xyzFinal[0] + cm[4] * xyzFinal[1] + cm[5] * xyzFinal[2],
                cm[6] * xyzFinal[0] + cm[7] * xyzFinal[1] + cm[8] * xyzFinal[2]
        };
        if (nCam[0] > 1e-5 && nCam[1] > 1e-5 && nCam[2] > 1e-5) {
            double gScale = asn[1] / nCam[1];
            outFinalNeutral[0] = nCam[0] * gScale;
            outFinalNeutral[1] = nCam[1] * gScale;
            outFinalNeutral[2] = nCam[2] * gScale;
        }
    }

    private static void planckianUv(double T, double[] uv) {
        T = clamp(T, 1000.0, 15000.0);
        double T2 = T * T;
        uv[0] = (0.860117757 + 1.54118254e-4 * T + 1.28641212e-7 * T2)
                / (1.0 + 8.42420235e-4 * T + 7.08145163e-7 * T2);
        uv[1] = (0.317398726 + 4.22806245e-5 * T + 4.20481691e-8 * T2)
                / (1.0 - 2.89741816e-5 * T + 1.61456053e-7 * T2);
    }

    private static void planckianNormal(double T, double[] n) {
        double dT = Math.max(1.0, T * 0.001);
        double[] uv0 = new double[2];
        double[] uv1 = new double[2];
        planckianUv(T - dT, uv0);
        planckianUv(T + dT, uv1);
        double tx = uv1[0] - uv0[0];
        double ty = uv1[1] - uv0[1];
        double len = Math.hypot(tx, ty);
        if (len < 1e-12) {
            n[0] = 0.0;
            n[1] = 1.0;
        } else {
            n[0] = ty / len;
            n[1] = -tx / len;
        }
    }

    private static double xyzToCctMcCamy(double[] xyz) {
        double sum = xyz[0] + xyz[1] + xyz[2];
        if (sum < 1e-8) return 5000.0;
        double x = xyz[0] / sum;
        double y = xyz[1] / sum;
        double denom = 0.1858 - y;
        if (Math.abs(denom) < 1e-6) return 5000.0;
        double n = (x - 0.3320) / denom;
        double cct = 449.0 * n * n * n + 3525.0 * n * n + 6823.3 * n + 5520.33;
        return clamp(cct, 1800.0, 15000.0);
    }

    private static void xyzToCctDuv(double[] xyz, double[] outCctDuv) {
        double denom = xyz[0] + 15.0 * xyz[1] + 3.0 * xyz[2];
        if (denom < 1e-10) {
            outCctDuv[0] = 5200.0;
            outCctDuv[1] = 0.0;
            return;
        }
        double u = 4.0 * xyz[0] / denom;
        double v = 6.0 * xyz[1] / denom;
        double[] tmp = new double[2];
        double a = 1e6 / 15000.0;
        double b = 1e6 / 1800.0;
        double phi = 0.6180339887498949;
        double c = b - phi * (b - a);
        double d = a + phi * (b - a);
        double fc = dist2Mired(u, v, c, tmp);
        double fd = dist2Mired(u, v, d, tmp);
        for (int it = 0; it < 28; it++) {
            if (fc < fd) {
                b = d; d = c; fd = fc;
                c = b - phi * (b - a);
                fc = dist2Mired(u, v, c, tmp);
            } else {
                a = c; c = d; fc = fd;
                d = a + phi * (b - a);
                fd = dist2Mired(u, v, d, tmp);
            }
        }
        double T = clamp(1e6 / (0.5 * (a + b)), 1800.0, 15000.0);
        double[] up = new double[2];
        double[] n = new double[2];
        planckianUv(T, up);
        planckianNormal(T, n);
        outCctDuv[0] = T;
        outCctDuv[1] = (u - up[0]) * n[0] + (v - up[1]) * n[1];
    }

    private static double dist2Mired(double u, double v, double mired, double[] tmp) {
        planckianUv(1e6 / mired, tmp);
        double du = u - tmp[0];
        double dv = v - tmp[1];
        return du * du + dv * dv;
    }

    private static void cctDuvToXyz(double cctK, double duv, double[] xyz) {
        double T = clamp(cctK, 1800.0, 15000.0);
        double[] up = new double[2];
        double[] n = new double[2];
        planckianUv(T, up);
        planckianNormal(T, n);
        double u = up[0] + duv * n[0];
        double v = up[1] + duv * n[1];
        double d = 2.0 * u - 8.0 * v + 4.0;
        double x = (Math.abs(d) > 1e-8) ? (3.0 * u / d) : 0.3127;
        double y = (Math.abs(d) > 1e-8) ? (2.0 * v / d) : 0.3290;
        double ySafe = Math.max(1e-6, y);
        xyz[0] = x / ySafe;
        xyz[1] = 1.0;
        xyz[2] = Math.max(0.0, (1.0 - x - y) / ySafe);
    }

    private static boolean hasNonZero(float[] m) {
        if (m == null || m.length < 9) return false;
        for (int i = 0; i < 9; i++) {
            if (Math.abs(m[i]) > 1e-6f) return true;
        }
        return false;
    }

    private static double[] toDouble9(float[] f) {
        double[] d = new double[9];
        for (int i = 0; i < 9; i++) d[i] = f[i];
        return d;
    }

    private static boolean invert3x3(double[] m, double[] inv) {
        double a = m[0], b = m[1], c = m[2];
        double d = m[3], e = m[4], f = m[5];
        double g = m[6], h = m[7], i = m[8];
        double A = e * i - f * h;
        double B = -(d * i - f * g);
        double C = d * h - e * g;
        double D = -(b * i - c * h);
        double E = a * i - c * g;
        double F = -(a * h - b * g);
        double G = b * f - c * e;
        double H = -(a * f - c * d);
        double I = a * e - b * d;
        double det = a * A + b * B + c * C;
        if (Math.abs(det) < 1e-6) return false;
        double idet = 1.0 / det;
        inv[0] = A * idet; inv[1] = D * idet; inv[2] = G * idet;
        inv[3] = B * idet; inv[4] = E * idet; inv[5] = H * idet;
        inv[6] = C * idet; inv[7] = F * idet; inv[8] = I * idet;
        return true;
    }

    private static void mat3Mul(double[] a, double[] b, double[] out) {
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                out[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
            }
        }
    }

    private static double clamp(double v, double lo, double hi) {
        return Math.max(lo, Math.min(hi, v));
    }

    private static double smoothstep(double e0, double e1, double x) {
        double t = clamp((x - e0) / Math.max(1e-6, e1 - e0), 0.0, 1.0);
        return t * t * (3.0 - 2.0 * t);
    }

    private static double lerp(double a, double b, double t) {
        return a + (b - a) * t;
    }

    /**
     * Exact Java port of Stage-3 compute_global_roi_ev() (engine/develop/hdr_iso21496.cpp)
     * sampled directly from a RAW10 frame (20x15 = 300 Bayer quads, <0.05 ms, zero heap alloc).
     * Aligns Live Photo dynamic video exposure to the static cover's spotlight-immune GLOBAL_ROI
     * metering (center-weighted Gaussian geometric mean, sigma=0.36, P99.0 spotlight clamp).
     */
    public float resolveGlobalRoiExposureScaleRaw10(
            java.nio.ByteBuffer raw10Buf,
            int rowStrideBytes,
            int width,
            int height,
            int cfaId,
            float[] blRggb,
            float whiteLevel,
            float[] wbGains,
            float[] camToBt2020,
            float postRawBoost,
            float sceneBv,
            boolean hdrOn,
            float emaAlpha) {
        if (raw10Buf == null || width < 64 || height < 64) {
            return Math.max(0.5f, postRawBoost);
        }
        final int nCells = METER_GW * METER_GH;
        final float blMean = 0.25f * (blRggb[0] + blRggb[1] + blRggb[2] + blRggb[3]);
        final float invRange = 1.0f / Math.max(1.0f, whiteLevel - blMean);
        final float boost = Math.max(0.5f, Math.min(8.0f, postRawBoost > 0f ? postRawBoost : 1.0f));
        final int cap = raw10Buf.capacity();

        final float wyR = 0.2627f * camToBt2020[0] + 0.6780f * camToBt2020[3] + 0.0593f * camToBt2020[6];
        final float wyG = 0.2627f * camToBt2020[1] + 0.6780f * camToBt2020[4] + 0.0593f * camToBt2020[7];
        final float wyB = 0.2627f * camToBt2020[2] + 0.6780f * camToBt2020[5] + 0.0593f * camToBt2020[8];

        int idx = 0;
        for (int gy = 0; gy < METER_GH; gy++) {
            int y = (((gy * 2 + 1) * height) / (METER_GH * 2)) & ~1;
            if (y + 1 >= height) y = (height - 2) & ~1;
            int row0 = y * rowStrideBytes;
            int row1 = (y + 1) * rowStrideBytes;
            for (int gx = 0; gx < METER_GW; gx++) {
                int x = (((gx * 2 + 1) * width) / (METER_GW * 2)) & ~3;
                if (x + 3 >= width) x = (width - 4) & ~3;
                int grpOff = (x >> 2) * 5;
                if (row1 + grpOff + 5 > cap) {
                    meterGrid[idx] = 0.18f;
                    meterSorted[idx] = 0.18f;
                    idx++;
                    continue;
                }
                int r0b0 = raw10Buf.get(row0 + grpOff) & 0xFF;
                int r0b1 = raw10Buf.get(row0 + grpOff + 1) & 0xFF;
                int r0lo = raw10Buf.get(row0 + grpOff + 4) & 0xFF;
                int r1b0 = raw10Buf.get(row1 + grpOff) & 0xFF;
                int r1b1 = raw10Buf.get(row1 + grpOff + 1) & 0xFF;
                int r1lo = raw10Buf.get(row1 + grpOff + 4) & 0xFF;

                float p00 = (float) ((r0b0 << 2) | (r0lo & 0x03));
                float p01 = (float) ((r0b1 << 2) | ((r0lo >> 2) & 0x03));
                float p10 = (float) ((r1b0 << 2) | (r1lo & 0x03));
                float p11 = (float) ((r1b1 << 2) | ((r1lo >> 2) & 0x03));

                float rRaw, grRaw, gbRaw, bRaw;
                switch (cfaId & 3) {
                    case 0: // GBRG
                        gbRaw = p00; bRaw = p01; rRaw = p10; grRaw = p11; break;
                    case 2: // GRBG
                        grRaw = p00; rRaw = p01; bRaw = p10; gbRaw = p11; break;
                    case 3: // BGGR
                        bRaw = p00; gbRaw = p01; grRaw = p10; rRaw = p11; break;
                    default: // RGGB
                        rRaw = p00; grRaw = p01; gbRaw = p10; bRaw = p11; break;
                }
                float r01 = Math.max(0f, (rRaw - blRggb[0]) * invRange) * wbGains[0];
                float g01 = Math.max(0f, (0.5f * (grRaw + gbRaw) - 0.5f * (blRggb[1] + blRggb[2])) * invRange) * wbGains[1];
                float b01 = Math.max(0f, (bRaw - blRggb[3]) * invRange) * wbGains[2];
                float yLin = Math.max(0f, wyR * r01 + wyG * g01 + wyB * b01);
                float xVal = ((yLin * yLin) / (yLin + 0.0035f)) * boost;
                meterGrid[idx] = xVal;
                meterSorted[idx] = xVal;
                idx++;
            }
        }

        Arrays.sort(meterSorted, 0, nCells);
        float xP99 = meterSorted[Math.min(nCells - 1, (int) (nCells * 0.990f))];
        float hiCap = Math.max(1e-4f, xP99);

        final double inv2Sig2 = 0.5 / (0.36 * 0.36);
        final float invGw = 1.0f / METER_GW;
        final float invGh = 1.0f / METER_GH;
        double logSum = 0.0;
        double wSum = 0.0;
        for (int gy = 0; gy < METER_GH; gy++) {
            double dv = (gy + 0.5) * invGh - 0.5;
            for (int gx = 0; gx < METER_GW; gx++) {
                double du = (gx + 0.5) * invGw - 0.5;
                double w = Math.exp(-(du * du + dv * dv) * inv2Sig2);
                float v = Math.min(hiCap, Math.max(1e-4f, meterGrid[gy * METER_GW + gx]));
                logSum += w * Math.log(v);
                wSum += w;
            }
        }
        float lRoi = (wSum > 1e-9) ? (float) Math.exp(logSum / wSum) : 0.18f;

        float bv = (sceneBv > -90.0f) ? sceneBv : 6.0f;
        float nightT = (float) smoothstep(0.0, 3.5, bv);
        float lTarget = 0.18f * (float) lerp(0.60, 1.0, nightT);
        float evMaxEff = (float) lerp(0.35, 1.0, nightT);

        float ev = (float) (Math.log(lTarget / Math.max(lRoi, 1e-4f)) / Math.log(2.0));
        if (ev > 0.0f && xP99 > 0.05f) {
            float hlLimit = hdrOn ? 2.80f : 1.35f;
            float evHlCap = Math.max(0.0f, (float) (Math.log(hlLimit / xP99) / Math.log(2.0)));
            if (evHlCap < evMaxEff) {
                float softCap = (float) lerp(evHlCap, evMaxEff, 0.25);
                ev = Math.min(ev, softCap);
            }
        }
        ev = (float) clamp(ev, -0.3, Math.max(-0.3, evMaxEff));

        float a = Math.max(0.02f, Math.min(1.0f, emaAlpha));
        if (!hasGlobalEvHistory) {
            smoothGlobalEv = ev;
            hasGlobalEvHistory = true;
        } else {
            smoothGlobalEv += a * (ev - smoothGlobalEv);
        }
        return boost * (float) Math.pow(2.0, smoothGlobalEv);
    }
}
