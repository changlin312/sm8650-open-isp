package com.sm8650.openisp.camera;

import java.util.Locale;

public final class ExposureControlState {
    public static final int[] ISO_STOPS = {
            100, 125, 160, 200, 250, 320, 400, 500,
            640, 800, 1000, 1250, 1600, 2000, 2500, 3200,
            4000, 5000, 6400, 8000, 10000, 12800
    };

    public static final long[] SHUTTER_STOPS_NS = {
            125_000L,       // 1/8000s
            250_000L,       // 1/4000s
            500_000L,       // 1/2000s
            1_000_000L,     // 1/1000s
            2_000_000L,     // 1/500s
            4_000_000L,     // 1/250s
            8_000_000L,     // 1/125s
            10_000_000L,    // 1/100s
            16_666_667L,    // 1/60s
            20_000_000L,    // 1/50s
            33_333_333L,    // 1/30s
            66_666_667L,    // 1/15s
            125_000_000L,   // 1/8s
            250_000_000L,   // 1/4s
            500_000_000L,   // 0.5s
            1_000_000_000L, // 1s
            2_000_000_000L, // 2s
            4_000_000_000L, // 4s
            8_000_000_000L, // 8s
            15_000_000_000L,// 15s
            30_000_000_000L // 30s
    };

    public static final float[] EV_STOPS = new float[25];

    static {
        for (int i = 0; i < EV_STOPS.length; i++) {
            EV_STOPS[i] = (i - 12) / 6.0f;
        }
    }

    public boolean isoLocked = false;
    public int manualIso = 100;

    public boolean shutterLocked = false;
    public long manualExpNs = 10_000_000L;

    public boolean evLocked = false;
    public float manualEv = 0.0f;

    public ExposureControlState() {}

    public ExposureControlState copy() {
        ExposureControlState c = new ExposureControlState();
        c.isoLocked = this.isoLocked;
        c.manualIso = this.manualIso;
        c.shutterLocked = this.shutterLocked;
        c.manualExpNs = this.manualExpNs;
        c.evLocked = this.evLocked;
        c.manualEv = this.manualEv;
        return c;
    }

    public boolean hasAnyLock() {
        return isoLocked || shutterLocked || evLocked;
    }

    public void resetAll() {
        isoLocked = false;
        shutterLocked = false;
        evLocked = false;
        manualEv = 0.0f;
    }

    public static int nearestIsoIndex(int iso) {
        int best = 0;
        double bestDiff = Double.MAX_VALUE;
        double logTarget = Math.log(Math.max(1, iso));
        for (int i = 0; i < ISO_STOPS.length; i++) {
            double d = Math.abs(Math.log(ISO_STOPS[i]) - logTarget);
            if (d < bestDiff) {
                bestDiff = d;
                best = i;
            }
        }
        return best;
    }

    public static int nearestShutterIndex(long expNs) {
        int best = 0;
        double bestDiff = Double.MAX_VALUE;
        double logTarget = Math.log(Math.max(1L, expNs));
        for (int i = 0; i < SHUTTER_STOPS_NS.length; i++) {
            double d = Math.abs(Math.log(SHUTTER_STOPS_NS[i]) - logTarget);
            if (d < bestDiff) {
                bestDiff = d;
                best = i;
            }
        }
        return best;
    }

    public static int nearestEvIndex(float ev) {
        int best = 12;
        float bestDiff = Float.MAX_VALUE;
        for (int i = 0; i < EV_STOPS.length; i++) {
            float d = Math.abs(EV_STOPS[i] - ev);
            if (d < bestDiff) {
                bestDiff = d;
                best = i;
            }
        }
        return best;
    }

    public static int[] filterIsoStops(int minIso, int maxIso) {
        int count = 0;
        for (int v : ISO_STOPS) {
            if (v >= minIso && v <= maxIso) count++;
        }
        if (count == 0) return new int[]{minIso, maxIso};
        int[] out = new int[count];
        int k = 0;
        for (int v : ISO_STOPS) {
            if (v >= minIso && v <= maxIso) out[k++] = v;
        }
        return out;
    }

    public static long[] filterShutterStops(long minExpNs, long maxExpNs) {
        int count = 0;
        for (long v : SHUTTER_STOPS_NS) {
            if (v >= minExpNs && v <= maxExpNs) count++;
        }
        if (count == 0) return new long[]{minExpNs, maxExpNs};
        long[] out = new long[count];
        int k = 0;
        for (long v : SHUTTER_STOPS_NS) {
            if (v >= minExpNs && v <= maxExpNs) out[k++] = v;
        }
        return out;
    }

    public static String formatShutter(long expNs) {
        if (expNs <= 0L) return "-";
        double sec = expNs / 1e9;
        if (sec < 0.35) {
            long denom = Math.max(1L, Math.round(1.0 / sec));
            return String.format(Locale.US, "1/%ds", denom);
        }
        if (sec < 1.0) {
            return String.format(Locale.US, "%.1fs", sec);
        }
        if (Math.abs(sec - Math.round(sec)) < 0.05) {
            return String.format(Locale.US, "%ds", Math.round(sec));
        }
        return String.format(Locale.US, "%.1fs", sec);
    }

    public static String formatEv(float ev) {
        if (Math.abs(ev) < 0.02f) return "0.0";
        return String.format(Locale.US, "%+.1f", ev);
    }
}
