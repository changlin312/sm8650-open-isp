package com.sm8650.openisp.settings;

import android.content.Context;
import android.content.SharedPreferences;

/**
 * Centralized persistent settings store shared by MainActivity and SettingsActivity.
 */
public final class OpenIspSettings {
    public static final String PREFS_NAME = "openisp_prefs";

    public static final String KEY_JPEG_QUALITY    = "jpeg_quality";
    public static final String KEY_SAVE_DNG        = "save_dng";
    public static final String KEY_MFSR_15X        = "mfsr_1_5x";
    public static final String KEY_HDR_HEADROOM    = "hdr_headroom";
    public static final String KEY_WB_MODE         = "wb_mode";
    public static final String KEY_WB_STRENGTH     = "wb_strength";
    public static final String KEY_VIBRANCE        = "global_vibrance";
    public static final String KEY_EXP_POLICY      = "exp_policy";
    public static final String KEY_LIVE_VIDEO_GAIN = "live_video_gain";
    public static final String KEY_BURST_FRAMES    = "burst_frames";
    public static final String KEY_FULL_AI_ALPHA   = "full_ai_alpha";
    public static final String KEY_SHOW_ENG_HUD    = "show_eng_hud";
    public static final String KEY_SHOW_LEVEL      = "show_level";
    public static final String KEY_VIDEO_BITRATE   = "video_bitrate_mbps";
    public static final String KEY_VIDEO_EIS       = "video_eis";
    public static final String KEY_GALLERY_APP     = "gallery_app";

    public static final int GALLERY_GOOGLE_PHOTOS  = 0;
    public static final int GALLERY_SYSTEM         = 1;

    // Factory defaults
    public static final int     DEFAULT_JPEG_QUALITY  = 92;
    public static final boolean DEFAULT_SAVE_DNG      = false;
    public static final boolean DEFAULT_MFSR_15X      = true;
    public static final float   DEFAULT_HDR_HEADROOM  = 2.3f;
    public static final int     DEFAULT_WB_MODE       = 0;     // 0=自然, 1=还原
    public static final float   DEFAULT_WB_STRENGTH   = 0.50f; // [0.00, 1.00], step 0.05 (0.50 = v3 default)
    public static final float   DEFAULT_VIBRANCE      = 0.00f; // [0.00, 1.00], step 0.05 (0.00 = neutral)
    public static final int     DEFAULT_EXP_POLICY    = 0;     // 0=全局ROI, 1=旧基线
    public static final float   DEFAULT_LIVE_VIDEO_GAIN = 0.56f; // [0.30, 0.90], step 0.02 (calibration)
    public static final int     DEFAULT_BURST_FRAMES  = 0;     // 0=自动(4/6/8f), 4, 6, 8
    public static final boolean DEFAULT_FULL_AI_ALPHA = false; // false=自适应(0.85/0.15), true=全AI(1.0)
    public static final boolean DEFAULT_SHOW_ENG_HUD  = false;
    public static final boolean DEFAULT_SHOW_LEVEL    = true;
    public static final int     DEFAULT_VIDEO_BITRATE = 180;   // Mbps [20..240]
    public static final boolean DEFAULT_VIDEO_EIS     = false; // false=Pure OIS (zero crop), true=OIS+EIS
    public static final int     DEFAULT_GALLERY_APP   = GALLERY_GOOGLE_PHOTOS; // 0=Google Photos, 1=System Gallery

    private OpenIspSettings() {}

    public static SharedPreferences prefs(Context ctx) {
        return ctx.getApplicationContext().getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE);
    }

    public static int getJpegQuality(Context ctx) {
        return Math.max(80, Math.min(100, prefs(ctx).getInt(KEY_JPEG_QUALITY, DEFAULT_JPEG_QUALITY)));
    }

    public static void setJpegQuality(Context ctx, int q) {
        prefs(ctx).edit().putInt(KEY_JPEG_QUALITY, Math.max(80, Math.min(100, q))).apply();
    }

    public static boolean getSaveDng(Context ctx) {
        return prefs(ctx).getBoolean(KEY_SAVE_DNG, DEFAULT_SAVE_DNG);
    }

    public static void setSaveDng(Context ctx, boolean v) {
        prefs(ctx).edit().putBoolean(KEY_SAVE_DNG, v).apply();
    }

    public static boolean getMfsr15x(Context ctx) {
        return prefs(ctx).getBoolean(KEY_MFSR_15X, DEFAULT_MFSR_15X);
    }

    public static void setMfsr15x(Context ctx, boolean v) {
        prefs(ctx).edit().putBoolean(KEY_MFSR_15X, v).apply();
    }

    public static float getHdrHeadroom(Context ctx) {
        float v = prefs(ctx).getFloat(KEY_HDR_HEADROOM, DEFAULT_HDR_HEADROOM);
        return Math.max(0.0f, Math.min(3.0f, v));
    }

    public static void setHdrHeadroom(Context ctx, float stops) {
        prefs(ctx).edit().putFloat(KEY_HDR_HEADROOM, Math.max(0.0f, Math.min(3.0f, stops))).apply();
    }

    public static int getWbMode(Context ctx) {
        int v = prefs(ctx).getInt(KEY_WB_MODE, DEFAULT_WB_MODE);
        return (v == 1) ? 1 : 0;
    }

    public static void setWbMode(Context ctx, int mode) {
        prefs(ctx).edit().putInt(KEY_WB_MODE, (mode == 1) ? 1 : 0).apply();
    }

    public static float getWbStrength(Context ctx) {
        float v = prefs(ctx).getFloat(KEY_WB_STRENGTH, DEFAULT_WB_STRENGTH);
        int steps = Math.max(0, Math.min(20, Math.round(v / 0.05f)));
        return steps * 0.05f;
    }

    public static void setWbStrength(Context ctx, float strength) {
        int steps = Math.max(0, Math.min(20, Math.round(strength / 0.05f)));
        prefs(ctx).edit().putFloat(KEY_WB_STRENGTH, steps * 0.05f).apply();
    }

    public static float getVibrance(Context ctx) {
        float v = prefs(ctx).getFloat(KEY_VIBRANCE, DEFAULT_VIBRANCE);
        int steps = Math.max(0, Math.min(20, Math.round(v / 0.05f)));
        return steps * 0.05f;
    }

    public static void setVibrance(Context ctx, float vibrance) {
        int steps = Math.max(0, Math.min(20, Math.round(vibrance / 0.05f)));
        prefs(ctx).edit().putFloat(KEY_VIBRANCE, steps * 0.05f).apply();
    }

    public static int getExpPolicy(Context ctx) {
        int v = prefs(ctx).getInt(KEY_EXP_POLICY, DEFAULT_EXP_POLICY);
        return (v == 1) ? 1 : 0;
    }

    public static void setExpPolicy(Context ctx, int policy) {
        prefs(ctx).edit().putInt(KEY_EXP_POLICY, (policy == 1) ? 1 : 0).apply();
    }

    public static float getLiveVideoGain(Context ctx) {
        float v = prefs(ctx).getFloat(KEY_LIVE_VIDEO_GAIN, DEFAULT_LIVE_VIDEO_GAIN);
        int steps = Math.max(15, Math.min(45, Math.round(v / 0.02f)));
        return steps * 0.02f;
    }

    public static void setLiveVideoGain(Context ctx, float gain) {
        int steps = Math.max(15, Math.min(45, Math.round(gain / 0.02f)));
        prefs(ctx).edit().putFloat(KEY_LIVE_VIDEO_GAIN, steps * 0.02f).apply();
    }

    public static int getBurstFrames(Context ctx) {
        int v = prefs(ctx).getInt(KEY_BURST_FRAMES, DEFAULT_BURST_FRAMES);
        if (v == 0 || v == 4 || v == 6 || v == 8) return v;
        return DEFAULT_BURST_FRAMES;
    }

    public static void setBurstFrames(Context ctx, int frames) {
        int clean = (frames == 4 || frames == 6 || frames == 8) ? frames : 0;
        prefs(ctx).edit().putInt(KEY_BURST_FRAMES, clean).apply();
    }

    public static boolean getFullAiAlpha(Context ctx) {
        return prefs(ctx).getBoolean(KEY_FULL_AI_ALPHA, DEFAULT_FULL_AI_ALPHA);
    }

    public static void setFullAiAlpha(Context ctx, boolean v) {
        prefs(ctx).edit().putBoolean(KEY_FULL_AI_ALPHA, v).apply();
    }

    public static boolean getShowEngHud(Context ctx) {
        return prefs(ctx).getBoolean(KEY_SHOW_ENG_HUD, DEFAULT_SHOW_ENG_HUD);
    }

    public static void setShowEngHud(Context ctx, boolean v) {
        prefs(ctx).edit().putBoolean(KEY_SHOW_ENG_HUD, v).apply();
    }

    public static boolean getShowLevel(Context ctx) {
        return prefs(ctx).getBoolean(KEY_SHOW_LEVEL, DEFAULT_SHOW_LEVEL);
    }

    public static void setShowLevel(Context ctx, boolean v) {
        prefs(ctx).edit().putBoolean(KEY_SHOW_LEVEL, v).apply();
    }

    public static int getVideoBitrateMbps(Context ctx) {
        int v = prefs(ctx).getInt(KEY_VIDEO_BITRATE, DEFAULT_VIDEO_BITRATE);
        int snapped = Math.round(v / 10.0f) * 10;
        return Math.max(20, Math.min(240, snapped));
    }

    public static void setVideoBitrateMbps(Context ctx, int mbps) {
        int snapped = Math.round(mbps / 10.0f) * 10;
        prefs(ctx).edit().putInt(KEY_VIDEO_BITRATE, Math.max(20, Math.min(240, snapped))).apply();
    }

    public static boolean getVideoEis(Context ctx) {
        return prefs(ctx).getBoolean(KEY_VIDEO_EIS, DEFAULT_VIDEO_EIS);
    }

    public static void setVideoEis(Context ctx, boolean v) {
        prefs(ctx).edit().putBoolean(KEY_VIDEO_EIS, v).apply();
    }

    public static int getGalleryApp(Context ctx) {
        int v = prefs(ctx).getInt(KEY_GALLERY_APP, DEFAULT_GALLERY_APP);
        return (v == GALLERY_SYSTEM) ? GALLERY_SYSTEM : GALLERY_GOOGLE_PHOTOS;
    }

    public static void setGalleryApp(Context ctx, int galleryApp) {
        int clean = (galleryApp == GALLERY_SYSTEM) ? GALLERY_SYSTEM : GALLERY_GOOGLE_PHOTOS;
        prefs(ctx).edit().putInt(KEY_GALLERY_APP, clean).apply();
    }

    public static void resetAllToDefaults(Context ctx) {
        prefs(ctx).edit()
                .putInt(KEY_JPEG_QUALITY, DEFAULT_JPEG_QUALITY)
                .putBoolean(KEY_SAVE_DNG, DEFAULT_SAVE_DNG)
                .putBoolean(KEY_MFSR_15X, DEFAULT_MFSR_15X)
                .putFloat(KEY_HDR_HEADROOM, DEFAULT_HDR_HEADROOM)
                .putInt(KEY_WB_MODE, DEFAULT_WB_MODE)
                .putFloat(KEY_WB_STRENGTH, DEFAULT_WB_STRENGTH)
                .putFloat(KEY_VIBRANCE, DEFAULT_VIBRANCE)
                .putInt(KEY_EXP_POLICY, DEFAULT_EXP_POLICY)
                .putInt(KEY_BURST_FRAMES, DEFAULT_BURST_FRAMES)
                .putBoolean(KEY_FULL_AI_ALPHA, DEFAULT_FULL_AI_ALPHA)
                .putBoolean(KEY_SHOW_ENG_HUD, DEFAULT_SHOW_ENG_HUD)
                .putBoolean(KEY_SHOW_LEVEL, DEFAULT_SHOW_LEVEL)
                .putInt(KEY_VIDEO_BITRATE, DEFAULT_VIDEO_BITRATE)
                .putBoolean(KEY_VIDEO_EIS, DEFAULT_VIDEO_EIS)
                .putInt(KEY_GALLERY_APP, DEFAULT_GALLERY_APP)
                .apply();
    }
}
