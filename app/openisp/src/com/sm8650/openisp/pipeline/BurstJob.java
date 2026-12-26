package com.sm8650.openisp.pipeline;

import android.graphics.Bitmap;

import java.nio.ByteBuffer;

public final class BurstJob {
    public interface LiveCoverCallback {
        void onCoverReady(byte[] jpegBytes, boolean hasGainmap, String baseName,
                          Bitmap thumbnail, String engineLogSummary);
        void onCoverFailed(String error);
    }

    public final ByteBuffer[] frameBuffers;
    public final int width;
    public final int height;
    public final int[] rowStridesBytes;
    public final float[] blackLevels;
    public final float whiteLevel;
    public final float[] noiseProfiles;
    public final int cfaId;
    public final float iso;
    public final long exposureNs;
    public final float zoomRatio;
    public final float displayZoom;
    public final boolean iszActive;
    public final int profileSlot;
    public final String cameraId;
    public final float digitalCropZoom;
    public final float[] asShotNeutral;
    public final float[] colorMatrix1;
    public final float[] colorMatrix2;
    public final float[] colorCorrectionTransform;
    public final ByteBuffer lscMapBuf;
    public final int lscW;
    public final int lscH;
    public final int orientationDeg;
    public final float alphaShadow;
    public final float alphaHighlight;
    public final float hdrHeadroomStops;
    public final float postRawBoost;
    public final int wbMode;
    public final float wbStrength;
    public final int exposurePolicy;
    public final int roiType;
    public final float[] roiRect;
    public final float sceneBv;
    public final boolean saveDng;
    public final boolean mfsr15x;
    public final byte[] dngTemplateBytes;
    public final long captureTimeMs;
    public final Runnable onReleaseFrameBuffers;
    public float vibrance = 0.0f;
    public LiveCoverCallback liveCoverCallback = null;

    public BurstJob(
            ByteBuffer[] frameBuffers,
            int width,
            int height,
            int[] rowStridesBytes,
            float[] blackLevels,
            float whiteLevel,
            float[] noiseProfiles,
            int cfaId,
            float iso,
            long exposureNs,
            float zoomRatio,
            float displayZoom,
            boolean iszActive,
            int profileSlot,
            String cameraId,
            float digitalCropZoom,
            float[] asShotNeutral,
            float[] colorMatrix1,
            float[] colorMatrix2,
            float[] colorCorrectionTransform,
            ByteBuffer lscMapBuf,
            int lscW,
            int lscH,
            int orientationDeg,
            float alphaShadow,
            float alphaHighlight,
            float hdrHeadroomStops,
            float postRawBoost,
            boolean saveDng,
            byte[] dngTemplateBytes,
            long captureTimeMs) {
        this(frameBuffers, width, height, rowStridesBytes, blackLevels, whiteLevel, noiseProfiles,
                cfaId, iso, exposureNs, zoomRatio, displayZoom, iszActive, profileSlot, cameraId,
                digitalCropZoom, asShotNeutral, colorMatrix1, colorMatrix2, colorCorrectionTransform,
                lscMapBuf, lscW, lscH, orientationDeg, alphaShadow, alphaHighlight, hdrHeadroomStops,
                postRawBoost, 0, 0.50f, 0, 0, new float[]{0.325f, 0.325f, 0.675f, 0.675f}, 6.0f,
                saveDng, true, dngTemplateBytes, captureTimeMs, null);
    }

    public BurstJob(
            ByteBuffer[] frameBuffers,
            int width,
            int height,
            int[] rowStridesBytes,
            float[] blackLevels,
            float whiteLevel,
            float[] noiseProfiles,
            int cfaId,
            float iso,
            long exposureNs,
            float zoomRatio,
            float displayZoom,
            boolean iszActive,
            int profileSlot,
            String cameraId,
            float digitalCropZoom,
            float[] asShotNeutral,
            float[] colorMatrix1,
            float[] colorMatrix2,
            float[] colorCorrectionTransform,
            ByteBuffer lscMapBuf,
            int lscW,
            int lscH,
            int orientationDeg,
            float alphaShadow,
            float alphaHighlight,
            float hdrHeadroomStops,
            float postRawBoost,
            int wbMode,
            float wbStrength,
            int exposurePolicy,
            int roiType,
            float[] roiRect,
            float sceneBv,
            boolean saveDng,
            boolean mfsr15x,
            byte[] dngTemplateBytes,
            long captureTimeMs,
            Runnable onReleaseFrameBuffers) {
        this.frameBuffers = frameBuffers;
        this.width = width;
        this.height = height;
        this.rowStridesBytes = rowStridesBytes;
        this.blackLevels = blackLevels;
        this.whiteLevel = whiteLevel;
        this.noiseProfiles = noiseProfiles;
        this.cfaId = cfaId;
        this.iso = iso;
        this.exposureNs = exposureNs;
        this.zoomRatio = zoomRatio;
        this.displayZoom = displayZoom;
        this.iszActive = iszActive;
        this.profileSlot = profileSlot;
        this.cameraId = cameraId;
        this.digitalCropZoom = digitalCropZoom;
        this.asShotNeutral = asShotNeutral;
        this.colorMatrix1 = colorMatrix1;
        this.colorMatrix2 = colorMatrix2;
        this.colorCorrectionTransform = colorCorrectionTransform;
        this.lscMapBuf = lscMapBuf;
        this.lscW = lscW;
        this.lscH = lscH;
        this.orientationDeg = orientationDeg;
        this.alphaShadow = alphaShadow;
        this.alphaHighlight = alphaHighlight;
        this.hdrHeadroomStops = hdrHeadroomStops;
        this.postRawBoost = postRawBoost;
        this.wbMode = wbMode;
        this.wbStrength = wbStrength;
        this.exposurePolicy = exposurePolicy;
        this.roiType = roiType;
        this.roiRect = (roiRect != null && roiRect.length >= 4)
                ? roiRect : new float[]{0.325f, 0.325f, 0.675f, 0.675f};
        this.sceneBv = sceneBv;
        this.saveDng = saveDng;
        this.mfsr15x = mfsr15x;
        this.dngTemplateBytes = dngTemplateBytes;
        this.captureTimeMs = captureTimeMs;
        this.onReleaseFrameBuffers = onReleaseFrameBuffers;
    }
}
