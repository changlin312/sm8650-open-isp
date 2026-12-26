package com.sm8650.openisp.jni;

import java.nio.ByteBuffer;

public final class RawPipeNative {
    static {
        System.loadLibrary("myrawpipe");
    }

    private RawPipeNative() {}

    public static native long nativeCreate(
            String nativeLibDir,
            String modelBinPath,
            String modelBinIszPath,
            String noiseProfilePath,
            String noiseProfileIszPath,
            String noiseProfileUwPath,
            boolean enableOpenCL,
            boolean enableIon);

    public static native String nativeSelfTest(long handle);

    /**
     * Returns patched 16-bit linear DNG bytes if saveDng=true and template provided, else null.
     * Writes rotated RGBA8 pixels into outRgbaBuf, [outW, outH, rawW, rawH] into outDims,
     * and [clAlloc, upload, align, wiener, dl, s2Wall, s2Npu, s3Dev, total, nEff] into outTimings.
     */
    public static native byte[] nativeProcessBurst(
            long handle,
            ByteBuffer[] frameBuffers,
            int width,
            int height,
            int[] rowStridesBytes,
            float[] blackLevels,
            float whiteLevel,
            float[] noiseProfiles,
            int cfaId,
            float iso,
            float zoomRatio,
            boolean iszActive,
            int profileSlot,
            float digitalZoom,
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
            ByteBuffer outRgbaBuf,
            ByteBuffer outGainmapBuf,
            int[] outDims,
            float[] outGmParams,
            double[] outTimings);

    public static native void nativeDestroy(long handle);
}
