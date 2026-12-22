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
            String noiseProfilePath,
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
            float[] asShotNeutral,
            float[] colorMatrix1,
            ByteBuffer lscMapBuf,
            int lscW,
            int lscH,
            int orientationDeg,
            float alphaShadow,
            float alphaHighlight,
            boolean saveDng,
            byte[] dngTemplateBytes,
            ByteBuffer outRgbaBuf,
            int[] outDims,
            double[] outTimings);

    public static native void nativeDestroy(long handle);
}
