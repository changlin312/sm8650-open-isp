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
            float vibrance,
            int exposurePolicy,
            int roiType,
            float[] roiRect,
            float sceneBv,
            boolean saveDng,
            boolean mfsr15x,
            boolean preferYuv420,
            byte[] dngTemplateBytes,
            ByteBuffer outRgbaBuf,
            ByteBuffer outGainmapBuf,
            int[] outDims,
            float[] outGmParams,
            double[] outTimings);

    public static native void nativeDestroy(long handle);

    /**
     * Unpack MIPI CSI-2 RAW10 (5 bytes per 4 pixels) into tightly packed uint16_t (width * 2 bytes/row)
     * DirectByteBuffer suitable for nativeProcessBurst().
     */
    public static native boolean nativeUnpackRaw10ToU16(
            ByteBuffer srcRaw10,
            int srcRowStrideBytes,
            ByteBuffer dstU16,
            int width,
            int height);

    /** Allocate native off-heap DirectByteBuffer (outside Android ART 512MB Java heap limit). */
    public static native ByteBuffer nativeAllocDirect(int sizeBytes);

    /** Free a DirectByteBuffer previously allocated by nativeAllocDirect(). */
    public static native void nativeFreeDirect(ByteBuffer buf);

    /** Returns true if native libjpeg-turbo + libultrahdr encoder is compiled in. */
    public static native boolean nativeIsUhdrEncoderAvailable();

    /**
     * Fast native parallel 2-thread libjpeg-turbo NEON + libultrahdr ISO 21496-1 JPEG encoder
     * with full APP1 EXIF & Display P3 ICC, plus <0.5ms square RGBA thumbnail generation.
     */
    public static native byte[] nativeEncodeUhdrJpeg(
            ByteBuffer pixelBuf,
            boolean isYuv420,
            int width,
            int height,
            int quality,
            ByteBuffer gmBuf,
            int gmW,
            int gmH,
            float[] gmParams,
            String make,
            String model,
            int iso,
            long exposureNs,
            String dateTime,
            float focalLengthMm,
            float fNumber,
            int focalLength35mm,
            String lensModel,
            ByteBuffer outThumbRgbaBuf,
            int thumbSize);

    // ===== Video NPU Denoiser (GLES 3.2 <-> HTP v75 zero-copy AHB bridge) =====
    public static native long nativeVideoDenoiseCreate(String nativeLibDir, String modelBinPath);
    public static native boolean nativeVideoDenoiseGetGlHandles(long handle, int[] outHandles8);
    public static native String nativeVideoDenoiseGetInfo(long handle);
    public static native boolean nativeVideoDenoiseGetDeltaQuant(long handle, double[] outScaleZeroPoint2);
    public static native boolean nativeVideoDenoiseExecute(long handle, boolean coldStart, double[] outNpuMs);
    public static native int nativeVideoDenoiseSwapPrev(long handle);
    public static native void nativeVideoDenoiseReset(long handle);
    public static native void nativeVideoDenoiseDestroy(long handle);
}
