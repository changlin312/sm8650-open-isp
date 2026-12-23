package com.sm8650.openisp.pipeline;

import android.content.Context;
import android.content.res.AssetFileDescriptor;
import android.util.Log;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;

public final class AssetExtractor {
    private static final String TAG = "OpenISP";
    public static final String MODEL_NAME = "pmrid_hp3_eld_v1_w8a16_v75.bin";
    public static final String MODEL_ISZ_NAME = "pmrid_hp3_isz_v1_w8a16_v75.bin";
    public static final String NOISE_PROFILE_NAME = "hp3_eld_noise_profile_1.0x.json";
    public static final String NOISE_PROFILE_ISZ_NAME = "hp3_eld_noise_profile_2.0x.json";
    public static final String NOISE_PROFILE_UW_NAME = "uw_eld_noise_profile_0.7x.json";

    private AssetExtractor() {}

    public static File extractModelAsset(Context ctx, String assetFileName) throws IOException {
        File outDir = new File(ctx.getFilesDir(), "models");
        if (!outDir.exists() && !outDir.mkdirs()) {
            throw new IOException("Failed to create dir: " + outDir.getAbsolutePath());
        }
        File outFile = new File(outDir, assetFileName);
        String assetPath = "models/" + assetFileName;

        long expectedLen = -1;
        try (AssetFileDescriptor afd = ctx.getAssets().openFd(assetPath)) {
            expectedLen = afd.getLength();
        } catch (IOException ignored) {
            // Asset may be compressed; compare after copy
        }

        if (outFile.isFile() && expectedLen > 0 && outFile.length() == expectedLen) {
            return outFile;
        }

        File tmp = new File(outDir, assetFileName + ".tmp");
        try (InputStream is = ctx.getAssets().open(assetPath);
             FileOutputStream fos = new FileOutputStream(tmp)) {
            byte[] buf = new byte[65536];
            int n;
            while ((n = is.read(buf)) >= 0) {
                fos.write(buf, 0, n);
            }
            fos.flush();
        }
        if (outFile.exists() && !outFile.delete()) {
            throw new IOException("Cannot replace " + outFile.getAbsolutePath());
        }
        if (!tmp.renameTo(outFile)) {
            throw new IOException("Cannot rename tmp to " + outFile.getAbsolutePath());
        }
        Log.i(TAG, "Extracted asset " + assetPath + " -> " + outFile.getAbsolutePath() + " (" + outFile.length() + " B)");
        return outFile;
    }
}
