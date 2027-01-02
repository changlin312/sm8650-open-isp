package com.sm8650.openisp.audio;

/**
 * Runtime guard for devices/ROMs where one stereo mic channel in
 * {@code AudioSource.CAMCORDER + CHANNEL_IN_STEREO} is effectively dead/muted
 * (e.g. Meizu 21 + ColorOS port where Left RMS is ~-74 dB while Right is ~-43 dB).
 *
 * When one channel is consistently far quieter than the active channel, it mirrors
 * the active channel so both ears play at equal level. True stereo is untouched.
 */
public final class StereoDeadChannelGuard {
    private static final double MIN_ACTIVE_ABS = 48.0; // ~ -56.7 dBFS mean abs on 16-bit PCM
    private static final double DEAD_RATIO = 0.14;     // ~ -17 dB below active channel
    private static final double ALIVE_RATIO = 0.35;    // hysteresis to unlatch if channel truly recovers
    private static final double EMA_ALPHA = 0.08;
    private static final int LATCH_STREAK = 3;

    private double emaL = 0.0;
    private double emaR = 0.0;
    private boolean initialized = false;
    private int deadLeftStreak = 0;
    private int deadRightStreak = 0;
    private boolean latchedDeadLeft = false;
    private boolean latchedDeadRight = false;

    public void processPcm16Stereo(byte[] pcm, int validBytes) {
        if (pcm == null || validBytes < 4) return;
        final int frames = Math.min(validBytes, pcm.length) >> 2;
        if (frames <= 0) return;

        long sumAbsL = 0L;
        long sumAbsR = 0L;
        for (int i = 0; i < frames; i++) {
            final int o = i << 2;
            short l = (short) ((pcm[o] & 0xFF) | (pcm[o + 1] << 8));
            short r = (short) ((pcm[o + 2] & 0xFF) | (pcm[o + 3] << 8));
            sumAbsL += (l < 0) ? -l : l;
            sumAbsR += (r < 0) ? -r : r;
        }
        final double avgL = (double) sumAbsL / frames;
        final double avgR = (double) sumAbsR / frames;

        if (!initialized) {
            emaL = avgL;
            emaR = avgR;
            initialized = true;
        } else {
            emaL = emaL * (1.0 - EMA_ALPHA) + avgL * EMA_ALPHA;
            emaR = emaR * (1.0 - EMA_ALPHA) + avgR * EMA_ALPHA;
        }

        final boolean chunkLeftDead = (emaR > MIN_ACTIVE_ABS && emaL < emaR * DEAD_RATIO)
                || (avgR > MIN_ACTIVE_ABS && avgL < avgR * DEAD_RATIO);
        final boolean chunkRightDead = !chunkLeftDead && ((emaL > MIN_ACTIVE_ABS && emaR < emaL * DEAD_RATIO)
                || (avgL > MIN_ACTIVE_ABS && avgR < avgL * DEAD_RATIO));

        if (chunkLeftDead) {
            deadLeftStreak++;
            deadRightStreak = 0;
            if (deadLeftStreak >= LATCH_STREAK) {
                latchedDeadLeft = true;
                latchedDeadRight = false;
            }
        } else if (chunkRightDead) {
            deadRightStreak++;
            deadLeftStreak = 0;
            if (deadRightStreak >= LATCH_STREAK) {
                latchedDeadRight = true;
                latchedDeadLeft = false;
            }
        } else if (latchedDeadLeft && avgL > MIN_ACTIVE_ABS && avgL >= avgR * ALIVE_RATIO) {
            latchedDeadLeft = false;
            deadLeftStreak = 0;
        } else if (latchedDeadRight && avgR > MIN_ACTIVE_ABS && avgR >= avgL * ALIVE_RATIO) {
            latchedDeadRight = false;
            deadRightStreak = 0;
        } else if (!latchedDeadLeft && !latchedDeadRight) {
            deadLeftStreak = 0;
            deadRightStreak = 0;
        }

        final boolean mirrorRightToLeft = latchedDeadLeft || chunkLeftDead;
        final boolean mirrorLeftToRight = !mirrorRightToLeft && (latchedDeadRight || chunkRightDead);

        if (mirrorRightToLeft) {
            for (int i = 0; i < frames; i++) {
                final int o = i << 2;
                pcm[o] = pcm[o + 2];
                pcm[o + 1] = pcm[o + 3];
            }
        } else if (mirrorLeftToRight) {
            for (int i = 0; i < frames; i++) {
                final int o = i << 2;
                pcm[o + 2] = pcm[o];
                pcm[o + 3] = pcm[o + 1];
            }
        }
    }
}
