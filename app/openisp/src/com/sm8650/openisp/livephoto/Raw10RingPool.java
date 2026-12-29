package com.sm8650.openisp.livephoto;

import com.sm8650.openisp.jni.RawPipeNative;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Fixed-size, reference-counted ring pool of MIPI RAW10 frames (4000x3000, ~15 MB/slot).
 *
 * Designed for zero-shutter-lag & overlapping rapid Live Photo capture:
 *   - Camera2 RAW10 30fps stream continuously writes into the oldest unpinned slot (refCount == 0).
 *   - When shutter fires at T, the caller pins up to 4 frames [T, T-1, T-2, T-3] (frame 0 = shutter
 *     anchor frame matching MotionPhotoPresentationTimestampUs).
 *   - If the user presses shutter again within 1.5s (even 0.1s later), overlapping frames are safely
 *     shared via refCount++ with zero conflict and zero Camera2 session interruption.
 */
public final class Raw10RingPool {

    public static final class FrameSlot {
        public final int slotIndex;
        public ByteBuffer raw10Buf; // tightly packed (width/4*5) * height bytes (nulled on deferred release)
        public final int tightRowBytes;
        public final int width;
        public final int height;

        // Per-frame metadata snapshot (copied at push time)
        public long seqId = -1L;
        public long sensorTsNs = -1L;
        public int iso = 100;
        public long expNs = 10_000_000L;
        public float postRawBoost = 1.0f;
        public float sceneBv = 6.0f;
        public final float[] blackLevel4 = {64f, 64f, 64f, 64f}; // raw 2x2 order for BurstJob
        public final float[] noiseProfile6 = {1e-4f, 1e-6f, 1e-4f, 1e-6f, 1e-4f, 1e-6f};
        public final float[] asShotNeutral3 = {0.5f, 1.0f, 0.6f};
        public final float[] colorCorrectionTransform9 = new float[9];
        public float[] lscGains = null;
        public int lscW = 0;
        public int lscH = 0;
        public boolean iszActive = false;

        int refCount = 0;

        FrameSlot(int slotIndex, int width, int height) {
            this.slotIndex = slotIndex;
            this.width = width;
            this.height = height;
            this.tightRowBytes = (width / 4) * 5;
            ByteBuffer nb = RawPipeNative.nativeAllocDirect(this.tightRowBytes * height);
            this.raw10Buf = (nb != null) ? nb : ByteBuffer.allocateDirect(this.tightRowBytes * height);
        }
    }

    private final Object lock = new Object();
    private final FrameSlot[] slots;
    private final int width;
    private final int height;
    private final int tightRowBytes;
    private byte[] rowScratch;
    private long nextSeqId = 1L;
    private boolean released = false;

    public Raw10RingPool(int capacity, int width, int height) {
        this.width = width;
        this.height = height;
        this.tightRowBytes = (width / 4) * 5;
        this.slots = new FrameSlot[Math.max(4, capacity)];
        for (int i = 0; i < this.slots.length; i++) {
            this.slots[i] = new FrameSlot(i, width, height);
        }
        this.rowScratch = new byte[this.tightRowBytes];
    }

    public int getWidth() { return width; }
    public int getHeight() { return height; }
    public int getTightRowBytes() { return tightRowBytes; }

    /**
     * Copy a new RAW10 frame + metadata into the oldest unpinned slot.
     * Returns the assigned sequence ID, or -1 if all slots are currently pinned.
     */
    public long pushFrame(
            ByteBuffer srcBuf,
            int srcRowStrideBytes,
            long sensorTsNs,
            int iso,
            long expNs,
            float postRawBoost,
            float sceneBv,
            float[] blackLevel4,
            float[] noiseProfile6,
            float[] asShotNeutral3,
            float[] cct9,
            float[] lscGains,
            int lscW,
            int lscH,
            boolean iszActive) {
        final FrameSlot target;
        synchronized (lock) {
            if (released) return -1L;
            FrameSlot best = null;
            for (FrameSlot s : slots) {
                if (s.refCount > 0) continue;
                if (best == null || s.seqId < best.seqId) {
                    best = s;
                }
            }
            if (best == null) return -1L;
            // Pin during copy so no reader sees a half-written buffer
            best.refCount = -1;
            target = best;
        }

        // Perform bulk copy outside lock (does not block concurrent readers)
        try {
            ByteBuffer dup = srcBuf.duplicate();
            ByteBuffer dst = target.raw10Buf;
            dst.clear();
            int totalTight = tightRowBytes * height;
            if (srcRowStrideBytes == tightRowBytes && dup.capacity() >= totalTight) {
                dup.position(0);
                dup.limit(totalTight);
                dst.put(dup);
            } else {
                if (rowScratch == null || rowScratch.length < tightRowBytes) {
                    rowScratch = new byte[tightRowBytes];
                }
                for (int y = 0; y < height; y++) {
                    dup.position(y * srcRowStrideBytes);
                    dup.get(rowScratch, 0, tightRowBytes);
                    dst.put(rowScratch, 0, tightRowBytes);
                }
            }
            dst.flip();

            target.sensorTsNs = sensorTsNs;
            target.iso = iso;
            target.expNs = expNs;
            target.postRawBoost = postRawBoost;
            target.sceneBv = sceneBv;
            if (blackLevel4 != null && blackLevel4.length >= 4) {
                System.arraycopy(blackLevel4, 0, target.blackLevel4, 0, 4);
            }
            if (noiseProfile6 != null && noiseProfile6.length >= 6) {
                System.arraycopy(noiseProfile6, 0, target.noiseProfile6, 0, 6);
            }
            if (asShotNeutral3 != null && asShotNeutral3.length >= 3) {
                System.arraycopy(asShotNeutral3, 0, target.asShotNeutral3, 0, 3);
            }
            if (cct9 != null && cct9.length >= 9) {
                System.arraycopy(cct9, 0, target.colorCorrectionTransform9, 0, 9);
            } else {
                Arrays.fill(target.colorCorrectionTransform9, 0f);
            }
            if (lscGains != null && lscW >= 2 && lscH >= 2) {
                if (target.lscGains == null || target.lscGains.length != lscGains.length) {
                    target.lscGains = new float[lscGains.length];
                }
                System.arraycopy(lscGains, 0, target.lscGains, 0, lscGains.length);
                target.lscW = lscW;
                target.lscH = lscH;
            } else {
                target.lscW = 0;
                target.lscH = 0;
            }
            target.iszActive = iszActive;

            synchronized (lock) {
                if (released) {
                    target.refCount = 0;
                    return -1L;
                }
                long id = nextSeqId++;
                target.seqId = id;
                target.refCount = 0;
                return id;
            }
        } catch (Throwable t) {
            synchronized (lock) {
                target.refCount = 0;
            }
            return -1L;
        }
    }

    /**
     * Pin up to {@code maxFrames} most recent completed RAW10 frames, ordered newest-first
     * so index 0 is the exact shutter-moment reference frame (T_shutter) and 1..N-1 are T-1, T-2, T-3.
     * Caller MUST invoke {@link #releasePinned(List)} once unpacked/consumed.
     */
    public List<FrameSlot> acquireLatestBurst(int maxFrames) {
        synchronized (lock) {
            if (released || maxFrames <= 0) return new ArrayList<>();
            List<FrameSlot> valid = new ArrayList<>(slots.length);
            for (FrameSlot s : slots) {
                if (s.seqId > 0 && s.refCount >= 0) {
                    valid.add(s);
                }
            }
            // Sort descending by seqId (newest = shutter anchor first)
            valid.sort((a, b) -> Long.compare(b.seqId, a.seqId));
            int take = Math.min(maxFrames, valid.size());
            List<FrameSlot> out = new ArrayList<>(take);
            for (int i = 0; i < take; i++) {
                FrameSlot s = valid.get(i);
                s.refCount++;
                out.add(s);
            }
            return out;
        }
    }

    public void releasePinned(List<FrameSlot> pinned) {
        if (pinned == null || pinned.isEmpty()) return;
        synchronized (lock) {
            for (FrameSlot s : pinned) {
                if (s != null && s.refCount > 0) {
                    s.refCount--;
                    if (released && s.refCount == 0 && s.raw10Buf != null) {
                        RawPipeNative.nativeFreeDirect(s.raw10Buf);
                        s.raw10Buf = null;
                    }
                }
            }
        }
    }

    public void release() {
        synchronized (lock) {
            if (released) return;
            released = true;
            for (FrameSlot s : slots) {
                s.seqId = -1L;
                if (s.refCount <= 0 && s.raw10Buf != null) {
                    s.refCount = 0;
                    RawPipeNative.nativeFreeDirect(s.raw10Buf);
                    s.raw10Buf = null;
                }
            }
        }
    }
}
