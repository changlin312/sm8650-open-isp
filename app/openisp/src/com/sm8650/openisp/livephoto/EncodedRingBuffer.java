package com.sm8650.openisp.livephoto;

import android.media.MediaCodec;
import android.media.MediaFormat;
import android.media.MediaMuxer;
import android.util.Log;

import java.io.File;
import java.nio.ByteBuffer;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Shared circular GOP + AAC packet buffer for continuous 3-second Live Photo recording.
 *
 * Key property for overlapping rapid shutter presses:
 *   - MediaCodec runs continuously; encoded packets are immutable byte[] objects stored in memory.
 *   - Pressing shutter at t=0.0s (S1) and again at t=0.6s (S2) registers two independent
 *     PendingSlice windows on the SAME ring buffer.
 *   - Overlapping packets in [-0.9s .. +1.5s] are zero-copy shared between S1 and S2 with zero
 *     encoder restarts, zero frame drops, and zero conflicts.
 */
public final class EncodedRingBuffer {
    private static final String TAG = "OpenISP_LiveRing";

    private static final long BASE_RETENTION_US = 2_400_000L; // Keep >= 2.4s pre-roll by default
    private static final long MAX_RETENTION_US  = 6_500_000L; // Safety cap (~13-16 MB @ 16 Mbps)

    public interface SliceCallback {
        void onMp4Ready(long shotId, File mp4File, long presentationTimestampUs, int videoFrames, long durationUs);
        void onMp4Failed(long shotId, String reason);
    }

    private static final class Packet {
        final byte[] data;
        final long ptsUs;
        final int flags;

        Packet(byte[] data, long ptsUs, int flags) {
            this.data = data;
            this.ptsUs = ptsUs;
            this.flags = flags;
        }

        boolean isKeyFrame() {
            return (flags & MediaCodec.BUFFER_FLAG_KEY_FRAME) != 0;
        }
    }

    private static final class PendingSlice {
        final long shotId;
        final long shutterPtsUs;
        final long preRollUs;
        final long postRollUs;
        final int orientationHintDeg;
        final File outFile;
        final SliceCallback callback;

        PendingSlice(long shotId, long shutterPtsUs, long preRollUs, long postRollUs,
                     int orientationHintDeg, File outFile, SliceCallback callback) {
            this.shotId = shotId;
            this.shutterPtsUs = shutterPtsUs;
            this.preRollUs = preRollUs;
            this.postRollUs = postRollUs;
            this.orientationHintDeg = orientationHintDeg;
            this.outFile = outFile;
            this.callback = callback;
        }

        long targetStartUs() { return shutterPtsUs - preRollUs; }
        long targetEndUs()   { return shutterPtsUs + postRollUs; }
    }

    private final Object lock = new Object();
    private final ArrayDeque<Packet> videoPackets = new ArrayDeque<>(256);
    private final ArrayDeque<Packet> audioPackets = new ArrayDeque<>(512);
    private final List<PendingSlice> pendingSlices = new ArrayList<>();
    private final ExecutorService muxExecutor = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "OpenISP-LiveMp4Mux");
        t.setPriority(Thread.NORM_PRIORITY - 1);
        return t;
    });

    private MediaFormat videoFormat = null;
    private MediaFormat audioFormat = null;
    private long latestVideoPtsUs = -1L;
    private boolean released = false;

    public void setVideoFormat(MediaFormat fmt) {
        synchronized (lock) {
            this.videoFormat = fmt;
        }
    }

    public void setAudioFormat(MediaFormat fmt) {
        synchronized (lock) {
            this.audioFormat = fmt;
        }
    }

    public long getLatestVideoPtsUs() {
        synchronized (lock) {
            return latestVideoPtsUs;
        }
    }

    public void pushVideoPacket(ByteBuffer buf, MediaCodec.BufferInfo info) {
        if (buf == null || info.size <= 0) return;
        if ((info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0) return;
        byte[] copy = new byte[info.size];
        buf.position(info.offset);
        buf.get(copy, 0, info.size);
        Packet pkt = new Packet(copy, info.presentationTimeUs, info.flags);

        List<Runnable> readyJobs = null;
        synchronized (lock) {
            if (released) return;
            videoPackets.addLast(pkt);
            if (pkt.ptsUs > latestVideoPtsUs) {
                latestVideoPtsUs = pkt.ptsUs;
            }
            readyJobs = collectReadySlicesLocked(false);
            trimOldPacketsLocked();
        }
        if (readyJobs != null) {
            for (Runnable job : readyJobs) {
                muxExecutor.execute(job);
            }
        }
    }

    public void pushAudioPacket(ByteBuffer buf, MediaCodec.BufferInfo info) {
        if (buf == null || info.size <= 0) return;
        if ((info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0) return;
        byte[] copy = new byte[info.size];
        buf.position(info.offset);
        buf.get(copy, 0, info.size);
        Packet pkt = new Packet(copy, info.presentationTimeUs, info.flags);

        synchronized (lock) {
            if (released) return;
            audioPackets.addLast(pkt);
            trimOldPacketsLocked();
        }
    }

    /**
     * Request a 3-second MP4 slice centered around {@code shutterPtsUs} ([shutter-preRoll, shutter+postRoll]).
     * Safe to call multiple times within 1.5s; overlapping packets are shared zero-copy.
     */
    public void requestSlice(
            long shotId,
            long shutterPtsUs,
            long preRollUs,
            long postRollUs,
            int orientationHintDeg,
            File outFile,
            SliceCallback callback) {
        List<Runnable> readyJobs = null;
        synchronized (lock) {
            if (released) {
                if (callback != null) callback.onMp4Failed(shotId, "RingBuffer released");
                return;
            }
            pendingSlices.add(new PendingSlice(
                    shotId, shutterPtsUs, preRollUs, postRollUs, orientationHintDeg, outFile, callback));
            readyJobs = collectReadySlicesLocked(false);
        }
        if (readyJobs != null) {
            for (Runnable job : readyJobs) {
                muxExecutor.execute(job);
            }
        }
    }

    /**
     * Flush all pending slices immediately (e.g. user exits Live Photo mode before post-roll completes).
     */
    public void flushPendingAndReset() {
        List<Runnable> jobs;
        synchronized (lock) {
            jobs = collectReadySlicesLocked(true);
            videoPackets.clear();
            audioPackets.clear();
            latestVideoPtsUs = -1L;
            videoFormat = null;
            audioFormat = null;
        }
        if (jobs != null) {
            for (Runnable job : jobs) {
                muxExecutor.execute(job);
            }
        }
    }

    public void release() {
        flushPendingAndReset();
        synchronized (lock) {
            released = true;
        }
        muxExecutor.shutdown();
    }

    private List<Runnable> collectReadySlicesLocked(boolean forceAll) {
        if (pendingSlices.isEmpty()) return null;
        List<Runnable> jobs = null;
        Iterator<PendingSlice> it = pendingSlices.iterator();
        while (it.hasNext()) {
            PendingSlice sl = it.next();
            if (forceAll || (latestVideoPtsUs >= sl.targetEndUs())) {
                it.remove();
                Runnable job = buildMuxJobLocked(sl);
                if (jobs == null) jobs = new ArrayList<>(2);
                jobs.add(job);
            }
        }
        return jobs;
    }

    private Runnable buildMuxJobLocked(PendingSlice sl) {
        final MediaFormat vFmt = this.videoFormat;
        final MediaFormat aFmt = this.audioFormat;
        if (vFmt == null || videoPackets.isEmpty()) {
            return () -> {
                if (sl.callback != null) sl.callback.onMp4Failed(sl.shotId, "No video frames buffered");
            };
        }

        // Find the latest IDR keyframe <= targetStartUs (or earliest IDR if buffer is shorter)
        long targetStart = sl.targetStartUs();
        long targetEnd = sl.targetEndUs();
        long chosenIdrPts = -1L;
        long firstIdrPts = -1L;
        for (Packet p : videoPackets) {
            if (p.isKeyFrame()) {
                if (firstIdrPts < 0) firstIdrPts = p.ptsUs;
                if (p.ptsUs <= targetStart) {
                    chosenIdrPts = p.ptsUs;
                }
            }
        }
        if (chosenIdrPts < 0) chosenIdrPts = firstIdrPts;
        if (chosenIdrPts < 0) {
            return () -> {
                if (sl.callback != null) sl.callback.onMp4Failed(sl.shotId, "No IDR keyframe in ring");
            };
        }

        // Snapshot immutable packet references (zero-copy sharing across overlapping slices!)
        final List<Packet> vSnap = new ArrayList<>(120);
        long firstVPts = -1L;
        long lastVPts = -1L;
        for (Packet p : videoPackets) {
            if (p.ptsUs < chosenIdrPts) continue;
            if (p.ptsUs > targetEnd) break;
            vSnap.add(p);
            if (firstVPts < 0) firstVPts = p.ptsUs;
            lastVPts = p.ptsUs;
        }
        if (vSnap.isEmpty() || firstVPts < 0) {
            return () -> {
                if (sl.callback != null) sl.callback.onMp4Failed(sl.shotId, "Empty video slice");
            };
        }

        final long startPts = firstVPts;
        final long endPts = Math.max(firstVPts, lastVPts);
        final List<Packet> aSnap = new ArrayList<>(200);
        if (aFmt != null && !audioPackets.isEmpty()) {
            for (Packet p : audioPackets) {
                if (p.ptsUs < startPts) continue;
                if (p.ptsUs > endPts) break;
                aSnap.add(p);
            }
        }

        final long presentationTsUs = Math.max(0L, Math.min(endPts - startPts, sl.shutterPtsUs - startPts));

        return () -> {
            MediaMuxer muxer = null;
            boolean muxerStarted = false;
            try {
                File parent = sl.outFile.getParentFile();
                if (parent != null && !parent.exists()) parent.mkdirs();
                muxer = new MediaMuxer(sl.outFile.getAbsolutePath(), MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
                muxer.setOrientationHint(((sl.orientationHintDeg % 360) + 360) % 360);

                int vTrack = muxer.addTrack(vFmt);
                int aTrack = (!aSnap.isEmpty() && aFmt != null) ? muxer.addTrack(aFmt) : -1;
                muxer.start();
                muxerStarted = true;

                MediaCodec.BufferInfo bi = new MediaCodec.BufferInfo();
                for (Packet p : vSnap) {
                    long relPts = Math.max(0L, p.ptsUs - startPts);
                    bi.set(0, p.data.length, relPts, p.flags);
                    muxer.writeSampleData(vTrack, ByteBuffer.wrap(p.data), bi);
                }
                if (aTrack >= 0) {
                    for (Packet p : aSnap) {
                        long relPts = Math.max(0L, p.ptsUs - startPts);
                        bi.set(0, p.data.length, relPts, p.flags);
                        muxer.writeSampleData(aTrack, ByteBuffer.wrap(p.data), bi);
                    }
                }
                muxer.stop();
                muxerStarted = false;
                muxer.release();
                muxer = null;

                if (sl.callback != null) {
                    sl.callback.onMp4Ready(sl.shotId, sl.outFile, presentationTsUs, vSnap.size(), endPts - startPts);
                }
            } catch (Throwable t) {
                Log.e(TAG, "Mux MP4 slice failed shotId=" + sl.shotId, t);
                if (muxer != null) {
                    try { if (muxerStarted) muxer.stop(); } catch (Exception ignored) {}
                    try { muxer.release(); } catch (Exception ignored) {}
                }
                if (sl.outFile.exists()) {
                    //noinspection ResultOfMethodCallIgnored
                    sl.outFile.delete();
                }
                if (sl.callback != null) {
                    sl.callback.onMp4Failed(sl.shotId, t.getMessage());
                }
            }
        };
    }

    private void trimOldPacketsLocked() {
        if (latestVideoPtsUs < 0) return;
        long keepSince = latestVideoPtsUs - BASE_RETENTION_US;
        for (PendingSlice sl : pendingSlices) {
            long need = sl.targetStartUs() - 600_000L; // keep 0.6s extra to guarantee prior IDR
            if (need < keepSince) keepSince = need;
        }
        long hardFloor = latestVideoPtsUs - MAX_RETENTION_US;
        if (keepSince < hardFloor) keepSince = hardFloor;

        // Keep at least one IDR at or before keepSince
        long lastIdrBeforeFloor = -1L;
        for (Packet p : videoPackets) {
            if (p.isKeyFrame() && p.ptsUs <= keepSince) {
                lastIdrBeforeFloor = p.ptsUs;
            }
        }
        long videoEvictBefore = (lastIdrBeforeFloor >= 0) ? lastIdrBeforeFloor : keepSince;
        while (!videoPackets.isEmpty() && videoPackets.peekFirst().ptsUs < videoEvictBefore) {
            videoPackets.pollFirst();
        }
        while (!audioPackets.isEmpty() && audioPackets.peekFirst().ptsUs < videoEvictBefore) {
            audioPackets.pollFirst();
        }
    }
}
