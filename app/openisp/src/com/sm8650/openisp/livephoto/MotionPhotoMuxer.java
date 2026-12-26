package com.sm8650.openisp.livephoto;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

/**
 * Android Motion Photo Format 1.0 (v2) + Ultra HDR (GainMap + MPF) binary muxer.
 *
 * File layout produced (zero trailing padding bytes):
 *   [Primary JPEG (updated APP1 XMP + offset-adjusted APP2 MPF)]
 *   [Secondary GainMap JPEG (preserved verbatim if Ultra HDR)]
 *   [MP4 video container (appended tightly at EOF)]
 *
 * Spec compliance:
 *   - Namespace GCamera="http://ns.google.com/photos/1.0/camera/"
 *   - GCamera:MotionPhoto="1", GCamera:MotionPhotoVersion="1",
 *     GCamera:MotionPhotoPresentationTimestampUs="<ptsUs>"
 *   - Container:Directory rdf:Seq order: Primary -> GainMap (if HDR) -> MotionPhoto (last)
 *   - APP2 MPF MPEntry[0].size and MPEntry[1..N].offset adjusted by exact XMP delta bytes
 *     so Ultra HDR GainMap decoding remains 100% intact on Android 14+ / ColorOS / Google Photos.
 */
public final class MotionPhotoMuxer {
    private static final byte[] XMP_HEADER =
            "http://ns.adobe.com/xap/1.0/\0".getBytes(StandardCharsets.US_ASCII);
    private static final byte[] MPF_HEADER =
            new byte[]{'M', 'P', 'F', 0x00};

    private MotionPhotoMuxer() {}

    /**
     * Mux a JPEG (either plain SDR or Android Ultra HDR with Secondary GainMap + MPF)
     * with an MP4 video stream into a single standard Android Motion Photo v2 JPEG.
     *
     * @param jpegBytes               Complete JPEG bytes from Bitmap.compress() (Primary + optional GainMap)
     * @param mp4Stream               InputStream of the MP4 file (must match mp4LengthBytes exactly)
     * @param mp4LengthBytes          Exact byte length of the MP4 payload
     * @param presentationTimestampUs Shutter frame timestamp in microseconds within the MP4 (or -1 if unknown)
     * @param out                     Destination OutputStream
     */
    public static void mux(
            byte[] jpegBytes,
            InputStream mp4Stream,
            long mp4LengthBytes,
            long presentationTimestampUs,
            OutputStream out) throws IOException {
        if (jpegBytes == null || jpegBytes.length < 4
                || (jpegBytes[0] & 0xFF) != 0xFF || (jpegBytes[1] & 0xFF) != 0xD8) {
            throw new IOException("Invalid JPEG SOI header");
        }
        if (mp4Stream == null || mp4LengthBytes <= 0) {
            throw new IOException("Invalid MP4 stream or length: " + mp4LengthBytes);
        }

        // 1. Parse Primary JPEG header segments up to SOS (0xFFDA)
        final List<Segment> segments = new ArrayList<>();
        int pos = 2;
        int sosOffset = -1;
        int xmpIndex = -1;
        int mpfIndex = -1;

        while (pos + 2 <= jpegBytes.length) {
            if ((jpegBytes[pos] & 0xFF) != 0xFF) {
                throw new IOException("Unexpected non-marker byte at offset " + pos);
            }
            while (pos < jpegBytes.length && (jpegBytes[pos] & 0xFF) == 0xFF) {
                pos++;
            }
            if (pos >= jpegBytes.length) break;
            int marker = jpegBytes[pos] & 0xFF;
            int markerStart = pos - 1;
            pos++;

            if (marker == 0xDA) { // SOS
                sosOffset = markerStart;
                break;
            }
            if (marker == 0xD8 || marker == 0xD9 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) {
                segments.add(new Segment(marker, markerStart, 2, null));
                continue;
            }
            if (pos + 2 > jpegBytes.length) {
                throw new IOException("Truncated JPEG segment length at " + markerStart);
            }
            int segLen = ((jpegBytes[pos] & 0xFF) << 8) | (jpegBytes[pos + 1] & 0xFF);
            if (segLen < 2 || pos + segLen > jpegBytes.length) {
                throw new IOException("Invalid JPEG segment length " + segLen + " at " + markerStart);
            }
            int payloadStart = pos + 2;
            int payloadLen = segLen - 2;
            byte[] payload = new byte[payloadLen];
            System.arraycopy(jpegBytes, payloadStart, payload, 0, payloadLen);

            int idx = segments.size();
            segments.add(new Segment(marker, markerStart, 2 + segLen, payload));

            if (marker == 0xE1 && xmpIndex < 0 && startsWith(payload, XMP_HEADER)) {
                xmpIndex = idx;
            } else if (marker == 0xE2 && mpfIndex < 0 && startsWith(payload, MPF_HEADER)) {
                mpfIndex = idx;
            }
            pos += segLen;
        }

        if (sosOffset < 0) {
            throw new IOException("JPEG SOS marker not found");
        }

        // 2. Detect existing GainMap length (if Ultra HDR) from existing XMP or MPF
        long gainMapLength = 0;
        String oldXmp = null;
        if (xmpIndex >= 0) {
            byte[] xp = segments.get(xmpIndex).payload;
            oldXmp = new String(xp, XMP_HEADER.length, xp.length - XMP_HEADER.length, StandardCharsets.UTF_8);
            gainMapLength = extractGainMapLengthFromXmp(oldXmp);
        }

        // 3. Build new XMP payload (preserving Ultra HDR GainMap item before MotionPhoto item)
        String newXmpStr = buildMotionPhotoXmp(oldXmp, gainMapLength, mp4LengthBytes, presentationTimestampUs);
        byte[] newXmpUtf8 = newXmpStr.getBytes(StandardCharsets.UTF_8);
        byte[] newXmpPayload = new byte[XMP_HEADER.length + newXmpUtf8.length];
        System.arraycopy(XMP_HEADER, 0, newXmpPayload, 0, XMP_HEADER.length);
        System.arraycopy(newXmpUtf8, 0, newXmpPayload, XMP_HEADER.length, newXmpUtf8.length);
        if (newXmpPayload.length + 2 > 0xFFFF) {
            throw new IOException("XMP payload exceeds 64KB APP1 limit: " + newXmpPayload.length);
        }

        // 4. Compute exact header delta and patch APP1 XMP + APP2 MPF
        int deltaBytes;
        if (xmpIndex >= 0) {
            Segment oldSeg = segments.get(xmpIndex);
            deltaBytes = (newXmpPayload.length + 4) - oldSeg.totalLength;
            oldSeg.payload = newXmpPayload;
            oldSeg.totalLength = newXmpPayload.length + 4;
        } else {
            // Insert new APP1 XMP right after JFIF/EXIF (or at index 0)
            int insertAt = 0;
            while (insertAt < segments.size()
                    && (segments.get(insertAt).marker == 0xE0 || segments.get(insertAt).marker == 0xE1)) {
                insertAt++;
            }
            segments.add(insertAt, new Segment(0xE1, -1, newXmpPayload.length + 4, newXmpPayload));
            if (mpfIndex >= insertAt) {
                mpfIndex++;
            }
            deltaBytes = newXmpPayload.length + 4;
        }

        // Patch APP2 MPF offsets whenever header size changed before MPF
        // Note: MPF offsets for secondary images are relative to the MPF TIFF header (mpfStart + 8).
        // When XMP precedes MPF, BOTH MPF start and secondary image start shift by +deltaBytes,
        // so relative MPEntry[1].offset stays unchanged while MPEntry[0].size grows by +deltaBytes!
        // When XMP is AFTER MPF, MPF start does NOT move while secondary image shifts by +deltaBytes,
        // so BOTH MPEntry[0].size and MPEntry[1].offset grow by +deltaBytes!
        if (mpfIndex >= 0 && deltaBytes != 0) {
            boolean xmpBeforeMpf = (xmpIndex >= 0) ? (xmpIndex < mpfIndex) : true;
            patchMpfSegment(segments.get(mpfIndex).payload, deltaBytes, xmpBeforeMpf);
        }

        // 5. Write SOI + patched header segments + rest of JPEG (SOS..Primary EOI + Secondary GainMap)
        out.write(0xFF);
        out.write(0xD8);
        for (Segment seg : segments) {
            out.write(0xFF);
            out.write(seg.marker);
            if (seg.payload != null) {
                int lenField = seg.payload.length + 2;
                out.write((lenField >> 8) & 0xFF);
                out.write(lenField & 0xFF);
                out.write(seg.payload);
            }
        }
        out.write(jpegBytes, sosOffset, jpegBytes.length - sosOffset);

        // 6. Append MP4 bytes tightly at EOF
        byte[] buf = new byte[65536];
        long copied = 0;
        int n;
        while ((n = mp4Stream.read(buf)) != -1) {
            out.write(buf, 0, n);
            copied += n;
        }
        if (copied != mp4LengthBytes) {
            throw new IOException("MP4 length mismatch: declared=" + mp4LengthBytes + " written=" + copied);
        }
        out.flush();
    }

    /**
     * Convenience overload that returns the muxed Motion Photo as a byte array (useful for tests).
     */
    public static byte[] muxToBytes(
            byte[] jpegBytes,
            byte[] mp4Bytes,
            long presentationTimestampUs) throws IOException {
        ByteArrayOutputStream baos = new ByteArrayOutputStream(jpegBytes.length + mp4Bytes.length + 2048);
        mux(jpegBytes, new java.io.ByteArrayInputStream(mp4Bytes), mp4Bytes.length, presentationTimestampUs, baos);
        return baos.toByteArray();
    }

    private static String buildMotionPhotoXmp(
            String existingXmp,
            long gainMapLength,
            long mp4LengthBytes,
            long presentationTimestampUs) {
        boolean hasGainMap = gainMapLength > 0
                || (existingXmp != null && existingXmp.contains("Item:Semantic=\"GainMap\""));
        StringBuilder sb = new StringBuilder(1024);
        sb.append("<x:xmpmeta xmlns:x=\"adobe:ns:meta/\" x:xmptk=\"Adobe XMP Core 5.1.2\">\n");
        sb.append("  <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n");
        sb.append("    <rdf:Description rdf:about=\"\"\n");
        sb.append("        xmlns:GCamera=\"http://ns.google.com/photos/1.0/camera/\"\n");
        sb.append("        xmlns:Container=\"http://ns.google.com/photos/1.0/container/\"\n");
        sb.append("        xmlns:Item=\"http://ns.google.com/photos/1.0/container/item/\"\n");
        if (hasGainMap) {
            sb.append("        xmlns:hdrgm=\"http://ns.adobe.com/hdr-gain-map/1.0/\"\n");
            sb.append("        hdrgm:Version=\"1.0\"\n");
        }
        sb.append("        GCamera:MotionPhoto=\"1\"\n");
        sb.append("        GCamera:MotionPhotoVersion=\"1\"\n");
        sb.append("        GCamera:MotionPhotoPresentationTimestampUs=\"")
                .append(presentationTimestampUs >= 0 ? presentationTimestampUs : -1)
                .append("\">\n");
        sb.append("      <Container:Directory>\n");
        sb.append("        <rdf:Seq>\n");
        sb.append("          <rdf:li rdf:parseType=\"Resource\">\n");
        sb.append("            <Container:Item\n");
        sb.append("                Item:Semantic=\"Primary\"\n");
        sb.append("                Item:Mime=\"image/jpeg\"/>\n");
        sb.append("          </rdf:li>\n");
        if (hasGainMap && gainMapLength > 0) {
            sb.append("          <rdf:li rdf:parseType=\"Resource\">\n");
            sb.append("            <Container:Item\n");
            sb.append("                Item:Semantic=\"GainMap\"\n");
            sb.append("                Item:Mime=\"image/jpeg\"\n");
            sb.append("                Item:Length=\"").append(gainMapLength).append("\"/>\n");
            sb.append("          </rdf:li>\n");
        }
        sb.append("          <rdf:li rdf:parseType=\"Resource\">\n");
        sb.append("            <Container:Item\n");
        sb.append("                Item:Semantic=\"MotionPhoto\"\n");
        sb.append("                Item:Mime=\"video/mp4\"\n");
        sb.append("                Item:Length=\"").append(mp4LengthBytes).append("\"/>\n");
        sb.append("          </rdf:li>\n");
        sb.append("        </rdf:Seq>\n");
        sb.append("      </Container:Directory>\n");
        sb.append("    </rdf:Description>\n");
        sb.append("  </rdf:RDF>\n");
        sb.append("</x:xmpmeta>\n");
        return sb.toString();
    }

    private static long extractGainMapLengthFromXmp(String xmp) {
        if (xmp == null) return 0;
        int gmIdx = xmp.indexOf("GainMap");
        if (gmIdx < 0) return 0;
        int itemStart = xmp.lastIndexOf("<Container:Item", gmIdx);
        int itemEnd = xmp.indexOf("/>", gmIdx);
        if (itemStart < 0 || itemEnd < 0 || itemEnd <= itemStart) return 0;
        String item = xmp.substring(itemStart, itemEnd);
        int lenKey = item.indexOf("Item:Length=\"");
        if (lenKey < 0) return 0;
        int valStart = lenKey + "Item:Length=\"".length();
        int valEnd = item.indexOf('"', valStart);
        if (valEnd <= valStart) return 0;
        try {
            return Long.parseLong(item.substring(valStart, valEnd).trim());
        } catch (NumberFormatException e) {
            return 0;
        }
    }

    /**
     * Update APP2 MPF TIFF MPEntry sizes/offsets after modifying the Primary JPEG header.
     *
     * Per CIPA DC-007 (MPF):
     *   - MPEntry[0] is the primary image: offset=0, size=primaryJpegBytes (grows by +deltaBytes).
     *   - MPEntry[i>=1] offsets are relative to the start of the MPF TIFF header ("MM"/"II").
     *     If the XMP edit occurred BEFORE MPF, both MPF and the secondary images shifted by +deltaBytes,
     *     so relative offsets are unchanged!
     *     If the XMP edit occurred AFTER MPF, MPF stayed put while secondary images shifted by +deltaBytes,
     *     so MPEntry[i>=1].offset must be incremented by +deltaBytes.
     */
    private static void patchMpfSegment(byte[] mpfPayload, int deltaBytes, boolean xmpBeforeMpf) {
        if (mpfPayload == null || mpfPayload.length < 16) return;
        int tiffStart = 4; // after "MPF\0"
        boolean bigEndian;
        if (mpfPayload[tiffStart] == 'M' && mpfPayload[tiffStart + 1] == 'M') {
            bigEndian = true;
        } else if (mpfPayload[tiffStart] == 'I' && mpfPayload[tiffStart + 1] == 'I') {
            bigEndian = false;
        } else {
            return;
        }
        int ifdRel = readU32(mpfPayload, tiffStart + 4, bigEndian);
        int ifdPos = tiffStart + ifdRel;
        if (ifdPos + 2 > mpfPayload.length) return;
        int entryCount = readU16(mpfPayload, ifdPos, bigEndian);
        for (int i = 0; i < entryCount; i++) {
            int ePos = ifdPos + 2 + i * 12;
            if (ePos + 12 > mpfPayload.length) break;
            int tag = readU16(mpfPayload, ePos, bigEndian);
            int count = readU32(mpfPayload, ePos + 4, bigEndian);
            int valOrOff = readU32(mpfPayload, ePos + 8, bigEndian);
            if (tag == 0xB002) { // MPEntry
                int mpEntryStart = tiffStart + valOrOff;
                int numImages = count / 16;
                for (int m = 0; m < numImages; m++) {
                    int mPos = mpEntryStart + m * 16;
                    if (mPos + 16 > mpfPayload.length) break;
                    int imgSize = readU32(mpfPayload, mPos + 4, bigEndian);
                    int imgOff = readU32(mpfPayload, mPos + 8, bigEndian);
                    if (m == 0) {
                        if (imgSize > 0) {
                            writeU32(mpfPayload, mPos + 4, imgSize + deltaBytes, bigEndian);
                        }
                    } else if (!xmpBeforeMpf && imgOff > 0) {
                        writeU32(mpfPayload, mPos + 8, imgOff + deltaBytes, bigEndian);
                    }
                }
                break;
            }
        }
    }

    private static boolean startsWith(byte[] data, byte[] prefix) {
        if (data == null || data.length < prefix.length) return false;
        for (int i = 0; i < prefix.length; i++) {
            if (data[i] != prefix[i]) return false;
        }
        return true;
    }

    private static int readU16(byte[] b, int off, boolean be) {
        if (be) {
            return ((b[off] & 0xFF) << 8) | (b[off + 1] & 0xFF);
        }
        return (b[off] & 0xFF) | ((b[off + 1] & 0xFF) << 8);
    }

    private static int readU32(byte[] b, int off, boolean be) {
        if (be) {
            return ((b[off] & 0xFF) << 24)
                    | ((b[off + 1] & 0xFF) << 16)
                    | ((b[off + 2] & 0xFF) << 8)
                    | (b[off + 3] & 0xFF);
        }
        return (b[off] & 0xFF)
                | ((b[off + 1] & 0xFF) << 8)
                | ((b[off + 2] & 0xFF) << 16)
                | ((b[off + 3] & 0xFF) << 24);
    }

    private static void writeU32(byte[] b, int off, int val, boolean be) {
        if (be) {
            b[off] = (byte) ((val >>> 24) & 0xFF);
            b[off + 1] = (byte) ((val >>> 16) & 0xFF);
            b[off + 2] = (byte) ((val >>> 8) & 0xFF);
            b[off + 3] = (byte) (val & 0xFF);
        } else {
            b[off] = (byte) (val & 0xFF);
            b[off + 1] = (byte) ((val >>> 8) & 0xFF);
            b[off + 2] = (byte) ((val >>> 16) & 0xFF);
            b[off + 3] = (byte) ((val >>> 24) & 0xFF);
        }
    }

    private static final class Segment {
        final int marker;
        final int origOffset;
        int totalLength;
        byte[] payload;

        Segment(int marker, int origOffset, int totalLength, byte[] payload) {
            this.marker = marker;
            this.origOffset = origOffset;
            this.totalLength = totalLength;
            this.payload = payload;
        }
    }
}
