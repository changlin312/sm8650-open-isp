#!/system/bin/sh
# ==============================================================================
# sm8650-open-isp Phase 0 Read-Only Device Probe (runs as root via `su -c sh`)
# STRICTLY READ-ONLY: writes zero files to the device.
# ==============================================================================

echo "===== 1. SYSTEM & MIXED ROM ====="
echo "DATE=$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo "ID=$(id)"
echo "UNAME=$(uname -a)"
echo "SELINUX=$(getenforce)"
for prop in \
  ro.board.platform \
  ro.soc.model \
  ro.soc.manufacturer \
  ro.hardware \
  ro.product.model \
  ro.product.device \
  ro.product.brand \
  ro.product.vendor.model \
  ro.product.vendor.device \
  ro.product.vendor.brand \
  ro.build.version.release \
  ro.build.version.sdk \
  ro.build.fingerprint \
  ro.vendor.build.fingerprint \
  ro.hardware.vulkan \
  ro.hardware.egl
do
  echo "$prop=$(getprop "$prop")"
done

echo ""
echo "----- /data/adb/modules (read-only listing) -----"
ls -la /data/adb/modules/ 2>&1

echo ""
echo "===== 2. FASTRPC / cDSP / HEXAGON HTP v75 ====="
echo "----- Device nodes -----"
ls -laZ /dev/fastrpc* /dev/adsprpc* /dev/cdsp* 2>&1

echo ""
echo "----- Running DSP / FastRPC daemons -----"
ps -AZ 2>/dev/null | grep -iE 'cdsp|adsp|fastrpc|qnn|hexagon' | grep -v grep || echo "(none matched)"

echo ""
echo "----- Core FastRPC / QNN libraries in /vendor/lib64 -----"
ls -la /vendor/lib64/libcdsprpc* /vendor/lib64/libadsprpc* /vendor/lib64/libQnn* /vendor/lib64/libfastrpc* 2>&1

echo ""
echo "----- DSP / RFSA directories -----"
ls -la /vendor/lib/rfsa/adsp/ 2>&1
echo "--- /vendor/lib/rfsa/dsp/ ---"
ls -la /vendor/lib/rfsa/dsp/ 2>&1
echo "--- /vendor/dsp/cdsp/ ---"
ls -la /vendor/dsp/cdsp/ 2>&1

echo ""
echo "----- Searching for cDSP / HTP / v75 / QNN / FastRPC / unsigned assets -----"
find /vendor/dsp /vendor/lib/rfsa /vendor/lib64 /odm/lib/rfsa /odm/lib64 -maxdepth 3 \
  \( -iname '*cdsp*' -o -iname '*htp*' -o -iname '*v75*' -o -iname '*qnn*' -o -iname '*fastrpc*' -o -iname '*unsigned*' \) \
  2>/dev/null | sort

echo ""
echo "----- Searching for fastrpc_shell* -----"
find /vendor /odm /system -name '*fastrpc_shell*' 2>/dev/null | sort

echo ""
echo "----- Remoteproc state -----"
for p in /sys/class/remoteproc/remoteproc*; do
  if [ -d "$p" ]; then
    echo "$p: name=$(cat "$p/name" 2>/dev/null) state=$(cat "$p/state" 2>/dev/null)"
  fi
done

echo ""
echo "----- dmesg: fastrpc / cdsp / remoteproc (tail 40) -----"
dmesg 2>/dev/null | grep -iE 'fastrpc|cdsp|remoteproc' | tail -n 40 || echo "(no matches)"

echo ""
echo "----- dmesg: SELinux AVC denials for cdsp/fastrpc/dsp/qnn (tail 20) -----"
dmesg 2>/dev/null | grep -iE 'avc:.*(cdsp|fastrpc|dsp|qnn)' | tail -n 20 || echo "(none)"

echo ""
echo "===== 3. ADRENO 750 GPU (VULKAN / OPENCL) ====="
ls -la /vendor/lib64/libOpenCL* /vendor/lib64/hw/vulkan* /vendor/lib64/egl/libGLESv2_adreno* 2>&1
echo "--- /vendor/lib64/libCB* / libdmabuf* / libvndksupport* ---"
ls -la /vendor/lib64/libCB* /vendor/lib64/libgsl* 2>&1
echo "--- SurfaceFlinger GPU/Vulkan ---"
dumpsys SurfaceFlinger 2>/dev/null | grep -iE 'GLES|Vulkan|Adreno' | head -n 20

echo ""
echo "===== PROBE COMPLETE ====="
