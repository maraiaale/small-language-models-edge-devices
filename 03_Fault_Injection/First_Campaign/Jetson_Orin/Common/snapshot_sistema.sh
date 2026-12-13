#!/bin/bash
# Capture system information and kernel logs.
# Usage: snapshot_sistema.sh <log_dir> <before|after>


set -u
SNAP="$1/snapshot"
WHEN="$2"
mkdir -p "$SNAP"

sudo dmesg --time-format iso > "$SNAP/dmesg_${WHEN}.txt" 2>&1 || true

case "$WHEN" in before*)
  {
    echo "=== DATE ==="; date; echo
    echo "=== UNAME ==="; uname -a; echo
    echo "=== BOARD ==="; tr -d '\0' < /proc/device-tree/model; echo; head -n 1 /etc/nv_tegra_release 2>/dev/null; echo
    echo "=== POWER MODE / CLOCK ==="; sudo nvpmodel -q 2>&1 | head -n 3; sudo jetson_clocks --show 2>&1 | head -n 15; echo
    echo "=== OS RELEASE ==="; cat /etc/os-release; echo
    echo "=== CPU INFO ==="; lscpu; echo
    echo "=== MEMORY ==="; free -h; echo
    echo "=== DISCO ==="; df -h / "$HOME"; echo
    echo "=== GPU DEVICE NODES ==="; ls -l /dev/dri/* /dev/nvmap /dev/host1x-fence /dev/nvgpu/igpu0/ 2>&1; echo
    echo "=== MODULI KERNEL ==="; lsmod | grep -iE 'inject|nvgpu|nvmap|tegra_drm|host1x' || true; echo
    echo "=== MODINFO injector ==="; modinfo injector 2>&1 | grep -E 'filename|version|srcversion' || true
    echo "srcversion caricato: $(cat /sys/module/injector/srcversion 2>/dev/null || echo n.d.)"; echo
    echo "=== KERNEL: panico e stall ==="; grep -H . /proc/sys/kernel/{panic,panic_on_oops,panic_on_rcu_stall} /sys/module/rcupdate/parameters/rcu_cpu_stall_timeout 2>/dev/null; echo
    echo "=== LLAMA.CPP (git) ==="; git -C "$HOME/maraia/llama.cpp" log -1 --format='%H %ad %s' 2>&1 || true; echo
    echo "=== TEMPERATURE (millicelsius) ==="; for z in /sys/class/thermal/thermal_zone*; do printf '%s=%s ' "$(cat $z/type 2>/dev/null)" "$(cat $z/temp 2>/dev/null)"; done; echo
  } > "$SNAP/system_devices_${WHEN}.txt" 2>&1
  ;;
esac

case "$WHEN" in after*)
  B="$SNAP/dmesg_before${WHEN#after}.txt"
  if [ -f "$B" ]; then diff "$B" "$SNAP/dmesg_${WHEN}.txt" > "$SNAP/dmesg_diff${WHEN#after}.txt" || true; fi
  ;;
esac
