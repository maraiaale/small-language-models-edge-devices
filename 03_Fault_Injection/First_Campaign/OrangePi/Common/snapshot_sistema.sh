#!/bin/bash
# Capture system information and kernel logs.
# Usage: snapshot_sistema.sh <log_dir> <before|after>

set -u
SNAP="$1/snapshot"
WHEN="$2"
mkdir -p "$SNAP"

sudo dmesg --time-format iso > "$SNAP/dmesg_${WHEN}.txt" 2>&1 || true

if [ "$WHEN" = "before" ]; then
  {
    echo "=== DATE ==="; date; echo
    echo "=== UNAME ==="; uname -a; echo
    echo "=== OS RELEASE ==="; cat /etc/os-release; echo
    echo "=== CPU INFO ==="; lscpu; echo
    echo "=== MEMORY ==="; free -h; echo
    echo "=== DISCO ==="; df -h /; echo
    echo "=== RK/NPU DEVICE NODES ==="; ls -l /dev/dri/* 2>&1; echo
    echo "=== MODULI KERNEL ==="; lsmod | grep -iE 'inject|rknpu' || true; echo
    echo "=== MODINFO injector ==="; modinfo injector 2>&1 | grep -E 'filename|version|srcversion' || true; echo
    echo "=== RKLLAMA (git) ==="; git -C "$HOME/rkllama" log -1 --format='%H %ad %s' 2>&1 || true; echo
    echo "=== TEMPERATURE (millicelsius) ==="; cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | tr '\n' ' '; echo
  } > "$SNAP/system_devices.txt" 2>&1
fi

if [ "$WHEN" = "after" ] && [ -f "$SNAP/dmesg_before.txt" ]; then
  diff "$SNAP/dmesg_before.txt" "$SNAP/dmesg_after.txt" > "$SNAP/dmesg_diff.txt" || true
fi
