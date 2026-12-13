#!/bin/bash
# Shared FI configuration: Qwen2.5 7B, Orange Pi 5 Plus.
# Source this file from the campaign scripts.





BASE_DIR="${BASE_DIR:-$HOME/baseline_npu}"
FI_ROOT="${FI_ROOT:-$BASE_DIR/fault_injection/qwen2.5-7b-instruct}"
SCRIPTS_DIR="${SCRIPTS_DIR:-$FI_ROOT/scripts}"
RKLLAMA_DIR="${RKLLAMA_DIR:-$HOME/rkllama}"
MODELS_ROOT="${MODELS_ROOT:-$BASE_DIR/models}"

MODEL_NAME="qwen2.5-7b-instruct"
MODEL_FILE="$MODELS_ROOT/$MODEL_NAME/Qwen2.5-7B-Instruct-rk3588-w8a8-opt-0-hybrid-ratio-0.0.rkllm"

FI_DEBUGFS="${FI_DEBUGFS:-/sys/kernel/debug/rknpu_fault_injector}"
FI_CONFIG="$FI_DEBUGFS/config"
FI_STATS="$FI_DEBUGFS/stats"

HOST="127.0.0.1"
PORT="${PORT:-8080}"
SERVER_URL="http://${HOST}:${PORT}"

# Campaign process patterns.
P_SERVER='[p]ython3 -m rkllama.server.server'
P_CLIENT='[b]enchmark_(squad2_npu|asqa_npu_context)_warm'
P_INNER='[r]un_fi_qwen_inner'
P_ORCH='[r]un_fi_qwen\.sh'


# Dataset and benchmark configuration.


dataset_setup() {
    case "$1" in
        squad2)
            DS_FILE="$BASE_DIR/baseline_squad/dataset/squad2_answerable10.jsonl"
            BENCH_PY="$BASE_DIR/baseline_squad/scripts/benchmark_squad2_npu_warm.py"
            N_TOKENS=64
            CSV_PREFIX="squad2_qwen2.5-7b_rkllm_npu_warm"
            ;;
        asqa)
            DS_FILE="$BASE_DIR/baseline_asqa/dataset/asqa_subset_10_context.jsonl"
            BENCH_PY="$BASE_DIR/baseline_asqa/scripts/benchmark_asqa_npu_context_warm.py"
            N_TOKENS=768
            CSV_PREFIX="asqa_qwen2.5-7b_rkllm_npu_warm"
            ;;
        *)
            echo "ERRORE: dataset sconosciuto '$1' (usa squad2 oppure asqa)." >&2
            return 1
            ;;
    esac
    # Single-question dataset.
    if [ -n "${DS_FILE_OVERRIDE:-}" ]; then DS_FILE="$DS_FILE_OVERRIDE"; fi
}


# Guasto: imposta
#   FAULT_DIR        nome cartella (simbolo del driver)
#   FAULT_MODE       chiave 6 dell'iniettore (5 IRQ, 6 IOCTL, 7 OPEN, 8 MMAP)
#   FAULT_TARGET     chiave 8 (indice handler; 99 = tutti / non usato)
#   FAULT_MODE_NAME  nome del modo come appare in stats
#   FAULT_NEEDLE     testo da cercare nelle righe "Injecting" del dmesg
#   FAULT_RESTART    1 = riavvio del server a ogni ripetizione (guasti che
#                    cadono al caricamento del modello), 0 = server unico
# "none" = nessun guasto (misura della baseline di caricamento).

fault_setup() {
    case "$1" in
        none|baseline)
            FAULT_DIR=none; FAULT_MODE=""; FAULT_TARGET=""; FAULT_MODE_NAME=""; FAULT_NEEDLE=""; FAULT_RESTART=1 ;;
        open|drm_open)
            FAULT_DIR=drm_open; FAULT_MODE=7; FAULT_TARGET=99; FAULT_MODE_NAME=OPEN_DELAY; FAULT_NEEDLE=drm_open; FAULT_RESTART=1 ;;
        mmap|rknpu_gem_mmap)
            FAULT_DIR=rknpu_gem_mmap; FAULT_MODE=8; FAULT_TARGET=99; FAULT_MODE_NAME=MMAP_DELAY; FAULT_NEEDLE=rknpu_gem_mmap; FAULT_RESTART=1 ;;
        create|rknpu_gem_create_ioctl)
            FAULT_DIR=rknpu_gem_create_ioctl; FAULT_MODE=6; FAULT_TARGET=1; FAULT_MODE_NAME=IOCTL_DELAY; FAULT_NEEDLE=rknpu_gem_create_ioctl; FAULT_RESTART=1 ;;
        map|rknpu_gem_map_ioctl)
            FAULT_DIR=rknpu_gem_map_ioctl; FAULT_MODE=6; FAULT_TARGET=2; FAULT_MODE_NAME=IOCTL_DELAY; FAULT_NEEDLE=rknpu_gem_map_ioctl; FAULT_RESTART=1 ;;
        destroy|rknpu_gem_destroy_ioctl)
            FAULT_DIR=rknpu_gem_destroy_ioctl; FAULT_MODE=6; FAULT_TARGET=3; FAULT_MODE_NAME=IOCTL_DELAY; FAULT_NEEDLE=rknpu_gem_destroy_ioctl; FAULT_RESTART=1 ;;
        submit|rknpu_submit_ioctl)
            FAULT_DIR=rknpu_submit_ioctl; FAULT_MODE=6; FAULT_TARGET=0; FAULT_MODE_NAME=IOCTL_DELAY; FAULT_NEEDLE=rknpu_submit_ioctl; FAULT_RESTART=0 ;;
        sync|rknpu_gem_sync_ioctl)
            FAULT_DIR=rknpu_gem_sync_ioctl; FAULT_MODE=6; FAULT_TARGET=4; FAULT_MODE_NAME=IOCTL_DELAY; FAULT_NEEDLE=rknpu_gem_sync_ioctl; FAULT_RESTART=0 ;;
        irq0|rknpu_irq_core0)
            FAULT_DIR=rknpu_irq_core0; FAULT_MODE=5; FAULT_TARGET=0; FAULT_MODE_NAME=IRQ_DELAY; FAULT_NEEDLE=rknpu_core0_irq_handler; FAULT_RESTART=0 ;;
        irq1|rknpu_irq_core1)
            FAULT_DIR=rknpu_irq_core1; FAULT_MODE=5; FAULT_TARGET=1; FAULT_MODE_NAME=IRQ_DELAY; FAULT_NEEDLE=rknpu_core1_irq_handler; FAULT_RESTART=0 ;;
        irq2|rknpu_irq_core2)
            FAULT_DIR=rknpu_irq_core2; FAULT_MODE=5; FAULT_TARGET=2; FAULT_MODE_NAME=IRQ_DELAY; FAULT_NEEDLE=rknpu_core2_irq_handler; FAULT_RESTART=0 ;;
        irq|irq_all|rknpu_irq_all)
            FAULT_DIR=rknpu_irq_all; FAULT_MODE=5; FAULT_TARGET=99; FAULT_MODE_NAME=IRQ_DELAY; FAULT_NEEDLE=irq_handler; FAULT_RESTART=0 ;;
        *)
            echo "ERRORE: guasto sconosciuto '$1'." >&2
            echo "Validi: none open mmap create map destroy submit sync irq0 irq1 irq2 irq_all" >&2
            return 1
            ;;
    esac
}

# Convert seconds to integer milliseconds.
delay_ms_from_s() {
    awk -v s="$1" 'BEGIN { printf "%d", s * 1000 + 0.5 }'
}

# Count recorded rows for a repetition.
# Uso: rows_for_rep <csv> <numero_ripetizione>
rows_for_rep() {
    local csv="$1" rep="$2"
    if [ ! -s "$csv" ]; then echo 0; return 0; fi
    python3 -I -c '
import csv, sys
n = 0
with open(sys.argv[1], newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if (r.get("execution_number") or "").strip() == sys.argv[2]:
            n += 1
print(n)
' "$csv" "$rep"
}

# Questions per repetition, respecting LIMIT.
questions_per_rep() {
    local n
    n=$(grep -c . "$DS_FILE")
    if [ "${LIMIT:-0}" -gt 0 ] && [ "${LIMIT:-0}" -lt "$n" ]; then n="$LIMIT"; fi
    echo "$n"
}
