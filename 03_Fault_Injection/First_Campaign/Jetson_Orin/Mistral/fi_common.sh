#!/bin/bash
# Shared FI configuration: Mistral 7B, Jetson AGX Orin.
# Source this file from the campaign scripts.








BASE_DIR="${BASE_DIR:-$HOME/maraia/baseline_gpu}"
FI_ROOT="${FI_ROOT:-$HOME/maraia/fault_injection/mistral-7b-instruct}"
SCRIPTS_DIR="${SCRIPTS_DIR:-$FI_ROOT/scripts}"
LLAMA_DIR="${LLAMA_DIR:-$HOME/maraia/llama.cpp}"
LLAMA_SERVER="$LLAMA_DIR/build/bin/llama-server"
MODELS_ROOT="${MODELS_ROOT:-$BASE_DIR/models}"

# Model and alias from the corresponding baseline.

MODEL_FILE="$MODELS_ROOT/Mistral-7B-Instruct-v0.3-Q8_0/Mistral-7B-Instruct-v0.3-Q8_0.gguf"
_BASE_RUN="$BASE_DIR/baseline_squad/script/run_squad2_gpu_mistral7b_q8_64.sh"
MODEL_NAME="$(sed -n 's/^MODEL_NAME="\([^"]*\)".*/\1/p' "$_BASE_RUN" 2>/dev/null | head -n 1)"
MODEL_NAME="${MODEL_NAME:-mistral-7b-instruct-v0.3}"
# Use baseline llama-server parameters.
LLAMA_ARGS=(-ngl 99 -c 2048 --parallel 1 --perf)

# Injector v22.0 (Orin branch).
FI_DEBUGFS="${FI_DEBUGFS:-/sys/kernel/debug/orin_fault_injector}"
FI_CONFIG="$FI_DEBUGFS/config"
FI_STATS="$FI_DEBUGFS/stats"
INJECTOR_KO="${INJECTOR_KO:-$HOME/dsn_nike/injector_v22/injector.ko}"
INJECTOR_VERSION_ATTESA="22.0"

HOST="127.0.0.1"
PORT="${PORT:-8080}"
SERVER_URL="http://${HOST}:${PORT}"

# Campaign process patterns.
P_SERVER='[l]lama-server'
P_CLIENT='[b]enchmark_(squad2|asqa)_gpu_interleaved'
P_INNER='[r]un_fi_qwen_inner'
P_ORCH='[r]un_fi_qwen\.sh'

# Errori che indicano GPU/driver in stato anomalo (equivalente Orin del
# "switch iommu domain time out" dell'RK3588): la catena si ferma.
# Gli avvisi RCU stall (attesi con ritardi > 21 s) NON fermano la catena:
# si contano a parte.
GPU_ERR_RX='nvgpu.*(time ?out|timed out|mmu.?fault|ctxsw|recover|error notifier)|host1x.*time ?out|Internal error|Oops|Kernel panic|BUG:'
RCU_RX='rcu.*(stall|detected stalls)'


# Dataset and benchmark configuration.
# (stessi file delle baseline Qwen2.5-7B dell'Orin; il client e' la copia
# in scripts/ con la sola riga "Warm-up completato" aggiunta, vedi
# prepara_client_fi.sh).

dataset_setup() {
    case "$1" in
        squad2)
            DS_FILE="$BASE_DIR/baseline_squad/dataset/squad2_answerable10.jsonl"
            BENCH_PY="$SCRIPTS_DIR/benchmark_squad2_gpu_interleaved_fi.py"
            N_TOKENS=64
            CSV_PREFIX="squad2_mistral7b_q8_0_gpu_warm"
            ;;
        asqa)
            DS_FILE="$BASE_DIR/baseline_asqa/dataset/asqa_subset_10_context.jsonl"
            BENCH_PY="$SCRIPTS_DIR/benchmark_asqa_gpu_interleaved_fi.py"
            N_TOKENS=768
            CSV_PREFIX="asqa_mistral7b_q8_0_gpu_warm"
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
#   FAULT_TARGET     chiave 8 (indice nella tabella v22.0; 99 = tutti)
#   FAULT_MODE_NAME  nome del modo come appare in stats
#   FAULT_NEEDLE     simbolo nelle righe "Injecting" del dmesg
#   FAULT_STATS_TARGET  riga "Target: ..." attesa in stats (formato v22.0 Orin)
#   FAULT_RESTART    1 = guasto che cade al caricamento (riavvio per ripetizione),
#                    0 = guasto di inferenza
#   FAULT_FASE       fase misurata per delta: lat (inferenza) o carica
# Indici = tabelle dell'injector v22.0 (righe 365-397 del sorgente).
# "none" = nessun guasto (controllo).

_f() {  # _f DIR MODO TARGET NOME_MODO SIMBOLO RESTART FASE
    FAULT_DIR="$1"; FAULT_MODE="$2"; FAULT_TARGET="$3"; FAULT_MODE_NAME="$4"; FAULT_NEEDLE="$5"
    FAULT_RESTART="$6"; FAULT_FASE="$7"
    case "$2" in
        5) if [ "$3" = "99" ]; then FAULT_STATS_TARGET="Target: ALL CORES (99)"; else FAULT_STATS_TARGET="Target: [$3] $5"; fi ;;
        6) FAULT_STATS_TARGET="Target: $5  ioctl NR filter: none" ;;
        7|8) FAULT_STATS_TARGET="Target: $5" ;;
    esac
}
fault_setup() {
    FAULT_STATS_TARGET=""
    case "$1" in
        none|baseline)
            FAULT_DIR=none; FAULT_MODE=""; FAULT_TARGET=""; FAULT_MODE_NAME=""; FAULT_NEEDLE=""; FAULT_RESTART=1; FAULT_FASE="" ;;
        # Inference
        sync)         _f tegra_drm_ioctl_syncpoint_wait 6 0 IOCTL_DELAY tegra_drm_ioctl_syncpoint_wait 0 lat ;;
        irq_host1x)   _f host1x_intr_handle_interrupt   5 0 IRQ_DELAY   host1x_intr_handle_interrupt   0 lat ;;
        irq_stall)    _f gk20a_intr_isr_stall           5 1 IRQ_DELAY   gk20a_intr_isr_stall           0 lat ;;
        irq_nonstall) _f gk20a_intr_isr_nonstall        5 2 IRQ_DELAY   gk20a_intr_isr_nonstall        0 lat ;;
        # Dispatcher ioctl during loading
        nvmap)        _f nvmap_ioctl                    6 1 IOCTL_DELAY nvmap_ioctl                    1 carica ;;
        ctrl)         _f gk20a_ctrl_dev_ioctl           6 2 IOCTL_DELAY gk20a_ctrl_dev_ioctl           1 carica ;;
        as)           _f gk20a_as_dev_ioctl             6 3 IOCTL_DELAY gk20a_as_dev_ioctl             1 carica ;;
        channel)      _f gk20a_channel_ioctl            6 4 IOCTL_DELAY gk20a_channel_ioctl            1 carica ;;
        tsg)          _f nvgpu_ioctl_tsg_dev_ioctl      6 5 IOCTL_DELAY nvgpu_ioctl_tsg_dev_ioctl      1 carica ;;
        fence)        _f dev_file_ioctl                 6 6 IOCTL_DELAY dev_file_ioctl                 1 carica ;;
        # Open during loading
        open_nvmap)   _f nvmap_open                     7 0 OPEN_DELAY  nvmap_open                     1 carica ;;
        open_ctrl)    _f gk20a_ctrl_dev_open            7 1 OPEN_DELAY  gk20a_ctrl_dev_open            1 carica ;;
        open_power)   _f gk20a_power_open               7 2 OPEN_DELAY  gk20a_power_open               1 carica ;;
        open_prof)    _f gk20a_prof_gpu_dev_open        7 3 OPEN_DELAY  gk20a_prof_gpu_dev_open        1 carica ;;
        open_drm)     _f tegra_drm_open                 7 4 OPEN_DELAY  tegra_drm_open                 1 carica ;;
        open_fence)   _f dev_file_open                  7 5 OPEN_DELAY  dev_file_open                  1 carica ;;
        # Mmap during loading
        mmap_nvmap)   _f nvmap_dmabuf_mmap              8 0 MMAP_DELAY  nvmap_dmabuf_mmap              1 carica ;;
        mmap_ctrl)    _f gk20a_ctrl_dev_mmap            8 1 MMAP_DELAY  gk20a_ctrl_dev_mmap            1 carica ;;
        *)
            echo "ERRORE: guasto sconosciuto '$1'." >&2
            echo "Validi: none sync irq_host1x irq_stall irq_nonstall nvmap ctrl as channel tsg fence" >&2
            echo "        open_nvmap open_ctrl open_power open_prof open_drm open_fence mmap_nvmap mmap_ctrl" >&2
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
csv.field_size_limit(10 ** 9)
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
