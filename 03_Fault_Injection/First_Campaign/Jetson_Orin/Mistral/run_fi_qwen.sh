#!/bin/bash
# FI campaign runner: Mistral 7B, Jetson AGX Orin.
# Usage: run_fi_qwen.sh <squad2|asqa> <target> <delay_s>
# Targets: none sync irq_host1x irq_stall irq_nonstall nvmap ctrl as channel tsg fence
#   open_nvmap open_ctrl open_power open_prof open_drm open_fence mmap_nvmap mmap_ctrl
# Options: TEMPERATURES, REPS, TIMEOUT, RESTART_PER_REP,
#          MIN_FREE_MB, RETRY_FAILED.
# Run inside tmux. Resume using the same command.
# Completed repetitions are skipped; logs are appended.
# Stop using ferma_fi_qwen.sh rather than Ctrl+C.
# Results and execution logs are stored per campaign.

















set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/fi_common.sh"

if [ $# -ne 3 ]; then
    sed -n '2,20p' "$0" >&2
    exit 2
fi

DATASET="$1"
FAULT_ARG="$2"
DELAY_S="$3"

dataset_setup "$DATASET" || exit 2
fault_setup "$FAULT_ARG" || exit 2

if [ -z "$FAULT_MODE" ]; then
    DELAY_S=0
    DELAY_MS=0
    DELAY_LABEL="0s"
else
    DELAY_MS=$(delay_ms_from_s "$DELAY_S")
    if [ "$DELAY_MS" -le 0 ]; then
        echo "ERRORE: ritardo non valido: '$DELAY_S' secondi." >&2
        exit 2
    fi
    DELAY_LABEL="${DELAY_S}s"
fi

TEMPERATURES="${TEMPERATURES:-0.3}"
REPS="${REPS:-5}"
TIMEOUT="${TIMEOUT:-1800}"
RESTART_PER_REP="${RESTART_PER_REP:-$FAULT_RESTART}"
# Guasti di inferenza (FAULT_RESTART=0): FI armata dopo il warm-up.
# Default: FI attiva da subito (warm-up incluso). ARM_AFTER_WARMUP=1 la arma dopo il warm-up.
if [ -z "${ARM_AFTER_WARMUP:-}" ]; then
    # Se il "quando" limita le iniezioni (FI_MAX, FI_SKIP_LIST, FI_PROB) si arma dopo il
    # warm-up: altrimenti il warm-up consumerebbe le iniezioni.
    if [ "${FI_MAX:-0}" != "0" ] || [ "${FI_SKIP_LIST:-0}" != "0" ] || [ "${FI_PROB:-100}" != "100" ] || [ "${FI_PERQ:-0}" = "1" ]; then ARM_AFTER_WARMUP=1; else ARM_AFTER_WARMUP=0; fi
fi
# Guasti di inferenza: a fine batch FI spenta e attesa prima di fermare il server.
if [ -z "${QUIESCE_BEFORE_STOP:-}" ]; then
    if [ -n "$FAULT_MODE" ] && [ "$FAULT_RESTART" = "0" ]; then QUIESCE_BEFORE_STOP=1; else QUIESCE_BEFORE_STOP=0; fi
fi
MIN_FREE_MB="${MIN_FREE_MB:-300}"
RETRY_FAILED="${RETRY_FAILED:-0}"
LIMIT="${LIMIT:-0}"

TEMP_TAG="t$(echo "$TEMPERATURES" | tr ' ' '_')_${REPS}rep"
CAMPAIGN_DIR="${CAMPAIGN_DIR:-$FI_ROOT/inj_orin/$DATASET/$DELAY_LABEL/$FAULT_DIR${FI_TAG:-}/$TEMP_TAG}"
RESULTS_ROOT="$CAMPAIGN_DIR/results"
LOG_DIR="$CAMPAIGN_DIR/logs"
mkdir -p "$RESULTS_ROOT" "$LOG_DIR"

SESSION=$(( $(find "$LOG_DIR" -maxdepth 1 -name 'injector_stats_at_start_s*.txt' | wc -l) + 1 ))
DMESG_LOG="$LOG_DIR/dmesg_injector.log"
MARKER_LOG="$LOG_DIR/eventi.log"
STATS_START="$LOG_DIR/injector_stats_at_start_s${SESSION}.txt"
STATS_AFTER="$LOG_DIR/injector_stats_after_s${SESSION}.txt"
CONSOLE_LOG="$LOG_DIR/console_s${SESSION}.log"
INNER="$SCRIPTS_DIR/run_fi_qwen_inner.sh"
STATE_FILE="$FI_ROOT/campagna_corrente.cmd"

STARTED=0
SUDO_KEEPALIVE_PID=""
COLLECTOR_PID=""

# ------------------------------------------------------------
# Preflight checks
# ------------------------------------------------------------
for f in "$INNER" "$SCRIPTS_DIR/config_fi.sh" "$SCRIPTS_DIR/snapshot_sistema.sh"; do
    test -f "$f" || { echo "ERRORE: manca $f" >&2; exit 1; }
done

# Check for active workloads before starting.
BUSY=$(pgrep -af "$P_SERVER|$P_CLIENT|$P_INNER" || true)
if [ -n "$BUSY" ]; then
    echo "ERRORE: ci sono gia' processi di benchmark/llama-server attivi:" >&2
    echo "$BUSY" >&2
    echo "Non avvio. Se e' una tua campagna, fermala con ferma_fi_qwen.sh." >&2
    exit 1
fi

FREE_MB=$(df -Pm "$HOME" | awk 'NR==2 {print $4}')
if [ "$FREE_MB" -lt "$MIN_FREE_MB" ]; then
    echo "ERRORE: spazio libero $FREE_MB MB < $MIN_FREE_MB MB. Libera spazio prima di avviare." >&2
    exit 1
fi

if [ -n "$FAULT_MODE" ]; then
    sudo test -f "$FI_CONFIG" || { echo "ERRORE: injector non caricato ($FI_DEBUGFS). Caricarlo: sudo insmod $INJECTOR_KO" >&2; exit 1; }
    sudo test -f "$FI_STATS"
    # Validate injector version 22.0.
    sudo head -n 1 "$FI_STATS" | grep -Fq "Injector v${INJECTOR_VERSION_ATTESA} ===" || {
        echo "ERRORE: l'injector caricato non e' la v${INJECTOR_VERSION_ATTESA}: $(sudo head -n 1 "$FI_STATS")" >&2; exit 1; }
fi

# Check campaign completion.
NQ=$(questions_per_rep)
ALL_DONE=1
for temp in $TEMPERATURES; do
    csv="$RESULTS_ROOT/${CSV_PREFIX}_temp_${temp}.csv"
    for k in $(seq 1 "$REPS"); do
        [ "$(rows_for_rep "$csv" "$k")" -ge "$NQ" ] || ALL_DONE=0
    done
done
if [ "$ALL_DONE" = "1" ]; then
    echo "Campagna gia' completa in $CAMPAIGN_DIR. Niente da fare."
    exit 0
fi

# ------------------------------------------------------------
# Cleanup: disable FI, save statistics and stop log collection.
# ------------------------------------------------------------
cleanup() {
    echo
    echo "Disabilitazione Fault Injection..."
    if [ -n "$FAULT_MODE" ]; then
        echo "0 0" | sudo tee "$FI_CONFIG" >/dev/null || true
    fi

    if [ "$STARTED" = "1" ]; then
        echo "Salvataggio statistiche finali..."
        sudo cat "$FI_STATS" > "$STATS_AFTER" 2>/dev/null || true
        echo "SESSION_END $(date +%s.%N) $SESSION" >> "$MARKER_LOG" || true
        sleep 5
    fi

    if [ -n "$COLLECTOR_PID" ]; then
        sudo kill "$COLLECTOR_PID" 2>/dev/null || true
        wait "$COLLECTOR_PID" 2>/dev/null || true
    fi

    if [ "$STARTED" = "1" ]; then
        bash "$SCRIPTS_DIR/snapshot_sistema.sh" "$LOG_DIR" "after_s${SESSION}" || true
    fi

    if [ -n "$SUDO_KEEPALIVE_PID" ]; then
        kill "$SUDO_KEEPALIVE_PID" 2>/dev/null || true
    fi

    if [ "$STARTED" = "1" ]; then
        echo
        echo "Ripetizioni complete per temperatura (domande registrate / attese):"
        for temp in $TEMPERATURES; do
            csv="$RESULTS_ROOT/${CSV_PREFIX}_temp_${temp}.csv"
            line="  T=$temp:"
            for k in $(seq 1 "$REPS"); do
                line="$line rip$k=$(rows_for_rep "$csv" "$k")/$NQ"
            done
            echo "$line"
        done
        echo "Ripetizioni fallite (timeout/errore):"
        grep -E '^REP_(FAIL|CRASH)' "$MARKER_LOG" 2>/dev/null | sed 's/^/  /' || echo "  nessuna"
    fi
    echo "Procedura terminata (sessione $SESSION)."
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Maintain sudo credentials during execution.
sudo -v
( while true; do sudo -n -v 2>/dev/null; sleep 60; done ) &
SUDO_KEEPALIVE_PID=$!

# ------------------------------------------------------------
# Injector configuration and validation
# ------------------------------------------------------------
if [ -n "$FAULT_MODE" ]; then
    bash "$SCRIPTS_DIR/config_fi.sh" "$FAULT_ARG" "$DELAY_S" > "$LOG_DIR/config_s${SESSION}.out"
fi

CURRENT_STATS=$(sudo cat "$FI_STATS")
echo "$CURRENT_STATS" > "$LOG_DIR/injector_stats_configured_s${SESSION}.txt"

echo "$CURRENT_STATS" | grep -Fq "Enabled: no" || { echo "ERRORE: l'iniettore risulta gia' abilitato." >&2; exit 1; }

if [ -n "$FAULT_MODE" ]; then
    echo "$CURRENT_STATS" | grep -Fq "Mode: ${FAULT_MODE_NAME} (${FAULT_MODE})" || {
        echo "ERRORE: modo diverso da ${FAULT_MODE_NAME} (${FAULT_MODE}). Stats lette:" >&2
        echo "$CURRENT_STATS" | head -n 12 >&2
        exit 1
    }
    # Delay: controllato solo se la riga esiste per questo modo.
    if echo "$CURRENT_STATS" | grep -q '^Delay:'; then
        echo "$CURRENT_STATS" | grep -Fq "Delay: ${DELAY_MS} ms" || {
            echo "ERRORE: ritardo diverso da ${DELAY_MS} ms. Stats lette:" >&2
            echo "$CURRENT_STATS" | head -n 12 >&2
            exit 1
        }
    fi
    # Orin (formato stats v22.0): riga Target per tutti i modi; skip/max per le ioctl.
    echo "$CURRENT_STATS" | grep -Fxq "$FAULT_STATS_TARGET" || {
        echo "ERRORE: target diverso da '$FAULT_STATS_TARGET'. Stats lette:" >&2
        echo "$CURRENT_STATS" | grep -E '^(Mode|Target|Delay|Skip)' >&2
        exit 1
    }
    if [ "$FAULT_MODE" = "6" ]; then
        echo "$CURRENT_STATS" | grep -Fq "Skip first N: 0  Max corruptions: 0" || { echo "ERRORE: skip/max diversi da 0." >&2; exit 1; }
    fi
fi

# ------------------------------------------------------------
# Log collection and initial system snapshot
# ------------------------------------------------------------
sudo dmesg -W --time-format iso >> "$DMESG_LOG" &
COLLECTOR_PID=$!
sleep 2
kill -0 "$COLLECTOR_PID" 2>/dev/null || { echo "ERRORE: collector dmesg non attivo." >&2; exit 1; }

if [ ! -f "$CAMPAIGN_DIR/README.txt" ]; then
    cat > "$CAMPAIGN_DIR/README.txt" <<README
FAULT INJECTION JETSON AGX ORIN (GPU) - TIMING FAULT, injector v22.0
Guasto:       $FAULT_DIR (modo ${FAULT_MODE_NAME:-nessuno} ${FAULT_MODE:-}, target ${FAULT_TARGET:-}), ritardo ${DELAY_MS} ms, probabilita' 100, skip 0, max 0
Board:        $(tr -d '\0' < /proc/device-tree/model 2>/dev/null), $(sudo nvpmodel -q 2>/dev/null | head -n 1)
Modello:      Mistral-7B-Instruct-v0.3 Q8_0 (GGUF), llama.cpp CUDA (llama-server ${LLAMA_ARGS[*]})
Dataset:      $DATASET ($NQ domande), ripetizioni: $REPS, max $N_TOKENS token, top-p 0.9
Temperature:  $TEMPERATURES
Quando (FI):  prob=${FI_PROB:-100} max=${FI_MAX:-0} skip_list="${FI_SKIP_LIST:-0}" (max 0 = permanente)
Per domanda:  FI_PERQ=${FI_PERQ:-0} finestra ${FI_PERQ_MIN:-0.5}-${FI_PERQ_MAX:-4} s (con FI_PERQ=1 il limite per domanda e' FI_MAX, default 1)
Riavvio server per ripetizione: $RESTART_PER_REP  | timeout richiesta: ${TIMEOUT} s
Creata il:    $(date '+%Y-%m-%d %H:%M:%S %Z') (ora board)
File:         logs/dmesg_injector.log (accodato), logs/eventi.log (tempi per ripetizione),
              logs/stats_per_rep/ (stats iniettore a inizio/warm-up/fine di ogni ripetizione)
README
fi
echo "Sessione $SESSION: avvio $(date '+%Y-%m-%d %H:%M:%S %Z')" >> "$CAMPAIGN_DIR/README.txt"

sudo cat "$FI_STATS" > "$STATS_START"
{ echo "kernel: $(uname -r)"; echo "srcversion modulo: $(cat /sys/module/injector/srcversion 2>/dev/null || echo non-leggibile)"; } > "$LOG_DIR/modulo_s${SESSION}.txt"
bash "$SCRIPTS_DIR/snapshot_sistema.sh" "$LOG_DIR" "before_s${SESSION}" || true

# Store the resume command.
echo "RESUME_CMD=TEMPERATURES=\"$TEMPERATURES\" REPS=$REPS TIMEOUT=$TIMEOUT bash $SCRIPTS_DIR/run_fi_qwen.sh $DATASET $FAULT_ARG $DELAY_S" > "$STATE_FILE"
echo "CAMPAIGN_DIR=$CAMPAIGN_DIR" >> "$STATE_FILE"
echo "TEMPERATURES=\"$TEMPERATURES\"" >> "$STATE_FILE"
echo "REPS=$REPS" >> "$STATE_FILE"
echo "CSV_PREFIX=$CSV_PREFIX" >> "$STATE_FILE"

echo "============================================"
echo " ORIN Mistral-7B - $DATASET - $FAULT_DIR - ${DELAY_MS} ms - sessione $SESSION"
echo "============================================"

# ------------------------------------------------------------
# Benchmark execution
# ------------------------------------------------------------
STARTED=1
# Sessione precedente interrotta senza SESSION_END (crash, blocco, spegnimento):
# la ripetizione che era in corso viene registrata come REP_CRASH e non sara'
# piu' ritentata (altrimenti ogni ripresa ripeterebbe lo stesso crash).
crash_check() {
    [ -s "$MARKER_LOG" ] || return 0
    local found
    found=$(awk '
        /^SESSION_START/ { sess=1; run=0; t=""; l="" ; next }
        /^SESSION_END/   { sess=0; next }
        /^SERVER_START/  { t=$3; l=$4; run=1; next }
        /^(REP_END|REP_FAIL|REP_CRASH)/ { if ($3==t && $4==l) run=0; next }
        END { if (sess && run) print t, l }' "$MARKER_LOG")
    if [ -n "$found" ]; then
        set -- $found
        echo "ATTENZIONE: la sessione precedente non e' terminata (crash/blocco): ripetizione T=$1 rip=$2 registrata come REP_CRASH."
        echo "REP_CRASH $(date +%s.%N) $1 $2 crash_rilevato" >> "$MARKER_LOG"
        sync "$MARKER_LOG" 2>/dev/null || true
    fi
}
crash_check
echo "SESSION_START $(date +%s.%N) $SESSION" >> "$MARKER_LOG"
sync "$MARKER_LOG" 2>/dev/null || true

if [ -n "$FAULT_MODE" ] && [ "$ARM_AFTER_WARMUP" = "1" ]; then
    echo "Fault Injection ora DISABILITATA: si arma dopo il warm-up (guasto di inferenza)."
elif [ -n "$FAULT_MODE" ]; then
    echo "0 1" | sudo tee "$FI_CONFIG" >/dev/null
    echo "Fault Injection abilitata."
else
    echo "Nessun guasto (baseline): Fault Injection resta disabilitata."
fi
echo "Avvio del benchmark..."

export DATASET RESULTS_ROOT LOG_DIR MARKER_LOG TEMPERATURES TIMEOUT RESTART_PER_REP RETRY_FAILED LIMIT ARM_AFTER_WARMUP QUIESCE_BEFORE_STOP
export REPETITIONS="$REPS"
bash "$INNER" 2>&1 | tee -a "$CONSOLE_LOG"

echo "Benchmark completato."
