#!/bin/bash
# FI benchmark runner: Mistral 7B, Orange Pi 5 Plus.
# Called by run_fi_qwen.sh.
# Record execution markers and injector statistics.
# Restart the server per repetition when requested.
# Skip completed repetitions and retry failures only
# when RETRY_FAILED is enabled.
# Model loading occurs during the RKLLama warm-up.
# Event format: EVENT epoch_s temperature repetition [extra].









set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/fi_common.sh"

DATASET="${DATASET:?DATASET non impostato}"
RESULTS_ROOT="${RESULTS_ROOT:?RESULTS_ROOT non impostato}"
LOG_DIR="${LOG_DIR:?LOG_DIR non impostato}"
MARKER_LOG="${MARKER_LOG:-$LOG_DIR/eventi.log}"

TEMPERATURES="${TEMPERATURES:-0.3}"
REPETITIONS="${REPETITIONS:-5}"
TIMEOUT="${TIMEOUT:-1800}"
SERVER_READY_TIMEOUT="${SERVER_READY_TIMEOUT:-180}"
LIMIT="${LIMIT:-0}"
RESTART_PER_REP="${RESTART_PER_REP:-1}"
RETRY_FAILED="${RETRY_FAILED:-0}"
# 1 = guasto di inferenza: FI disabilitata durante avvio e warm-up,
# armata subito dopo "Warm-up completato".
ARM_AFTER_WARMUP="${ARM_AFTER_WARMUP:-0}"
# 1 = a fine batch spegne la FI e aspetta prima di fermare il server (guasti di inferenza):
# fermare il server nel mezzo di un ritardo ha lasciato l'NPU incastrato.
QUIESCE_BEFORE_STOP="${QUIESCE_BEFORE_STOP:-0}"
# "Quando" del guasto di inferenza (vedi arm_fi): probabilita' %, eventi da saltare
# (uno per ripetizione), numero di iniezioni (0 = permanente).
FI_PROB="${FI_PROB:-100}"
FI_MAX="${FI_MAX:-0}"
FI_SKIP_LIST="${FI_SKIP_LIST:-0}"
# 1 = un'iniezione per domanda: armamento con ritardo casuale FI_PERQ_MIN..FI_PERQ_MAX s
# dall'inizio di ogni domanda (limite FI_MAX, default 1 se FI_PERQ=1).
FI_PERQ="${FI_PERQ:-0}"
FI_PERQ_MIN="${FI_PERQ_MIN:-0.5}"
FI_PERQ_MAX="${FI_PERQ_MAX:-4}"
# 1 = guasto di caricamento a iniezioni limitate: armato PRIMA dell'avvio del server, a ogni
# ripetizione (richiede FI_MAX>=1; FI_SKIP_LIST sceglie l'istanza). Non riarma dopo il warm-up.
FI_AT_START="${FI_AT_START:-0}"
# Iniezioni per domanda (default 1) e distanza fra una e l'altra in secondi.
FI_PERQ_N="${FI_PERQ_N:-1}"
FI_PERQ_GAP="${FI_PERQ_GAP:-6}"
if [ "$FI_PERQ" = "1" ] && [ "$FI_MAX" = "0" ]; then FI_MAX=1; fi

dataset_setup "$DATASET" || exit 2

SERVER_PID=""

# ------------------------------------------------------------
# Controlli
# ------------------------------------------------------------
for f in "$DS_FILE" "$BENCH_PY" "$MODEL_FILE"; do
    if [ ! -f "$f" ]; then
        echo "ERRORE: file non trovato: $f" >&2
        exit 1
    fi
done
if [ ! -d "$RKLLAMA_DIR" ]; then
    echo "ERRORE: directory RKLLama non trovata: $RKLLAMA_DIR" >&2
    exit 1
fi
mkdir -p "$RESULTS_ROOT" "$LOG_DIR/stats_per_rep"
NQ=$(questions_per_rep)

# ------------------------------------------------------------
# Funzioni
# ------------------------------------------------------------
mark() {   # mark EVENTO temperatura ripetizione [extra]
    echo "$1 $(date +%s.%N) ${2:-} ${3:-} ${4:-}" >> "$MARKER_LOG"
    sync "$MARKER_LOG" 2>/dev/null || true   # su disco subito: serve se la board si blocca
}

snap_stats() {   # snap_stats etichetta temperatura ripetizione
    sudo -n cat "$FI_STATS" > "$LOG_DIR/stats_per_rep/t${2}_rep${3}_${1}.txt" 2>/dev/null || true
}

start_server() {
    local log_file="$1" temp="$2" label="$3"

    pkill -u "$USER" -f "$P_SERVER" 2>/dev/null || true
    sleep 2

    echo
    echo "Avvio RKLLama server. Log: $log_file"
    mark SERVER_START "$temp" "$label"
    (
        cd "$RKLLAMA_DIR" || exit 1
        exec env \
            RKLLAMA_MODEL_MAX_SECONDS_WAITING_WORKER_RESPONSE="$TIMEOUT" \
            RKLLAMA_MODEL_MAX_MINUTES_LOADED_IN_MEMORY=1440 \
            PYTHONPATH="$RKLLAMA_DIR/src" \
            python3 -m rkllama.server.server \
                --models "$MODELS_ROOT" \
                --processor rk3588 \
                --port "$PORT"
    ) > "$log_file" 2>&1 &
    SERVER_PID=$!
    echo "PID server: $SERVER_PID. Attendo il server..."

    local ready=0 _
    for _ in $(seq 1 "$SERVER_READY_TIMEOUT"); do
        if curl -fsS "$SERVER_URL/v1/models" >/dev/null 2>&1; then
            ready=1
            break
        fi
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            break
        fi
        sleep 1
    done

    if [ "$ready" -ne 1 ]; then
        echo "ERRORE: RKLLama server non pronto." >&2
        tail -n 40 "$log_file" >&2 || true
        return 1
    fi
    echo "RKLLama server pronto."
}

stop_server() {
    if [ -n "${SERVER_PID:-}" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "Arresto RKLLama server PID $SERVER_PID..."
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    SERVER_PID=""
}

# Arma l'iniettore dopo il warm-up, con il "quando" scelto (FI_PROB, FI_SKIP_LIST, FI_MAX).
# Il modulo azzera il suo contatore degli eventi quando si scrive "0 1", quindi
# FI_SKIP conta dall'armamento. Il limite (chiave 13) confronta il contatore
# CUMULATIVO delle iniezioni: si scrive  contatore + FI_MAX.
cur_counter() {
    local mode key st
    st=$(sudo -n cat "$FI_STATS" 2>/dev/null) || return 1
    mode=$(printf '%s\n' "$st" | sed -n 's/^Mode: \([A-Z_]*\) .*/\1/p' | head -n 1)
    case "$mode" in
        IRQ_DELAY)   key="IRQ delays injected" ;;
        IOCTL_DELAY) key="IOCTL delays injected" ;;
        OPEN_DELAY)  key="Open delays injected" ;;
        MMAP_DELAY)  key="Mmap delays injected" ;;
        *) return 1 ;;
    esac
    printf '%s\n' "$st" | awk -v k="$key" 'index($0, k) == 1 { print $NF; exit }'
}

arm_fi() {   # arm_fi temperatura ripetizione
    local temp="$1" label="$2" qtag="${3:-}" skip prob max cur=""
    prob="$FI_PROB"; max="$FI_MAX"
    skip=$(echo "$FI_SKIP_LIST" | awk -v k="$label" '{ if (k ~ /^[0-9]+$/ && k >= 1 && k <= NF) print $k; else print $NF }')
    if [ "$prob" != "100" ] || [ "$max" != "0" ] || [ "$skip" != "0" ]; then
        echo "0 0" | sudo tee "$FI_CONFIG" >/dev/null
        echo "1 $prob" | sudo tee "$FI_CONFIG" >/dev/null
        echo "12 $skip" | sudo tee "$FI_CONFIG" >/dev/null
        if [ "$max" -gt 0 ] 2>/dev/null; then
            cur=$(cur_counter) || cur=""
            case "$cur" in ''|*[!0-9]*)
                mark FI_ARM_FAIL "$temp" "$label" contatore_illeggibile
                echo "ERRORE: contatore delle iniezioni illeggibile: FI NON armata in questa ripetizione." >&2
                return 1 ;;
            esac
            echo "13 $((cur + max))" | sudo tee "$FI_CONFIG" >/dev/null
        else
            echo "13 0" | sudo tee "$FI_CONFIG" >/dev/null
        fi
    fi
    echo "0 1" | sudo tee "$FI_CONFIG" >/dev/null && mark FI_ARMED "$temp" "$label" "skip=$skip prob=$prob max=$max base=${cur:-0} $qtag"
}

# --- Un'iniezione per domanda (FI_PERQ=1) ---
PERQ_PID=""
perq_cancel() {
    if [ -n "${PERQ_PID:-}" ]; then
        kill "$PERQ_PID" 2>/dev/null || true
        wait "$PERQ_PID" 2>/dev/null || true
        PERQ_PID=""
    fi
}
perq_schedule() {   # perq_schedule temperatura ripetizione domanda
    local temp="$1" label="$2" q="$3" r
    r=$(awk -v lo="$FI_PERQ_MIN" -v hi="$FI_PERQ_MAX" -v s="$(date +%N)" 'BEGIN { srand(s); printf "%.2f", lo + rand() * (hi - lo) }')
    (
        i=1; w="$r"
        while [ "$i" -le "$FI_PERQ_N" ]; do
            sleep "$w"
            arm_fi "$temp" "$label" "q=$q k=$i delay_s=$w"
            i=$((i + 1)); w="$FI_PERQ_GAP"
        done
    ) &
    PERQ_PID=$!
}
perq_next() {       # perq_next temperatura ripetizione "riga Progresso k/N"
    local temp="$1" label="$2" frac k n
    frac="${3##* }"; k="${frac%%/*}"; n="${frac##*/}"
    perq_cancel
    echo "0 0" | sudo tee "$FI_CONFIG" >/dev/null
    case "$k$n" in ''|*[!0-9]*) return 0 ;; esac
    if [ "$k" -lt "$n" ]; then perq_schedule "$temp" "$label" "$((k + 1))"; fi
}

# Filtra l'output del benchmark e registra i tempi del warm-up.
stamp_warmup() {   # stamp_warmup temperatura ripetizione
    local line
    while IFS= read -r line; do
        case "$line" in
            "Warm-up non registrato"*) mark WARMUP_START "$1" "$2" ;;
            "Warm-up completato"*)     mark WARMUP_END "$1" "$2"; snap_stats warm "$1" "$2"
                                       if [ "$ARM_AFTER_WARMUP" = "1" ] && [ "$FI_AT_START" != "1" ]; then
                                           if [ "$FI_PERQ" = "1" ]; then perq_schedule "$1" "$2" 1; else arm_fi "$1" "$2"; fi
                                       fi ;;
            "Progresso temperatura"*)  if [ "$ARM_AFTER_WARMUP" = "1" ] && [ "$FI_PERQ" = "1" ]; then perq_next "$1" "$2" "$line"; fi ;;
        esac
        printf '%s\n' "$line"
    done
}

# Aggiunge al CSV principale le righe del CSV di una singola ripetizione,
# rinumerando execution_number ed execution_id (il benchmark ne produce
# sempre una sola, la numero 1). Righe gia' presenti: saltate.
#   merge_rep_csv <csv_ripetizione> <csv_principale> <numero_ripetizione>
merge_rep_csv() {
    [ -s "$1" ] || return 0
    python3 -I - "$1" "$2" "$3" <<'PYEOF'
import csv, os, sys
src, dst, k = sys.argv[1], sys.argv[2], sys.argv[3]
with open(src, newline="", encoding="utf-8") as f:
    rd = csv.DictReader(f)
    fields = rd.fieldnames
    rows = list(rd)
have = set()
exists = os.path.exists(dst) and os.path.getsize(dst) > 0
if exists:
    with open(dst, newline="", encoding="utf-8") as f:
        have = {r["execution_id"] for r in csv.DictReader(f)}
with open(dst, "a", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    if not exists:
        w.writeheader()
    for r in rows:
        r["execution_number"] = k
        r["execution_id"] = r["execution_id"].replace("_exe_1_", "_exe_%s_" % k, 1)
        if r["execution_id"] not in have:
            w.writerow(r)
PYEOF
}

# Un avvio del server + una chiamata al benchmark.
#   run_batch <temperatura> <etichetta> <ripetizioni_da_passare_al_benchmark> <per_rep 0|1>
# per_rep=1: la ripetizione <etichetta> gira da sola, con un CSV e una cartella
# propri (poi unita al CSV principale); cosi' una ripetizione fallita non
# viene ritentata dentro la successiva. per_rep=0: server unico, CSV principale;
# il benchmark salta da solo le esecuzioni gia' presenti.
run_batch() {
    local temp="$1" label="$2" reps="$3" per_rep="${4:-0}"
    local temp_label="${temp/./_}"
    local temp_dir="$RESULTS_ROOT/temp_$temp_label"
    local csv="$RESULTS_ROOT/${CSV_PREFIX}_temp_${temp}.csv"
    local slog="$RESULTS_ROOT/rkllama_server_t${temp}_rep${label}.log"
    local run_csv="$csv" run_dir="$temp_dir"
    local rc

    mkdir -p "$temp_dir"
    if [ "$per_rep" = "1" ]; then
        mkdir -p "$RESULTS_ROOT/rep_csv" "$temp_dir/rep_$label"
        run_csv="$RESULTS_ROOT/rep_csv/${CSV_PREFIX}_temp_${temp}_rep${label}.csv"
        run_dir="$temp_dir/rep_$label"
    fi
    if [ -e "$slog" ]; then slog="${slog%.log}_$(date +%H%M%S).log"; fi

    echo
    echo "===================================================="
    echo "T=$temp  ripetizione: $label  ($DATASET, max $N_TOKENS token)"
    echo "===================================================="

    if [ "$ARM_AFTER_WARMUP" = "1" ]; then
        echo "0 0" | sudo tee "$FI_CONFIG" >/dev/null
    fi
    if [ "$FI_AT_START" = "1" ]; then
        if ! arm_fi "$temp" "$label" "when=start"; then
            mark REP_FAIL "$temp" "$label" arm_start_failed
            return 1
        fi
    fi
    snap_stats begin "$temp" "$label"
    if ! start_server "$slog" "$temp" "$label"; then
        mark REP_FAIL "$temp" "$label" server_not_ready
        stop_server
        return 1
    fi

    python3 -u "$BENCH_PY" \
        --model-name "$MODEL_NAME" \
        --dataset "$DS_FILE" \
        --server-url "$SERVER_URL" \
        --server-pid "$SERVER_PID" \
        --temperature "$temp" \
        --repetitions "$reps" \
        --tokens "$N_TOKENS" \
        --limit "$LIMIT" \
        --timeout "$TIMEOUT" \
        --server-ready-timeout "$SERVER_READY_TIMEOUT" \
        --warmup-request \
        --csv-path "$run_csv" \
        --output-dir "$run_dir" 2>&1 | stamp_warmup "$temp" "$label"
    rc="${PIPESTATUS[0]}"
    if [ "$per_rep" = "1" ]; then merge_rep_csv "$run_csv" "$csv" "$label"; fi

    snap_stats end "$temp" "$label"
    if [ "$QUIESCE_BEFORE_STOP" = "1" ]; then
        echo "0 0" | sudo tee "$FI_CONFIG" >/dev/null || true
        mark FI_QUIESCE "$temp" "$label"
        sleep "${QUIESCE_SECONDS:-15}"
    fi
    stop_server

    if [ "$rc" -eq 0 ]; then
        mark REP_END "$temp" "$label" ok
        return 0
    fi
    echo "ATTENZIONE: benchmark terminato con codice $rc (T=$temp, ripetizione $label)." >&2
    mark REP_FAIL "$temp" "$label" "rc=$rc"
    return 1
}

trap 'stop_server' EXIT
trap 'stop_server; exit 130' INT
trap 'stop_server; exit 143' TERM

# ------------------------------------------------------------
# Riepilogo
# ------------------------------------------------------------
echo
echo "===================================================="
echo "FI Mistral-7B-Instruct-v0.3 - ORANGE PI 5 PLUS"
echo "===================================================="
echo "Dataset:              $DATASET ($NQ domande)"
echo "File modello:         $MODEL_FILE"
echo "Temperature:          $TEMPERATURES"
echo "Ripetizioni:          $REPETITIONS"
echo "Max token:            $N_TOKENS"
echo "Timeout richiesta:    $TIMEOUT s"
echo "Riavvio per rip.:     $RESTART_PER_REP"
echo "Risultati:            $RESULTS_ROOT"
echo "===================================================="

# ------------------------------------------------------------
# Campagna
# ------------------------------------------------------------
for temp in $TEMPERATURES; do
    csv="$RESULTS_ROOT/${CSV_PREFIX}_temp_${temp}.csv"

    if [ "$RESTART_PER_REP" = "1" ]; then
        for k in $(seq 1 "$REPETITIONS"); do
            done_rows=$(rows_for_rep "$csv" "$k")
            if [ "$done_rows" -ge "$NQ" ]; then
                echo "T=$temp ripetizione $k: gia' completa ($done_rows/$NQ), salto."
                continue
            fi
            if [ "$RETRY_FAILED" != "1" ] && \
               grep -Eq "^REP_(FAIL|CRASH) [0-9.]+ ${temp//./\\.} ${k}( |\$)" "$MARKER_LOG" 2>/dev/null; then
                echo "T=$temp ripetizione $k: fallita in una sessione precedente, salto (RETRY_FAILED=1 per ritentare)."
                continue
            fi
            run_batch "$temp" "$k" 1 1 || true
        done
    else
        # Server unico: il benchmark salta le esecuzioni gia' presenti.
        all_done=1
        for k in $(seq 1 "$REPETITIONS"); do
            if [ "$(rows_for_rep "$csv" "$k")" -lt "$NQ" ]; then all_done=0; fi
        done
        if [ "$all_done" = "1" ]; then
            echo "T=$temp: tutte le ripetizioni gia' complete, salto."
            continue
        fi
        if [ "$RETRY_FAILED" != "1" ] && \
           grep -Eq "^REP_(FAIL|CRASH) [0-9.]+ ${temp//./\\.} all( |\$)" "$MARKER_LOG" 2>/dev/null; then
            echo "T=$temp: batch fallito in una sessione precedente, salto (RETRY_FAILED=1 per ritentare)."
            continue
        fi
        run_batch "$temp" "all" "$REPETITIONS" 0 || true
    fi
done

stop_server
trap - EXIT INT TERM

echo
echo "===================================================="
echo "BENCHMARK FI COMPLETATO (o saltato perche' gia' completo)"
echo "===================================================="
exit 0
