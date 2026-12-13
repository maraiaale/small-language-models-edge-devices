#!/bin/bash
set -euo pipefail


# Paths


BASE_DIR="$HOME/baseline_npu"

RESULTS_ROOT="$BASE_DIR/baseline_asqa/results/qwen2.5-3b"

DATASET="$BASE_DIR/baseline_asqa/dataset/asqa_subset_10_context.jsonl"

BENCHMARK_PY="$BASE_DIR/baseline_asqa/scripts/benchmark_asqa_npu_context_warm.py"

RKLLAMA_DIR="$HOME/rkllama"
MODELS_ROOT="$BASE_DIR/models"



# Model


MODEL_NAME="qwen2.5-3b-instruct"

MODEL_FILE="$MODELS_ROOT/qwen2.5-3b-instruct/Qwen2.5-3B-Instruct-rk3588-w8a8-opt-0-hybrid-ratio-0.0.rkllm"



# Server


HOST="127.0.0.1"
PORT="8080"
SERVER_URL="http://${HOST}:${PORT}"



# Benchmark parameters


TEMPERATURES="${TEMPERATURES:-0.3 0.5 0.7}"

N_TOKENS="${N_TOKENS:-768}"

LIMIT="${LIMIT:-0}"

REPETITIONS="${REPETITIONS:-30}"

TIMEOUT="${TIMEOUT:-900}"

SERVER_READY_TIMEOUT="${SERVER_READY_TIMEOUT:-180}"

SERVER_PID=""



# Setup


mkdir -p "$RESULTS_ROOT"

echo "Controllo file richiesti..."


if [ ! -f "$DATASET" ]; then

    echo "ERRORE: dataset non trovato:"
    echo "$DATASET"

    exit 1

fi


if [ ! -f "$BENCHMARK_PY" ]; then

    echo "ERRORE: benchmark Python non trovato:"
    echo "$BENCHMARK_PY"

    exit 1

fi


if [ ! -f "$MODEL_FILE" ]; then

    echo "ERRORE: modello RKLLM non trovato:"
    echo "$MODEL_FILE"

    exit 1

fi


if [ ! -d "$RKLLAMA_DIR" ]; then

    echo "ERRORE: directory RKLLama non trovata:"
    echo "$RKLLAMA_DIR"

    exit 1

fi



# Start RKLLama server


start_server() {

    local log_file="$1"

    echo
    echo "Chiusura di eventuali server RKLLama precedenti..."

    pkill -u "$USER" \
        -f '[p]ython3 -m rkllama.server.server' \
        2>/dev/null || true

    sleep 2

    echo "Avvio RKLLama server..."
    echo "Log server: $log_file"

    cd "$RKLLAMA_DIR"

    PYTHONPATH="$RKLLAMA_DIR/src" \
    python3 -m rkllama.server.server \
        --models "$MODELS_ROOT" \
        --processor rk3588 \
        --port "$PORT" \
        > "$log_file" 2>&1 &

    SERVER_PID=$!

    echo "PID server: $SERVER_PID"
    echo "Attendo il server..."

    local ready=0

    for _ in $(seq 1 "$SERVER_READY_TIMEOUT"); do

        if curl -fsS \
            "$SERVER_URL/v1/models" \
            >/dev/null 2>&1; then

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

        echo "Ultime righe del log:"

        tail -n 120 "$log_file" || true

        exit 1

    fi

    echo "RKLLama server pronto."
}



# Stop server


stop_server() {

    if [ -n "${SERVER_PID:-}" ] \
       && kill -0 "$SERVER_PID" 2>/dev/null; then

        echo "Arresto RKLLama server PID $SERVER_PID..."

        kill "$SERVER_PID" 2>/dev/null || true

        wait "$SERVER_PID" 2>/dev/null || true

    fi

    SERVER_PID=""
}



# Configuration summary


echo
echo "===================================================="
echo "ASQA BASELINE - ORANGE PI 5 PLUS"
echo "===================================================="
echo "Modello:              $MODEL_NAME"
echo "File modello:         $MODEL_FILE"
echo "Backend:              RKLLama / RKLLM / RK3588 NPU"
echo "Dataset:              $DATASET"
echo "Temperature:          $TEMPERATURES"
echo "Top-p:                0.9"
echo "Max token:            $N_TOKENS"
echo "LIMIT:                $LIMIT"
echo "Ripetizioni/domanda:  $REPETITIONS"
echo "Ordine:               INTERLEAVED"
echo "===================================================="
echo



# Automatic cleanup


trap 'stop_server' EXIT

trap 'stop_server; exit 130' INT TERM



# Server startup
#
# Start the server once.
# Reuse the server across temperatures.


SERVER_LOG="$RESULTS_ROOT/rkllama_server_qwen2.5-3b_warm.log"

start_server "$SERVER_LOG"



# Benchmark


for temp in $TEMPERATURES; do

    temp_label="${temp/./_}"

    TEMP_DIR="$RESULTS_ROOT/temp_$temp_label"

    CSV_PATH="$RESULTS_ROOT/asqa_qwen2.5-3b_rkllm_npu_warm_temp_${temp}.csv"

    mkdir -p "$TEMP_DIR"

    echo
    echo "===================================================="
    echo "TEMPERATURA: $temp"
    echo "===================================================="
    echo "Ripetizioni: $REPETITIONS"
    echo "Max token:   $N_TOKENS"
    echo "Ordine:"
    echo "  Run 1  -> Q1 ... Q10"
    echo "  Run 2  -> Q1 ... Q10"
    echo "  ..."
    echo "  Run 30 -> Q1 ... Q10"
    echo
    echo "CSV:"
    echo "$CSV_PATH"
    echo
    echo "Output:"
    echo "$TEMP_DIR"
    echo "===================================================="
    echo


    python3 "$BENCHMARK_PY" \
        --model-name "$MODEL_NAME" \
        --dataset "$DATASET" \
        --server-url "$SERVER_URL" \
        --server-pid "$SERVER_PID" \
        --temperature "$temp" \
        --repetitions "$REPETITIONS" \
        --tokens "$N_TOKENS" \
        --limit "$LIMIT" \
        --timeout "$TIMEOUT" \
        --server-ready-timeout "$SERVER_READY_TIMEOUT" \
        --warmup-request \
        --csv-path "$CSV_PATH" \
        --output-dir "$TEMP_DIR"

done






stop_server

trap - EXIT INT TERM

echo
echo "===================================================="
echo "BENCHMARK ASQA COMPLETATO"
echo "===================================================="
echo "Modello: $MODEL_NAME"
echo "Temperature: $TEMPERATURES"
echo "Ripetizioni per domanda: $REPETITIONS"
echo "Risultati:"
echo "$RESULTS_ROOT"
echo "===================================================="