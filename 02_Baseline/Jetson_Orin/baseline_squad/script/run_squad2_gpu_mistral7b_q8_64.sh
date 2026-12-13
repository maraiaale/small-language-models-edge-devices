#!/bin/bash
set -euo pipefail


# Paths


BASE_DIR="$HOME/maraia/baseline_gpu"

RESULTS_ROOT="$BASE_DIR/baseline_squad/results/mistral-7b-instruct-v0.3-q8_0"
DATASET="$BASE_DIR/baseline_squad/dataset/squad2_answerable10.jsonl"
BENCHMARK_PY="$BASE_DIR/baseline_squad/script/benchmark_squad2_gpu_interleaved.py"

LLAMA_DIR="$HOME/maraia/llama.cpp"
LLAMA_SERVER="$LLAMA_DIR/build/bin/llama-server"


# Model


MODEL_NAME="mistral-7b-instruct-v0.3"

MODEL_FILE="$HOME/maraia/baseline_gpu/models/Mistral-7B-Instruct-v0.3-Q8_0/Mistral-7B-Instruct-v0.3-Q8_0.gguf"


# Server


HOST="127.0.0.1"
PORT="8080"
SERVER_URL="http://${HOST}:${PORT}"


# Benchmark parameters


TEMPERATURES="${TEMPERATURES:-0.3 0.5 0.7}"
N_TOKENS="${N_TOKENS:-64}"
LIMIT="${LIMIT:-0}"
REPETITIONS="${REPETITIONS:-30}"
TIMEOUT="${TIMEOUT:-900}"
SERVER_READY_TIMEOUT="${SERVER_READY_TIMEOUT:-180}"

SERVER_PID=""

mkdir -p "$RESULTS_ROOT"


# Input validation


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

if [ ! -x "$LLAMA_SERVER" ]; then
    echo "ERRORE: llama-server non trovato:"
    echo "$LLAMA_SERVER"
    exit 1
fi

if [ ! -f "$MODEL_FILE" ]; then
    echo "ERRORE: modello GGUF non trovato:"
    echo "$MODEL_FILE"
    exit 1
fi


# Start llama-server


start_server() {

    local log_file="$1"

    echo
    echo "Chiusura di eventuali llama-server precedenti..."

    pkill -u "$USER" -f '[l]lama-server' 2>/dev/null || true
    sleep 2

    echo "Avvio llama-server CUDA..."
    echo "Log server: $log_file"

    cd "$LLAMA_DIR"

    "$LLAMA_SERVER" \
        -m "$MODEL_FILE" \
        -ngl 99 \
        -c 2048 \
        --parallel 1 \
        --alias "$MODEL_NAME" \
        --host "$HOST" \
        --port "$PORT" \
        --perf \
        > "$log_file" 2>&1 &

    SERVER_PID=$!

    echo "PID server: $SERVER_PID"
    echo "Attendo il server..."

    local ready=0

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
        echo "ERRORE: llama-server non pronto." >&2
        echo "Ultime righe del log:"
        tail -n 120 "$log_file" || true
        exit 1
    fi

    echo "llama-server pronto."
}


# Stop server


stop_server() {

    if [ -n "${SERVER_PID:-}" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "Arresto llama-server PID $SERVER_PID..."
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi

    SERVER_PID=""
}


# Summary


echo
echo "===================================================="
echo "SQUAD2 BASELINE - JETSON AGX ORIN"
echo "===================================================="
echo "Modello:              $MODEL_NAME"
echo "File modello:         $MODEL_FILE"
echo "Quantizzazione:       Q8_0"
echo "Backend:              llama.cpp / CUDA"
echo "Dataset:              $DATASET"
echo "Temperature:          $TEMPERATURES"
echo "Top-p:                0.9"
echo "Max token:            $N_TOKENS"
echo "LIMIT:                $LIMIT"
echo "Ripetizioni/domanda:  $REPETITIONS"
echo "Ordine:               INTERLEAVED"
echo "Risultati:            $RESULTS_ROOT"
echo "===================================================="

trap 'stop_server' EXIT
trap 'stop_server; exit 130' INT TERM


# Start server once


SERVER_LOG="$RESULTS_ROOT/llama_server_mistral7b_q8_0_warm.log"

start_server "$SERVER_LOG"


# Benchmark


for temp in $TEMPERATURES; do

    temp_label="${temp/./_}"
    temp_dir="$RESULTS_ROOT/temp_$temp_label"

    csv_path="$RESULTS_ROOT/squad2_mistral7b_q8_0_gpu_warm_temp_${temp}.csv"

    mkdir -p "$temp_dir"

    echo
    echo "===================================================="
    echo "TEMPERATURA: $temp"
    echo "Ripetizioni: $REPETITIONS"
    echo "Max token:   $N_TOKENS"
    echo "CSV:         $csv_path"
    echo "Output:      $temp_dir"
    echo "===================================================="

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
        --csv-path "$csv_path" \
        --output-dir "$temp_dir"

done





stop_server
trap - EXIT INT TERM

echo
echo "===================================================="
echo "BENCHMARK SQUAD2 COMPLETATO"
echo "Modello: $MODEL_NAME"
echo "Temperature: $TEMPERATURES"
echo "Ripetizioni per domanda: $REPETITIONS"
echo "Risultati: $RESULTS_ROOT"
echo "===================================================="


