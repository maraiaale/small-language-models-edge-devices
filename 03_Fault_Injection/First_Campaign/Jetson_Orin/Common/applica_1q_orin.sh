#!/bin/bash
# Extract single-question datasets by question ID.
# SQuAD2: 571ce9bddd7acb1400e4c1a2
# ASQA: 7204208827008494698
# Preserve original datasets and report baseline statistics.






set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/fi_common.sh"

OUT="$FI_ROOT/dataset_1q"
mkdir -p "$OUT"

estrai() {  # estrai <dataset> <id> <csv_baseline>
    local ds="$1" id="$2" base="$3"
    dataset_setup "$ds"
    local n pat="\"$id\""
    n=$(grep -c -F "$pat" "$DS_FILE" || true)
    if [ "$n" = "0" ]; then pat="$id"; n=$(grep -c -w -F "$pat" "$DS_FILE" || true); fi   # id numerico, senza virgolette
    if [ "$n" != "1" ]; then
        echo "ERRORE: l'id $id compare $n volte in $DS_FILE (atteso 1)." >&2
        exit 1
    fi
    if [ -s "$OUT/${ds}_q1.jsonl" ]; then
        echo "$OUT/${ds}_q1.jsonl esiste gia': non lo sovrascrivo."
    else
        grep -w -F "$pat" "$DS_FILE" > "$OUT/${ds}_q1.jsonl"
        echo "Creato $OUT/${ds}_q1.jsonl"
    fi
    python3 -I - "$base" "$id" <<'PY'
import csv, statistics as s, sys
csv.field_size_limit(10 ** 9)
r = [x for x in csv.DictReader(open(sys.argv[1], newline='', encoding='utf-8')) if x['question_id'] == sys.argv[2]]
if not r:
    print('  baseline: domanda NON trovata in', sys.argv[1]); sys.exit(0)
l = [float(x['total_latency_s']) for x in r]; t = [int(float(x['generated_tokens'])) for x in r]
print('  baseline T=0.3: %d rep, latenza %.3f +- %.3f s, token mediana %d (min %d, max %d)' % (
    len(l), s.mean(l), s.stdev(l) if len(l) > 1 else 0, s.median(t), min(t), max(t)))
PY
}

estrai squad2 571ce9bddd7acb1400e4c1a2 "$BASE_DIR/baseline_squad/results/qwen2.5-7b-q8_0/squad2_qwen2.5-7b_q8_0_gpu_warm_temp_0.3.csv"
estrai asqa   7204208827008494698     "$BASE_DIR/baseline_asqa/results/qwen2.5-7b-q8_0/asqa_qwen2.5-7b_q8_0_gpu_warm_temp_0.3.csv"
