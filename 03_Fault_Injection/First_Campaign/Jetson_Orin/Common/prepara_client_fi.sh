#!/bin/bash
# Prepare FI clients from the baseline benchmarks.
# Add the warm-up completion marker used by the FI runner.
# Preserve existing files and show the source diff.






set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/fi_common.sh"

prepara() {  # prepara <originale> <copia>
    local src="$1" dst="$2"
    if [ -e "$dst" ]; then echo "$dst esiste gia': non lo sovrascrivo."; return 0; fi
    python3 -I - "$src" "$dst" <<'PY'
import sys
src, dst = sys.argv[1], sys.argv[2]
L = open(src, encoding='utf-8').read().split('\n')
i = next(k for k, l in enumerate(L) if "print('Warm-up non registrato...')" in l)
ind = L[i][:len(L[i]) - len(L[i].lstrip())]
j = next(k for k in range(i + 1, len(L)) if L[k].strip().startswith('stream_completion('))
call_ind = L[j][:len(L[j]) - len(L[j].lstrip())]
k = next(k for k in range(j + 1, len(L)) if L[k] == call_ind + ')')
L.insert(k + 1, ind + "print('Warm-up completato', flush=True)  # FI Orin: unica riga aggiunta")
open(dst, 'w', encoding='utf-8').write('\n'.join(L))
PY
    echo "== $dst (differenze rispetto all'originale):"
    diff -u "$src" "$dst" || true
}

prepara "$BASE_DIR/baseline_squad/script/benchmark_squad2_gpu_interleaved.py" "$SCRIPTS_DIR/benchmark_squad2_gpu_interleaved_fi.py"
prepara "$BASE_DIR/baseline_asqa/script/benchmark_asqa_gpu_interleaved.py"    "$SCRIPTS_DIR/benchmark_asqa_gpu_interleaved_fi.py"
python3 -m py_compile "$SCRIPTS_DIR/benchmark_squad2_gpu_interleaved_fi.py" "$SCRIPTS_DIR/benchmark_asqa_gpu_interleaved_fi.py" && echo "Sintassi Python dei due client: ok"
