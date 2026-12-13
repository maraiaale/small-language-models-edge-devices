#!/bin/bash

# catena_q1_load.sh - campagne FI di CARICAMENTO (ioctl dei dispatcher, open, mmap) con UNA domanda
# per dataset (mediana dei token): 1 iniezione sulla PRIMA chiamata (o sull'istanza scelta con SKIPS)
# del target, armata PRIMA dell'avvio del server a ogni ripetizione.
#
# Uso (SEMPRE dentro tmux):
#   bash catena_q1_load.sh
#   DATASETS="squad2" TARGETS="open_nvmap" DELAYS="3" REPS=2 TAG=_q1test bash catena_q1_load.sh
#
# Variabili: DATASETS (squad2 asqa), TARGETS (nvmap ctrl as channel tsg fence open_* mmap_*),
#   DELAYS (0.5 3, secondi), REPS (10), TIMEOUT (900), TAG (_q1),
#   FI_N (1: iniezioni per ripetizione, cioe' FI_MAX),
#   SKIPS ("0": istanza da colpire per ripetizione, es. "0 1 2 3 4 5 6 7" = k-esima chiamata alla rip. k).
#
# Sicurezza (Orin): dopo ogni campagna controlla il dmesg; se compaiono nuovi errori
# di GPU/driver (GPU_ERR_RX in fi_common.sh: timeout nvgpu/host1x, mmu fault, Oops...)
# la catena si FERMA. Gli avvisi RCU stall (attesi con ritardi > 21 s) si contano
# e si riportano, ma non fermano la catena.
# Riprendibile: rilanciando lo stesso comando le campagne complete si saltano.
# Fermare: touch ~/STOP_CATENA  poi  ferma_fi_qwen.sh
# Riepilogo: ~/catena_q1_load.status   Log: ~/catena_q1_load.log

set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/fi_common.sh"

DATASETS="${DATASETS:-squad2 asqa}"
TARGETS="${TARGETS:-nvmap ctrl as channel tsg fence open_nvmap open_ctrl open_power open_prof open_drm open_fence mmap_nvmap mmap_ctrl}"
DELAYS="${DELAYS:-0.5 3}"
REPS="${REPS:-10}"
TIMEOUT="${TIMEOUT:-900}"
TAG="${TAG:-_q1}"
FI_N="${FI_N:-1}"
SKIPS="${SKIPS:-0}"
DS1Q_DIR="${DS1Q_DIR:-$FI_ROOT/dataset_1q}"
STOP_FILE="${STOP_FILE:-$HOME/STOP_CATENA}"
STATUS="${STATUS:-$HOME/catena_q1_load.status}"
LOG="${LOG:-$HOME/catena_q1_load.log}"

say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

for ds in $DATASETS; do
    [ -s "$DS1Q_DIR/${ds}_q1.jsonl" ] || { echo "ERRORE: manca $DS1Q_DIR/${ds}_q1.jsonl (lancia applica_1q.sh)." >&2; exit 1; }
done
sudo -v || { echo "ERRORE: sudo non disponibile." >&2; exit 1; }
( while true; do sudo -n -v 2>/dev/null; sleep 60; done ) &
KEEPALIVE=$!
trap 'kill $KEEPALIVE 2>/dev/null' EXIT

iommu_count() { sudo -n dmesg 2>/dev/null | grep -ciE "$GPU_ERR_RX" || true; }
rcu_count()   { sudo -n dmesg 2>/dev/null | grep -ciE "$RCU_RX" || true; }

say "CATENA Q1 LOAD INIZIO: dataset=[$DATASETS] target=[$TARGETS] ritardi=[$DELAYS] rip=$REPS iniezioni/rip=$FI_N skip=[$SKIPS] tag=$TAG"
echo "# catena q1 load avviata $(date '+%F %T')" >> "$STATUS"
rm -f "$STOP_FILE"

for ds in $DATASETS; do
  for dly in $DELAYS; do
    for t in $TARGETS; do
        if [ -e "$STOP_FILE" ]; then say "STOP richiesto (file $STOP_FILE): catena interrotta."; echo "STOP $ds $dly $t" >> "$STATUS"; exit 0; fi
        fault_setup "$t" || { say "target sconosciuto: $t"; continue; }
        camp="$FI_ROOT/inj_orin/$ds/${dly}s/${FAULT_DIR}${TAG}/t0.3_${REPS}rep"
        n0=$(iommu_count); r0=$(rcu_count)
        say "AVVIO $ds $t ritardo=${dly}s"
        t_start=$(date +%s)
        DS_FILE_OVERRIDE="$DS1Q_DIR/${ds}_q1.jsonl" \
        FI_AT_START=1 FI_MAX="$FI_N" FI_SKIP_LIST="$SKIPS" \
        FI_TAG="$TAG" RESTART_PER_REP=1 REPS="$REPS" TIMEOUT="$TIMEOUT" \
            bash "$SCRIPTS_DIR/run_fi_qwen.sh" "$ds" "$t" "$dly" >> "$LOG" 2>&1
        rc=$?
        t_end=$(date +%s)
        n1=$(iommu_count); r1=$(rcu_count)
        ok=$(grep -c '^REP_END' "$camp/logs/eventi.log" 2>/dev/null || true)
        ko=$(grep -cE '^REP_(FAIL|CRASH)' "$camp/logs/eventi.log" 2>/dev/null || true)
        inj=$(grep -c 'Injecting' "$camp/logs/dmesg_injector.log" 2>/dev/null || true)
        line="$ds $t ritardo=${dly}s rc=$rc rip_ok=${ok:-0} rip_fail=${ko:-0} iniezioni=${inj:-0} errori_gpu=+$((n1 - n0)) rcu_stall=+$((r1 - r0)) durata=$((t_end - t_start))s"
        say "FINE   $line"
        echo "$line" >> "$STATUS"
        if [ "$((n1 - n0))" -gt 0 ]; then
            say "ATTENZIONE: nuovi errori GPU/driver nel dmesg (vedi GPU_ERR_RX). CATENA FERMATA. Controllare dmesg; probabilmente serve il reboot."
            echo "BLOCCATA dopo $ds $t ${dly}s" >> "$STATUS"
            exit 3
        fi
    done
  done
done
say "CATENA Q1 LOAD FINITA"
echo "# catena q1 load finita $(date '+%F %T')" >> "$STATUS"
