#!/bin/bash

# catena_notte.sh - campagne FI di inferenza (1 iniezione da 3 s per domanda)
# una dopo l'altra, con controllo di sicurezza.
#
# Uso (SEMPRE dentro tmux):
#   bash catena_notte.sh
#   DATASETS="squad2" TARGETS="irq0 irq1" REPS=5 bash catena_notte.sh
#
# Variabili: DATASETS (squad2 asqa), TARGETS (irq0 irq1 irq2 submit sync irq_all),
#   REPS (5), DELAY_S (3), TIMEOUT (900 s per richiesta),
#   SQ_MIN/SQ_MAX (finestra della prima iniezione su SQuAD, 0.5-4 s),
#   AS_MIN/AS_MAX (finestra su ASQA, 2-15 s).
#
# Sicurezza: dopo ogni campagna controlla il dmesg; se compare un nuovo
# "switch iommu domain time out" (NPU bloccata) la catena si FERMA. Riprendibile:
# rilanciando lo stesso comando le campagne gia' complete vengono saltate.
# Per fermarla: prima  touch ~/STOP_CATENA  poi  ferma_fi_qwen.sh
# Riepilogo: ~/catena_notte.status   Log: ~/catena_notte.log

set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/fi_common.sh"

DATASETS="${DATASETS:-squad2 asqa}"
TARGETS="${TARGETS:-irq0 irq1 irq2 submit sync irq_all}"
REPS="${REPS:-5}"
DELAY_S="${DELAY_S:-3}"
TIMEOUT="${TIMEOUT:-900}"
SQ_MIN="${SQ_MIN:-0.5}"; SQ_MAX="${SQ_MAX:-4}"
AS_MIN="${AS_MIN:-2}";   AS_MAX="${AS_MAX:-15}"
STOP_FILE="${STOP_FILE:-$HOME/STOP_CATENA}"
STATUS="${STATUS:-$HOME/catena_notte.status}"
LOG="${LOG:-$HOME/catena_notte.log}"

say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

sudo -n true || { echo "ERRORE: sudo non disponibile." >&2; exit 1; }
( while true; do sudo -n -v 2>/dev/null; sleep 60; done ) &
KEEPALIVE=$!
trap 'kill $KEEPALIVE 2>/dev/null' EXIT

iommu_count() { sudo -n dmesg 2>/dev/null | grep -ci "iommu domain time out"; }

say "CATENA INIZIO: dataset=[$DATASETS] target=[$TARGETS] rip=$REPS ritardo=${DELAY_S}s"
echo "# catena avviata $(date '+%F %T')" >> "$STATUS"
rm -f "$STOP_FILE"

for ds in $DATASETS; do
    if [ "$ds" = "asqa" ]; then WMIN="$AS_MIN"; WMAX="$AS_MAX"; else WMIN="$SQ_MIN"; WMAX="$SQ_MAX"; fi
    for t in $TARGETS; do
        if [ -e "$STOP_FILE" ]; then say "STOP richiesto (file $STOP_FILE): catena interrotta."; echo "STOP $ds $t" >> "$STATUS"; exit 0; fi
        fault_setup "$t" || { say "target sconosciuto: $t"; continue; }
        camp="$FI_ROOT/inj_orange/$ds/${DELAY_S}s/${FAULT_DIR}_perq/t0.3_${REPS}rep"
        n0=$(iommu_count)
        say "AVVIO $ds $t (finestra ${WMIN}-${WMAX} s)"
        t_start=$(date +%s)
        FI_PERQ=1 FI_TAG=_perq RESTART_PER_REP=1 REPS="$REPS" TIMEOUT="$TIMEOUT" \
            FI_PERQ_MIN="$WMIN" FI_PERQ_MAX="$WMAX" \
            bash "$SCRIPTS_DIR/run_fi_qwen.sh" "$ds" "$t" "$DELAY_S" >> "$LOG" 2>&1
        rc=$?
        t_end=$(date +%s)
        n1=$(iommu_count)
        ok=$(grep -c '^REP_END' "$camp/logs/eventi.log" 2>/dev/null || true)
        ko=$(grep -cE '^REP_(FAIL|CRASH)' "$camp/logs/eventi.log" 2>/dev/null || true)
        inj=$(grep -c 'Injecting' "$camp/logs/dmesg_injector.log" 2>/dev/null || true)
        line="$ds $t rc=$rc rip_ok=${ok:-0} rip_fail=${ko:-0} iniezioni=${inj:-0} iommu_timeout=+$((n1 - n0)) durata=$((t_end - t_start))s"
        say "FINE   $line"
        echo "$line" >> "$STATUS"
        if [ "$((n1 - n0))" -gt 0 ]; then
            say "ATTENZIONE: NPU probabilmente bloccata (nuovi timeout IOMMU). CATENA FERMATA. Serve il reboot."
            echo "BLOCCATA dopo $ds $t" >> "$STATUS"
            exit 3
        fi
    done
done
say "CATENA FINITA"
echo "# catena finita $(date '+%F %T')" >> "$STATUS"
