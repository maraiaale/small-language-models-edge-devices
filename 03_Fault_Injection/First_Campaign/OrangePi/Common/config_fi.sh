#!/bin/bash

# config_fi.sh - configura l'iniettore per un guasto di timing.
#
# Uso:  config_fi.sh <guasto> <ritardo_secondi>
#   guasto: open mmap create map destroy submit sync irq0 irq1 irq2 irq_all
#   es.:    config_fi.sh open 25
#
# Imposta: modo, bersaglio, probabilita' 100%, skip 0, max 0
# (guasto PERMANENTE), ritardo. NON abilita l'iniezione.
#
# Chiavi del debugfs "config" (verificate sul codice v20.2):
#   0 ENABLE   1 PROBABILITY   6 MODE   8 TARGET
#   12 SKIP_FIRST_N   13 MAX_CORRUPTIONS   14 DELAY_MS
# MODE: 5 IRQ_DELAY, 6 IOCTL_DELAY, 7 OPEN_DELAY, 8 MMAP_DELAY.
# TARGET: IOCTL 0 submit, 1 create, 2 map, 3 destroy, 4 sync, 99 tutti;
#         IRQ 0/1/2 = core NPU, 99 = tutti; OPEN/MMAP: non usato.
# PROBABILITY va a 100: i filtri di IRQ, open e mmap la applicano
# davvero (a 99 salterebbero a caso l'1% delle occorrenze).

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/fi_common.sh"

if [ $# -ne 2 ]; then
    echo "Uso: $0 <guasto> <ritardo_secondi>   (es. $0 open 25)" >&2
    exit 2
fi

fault_setup "$1" || exit 2
if [ -z "$FAULT_MODE" ]; then
    echo "Guasto 'none': niente da configurare."
    exit 0
fi

DELAY_MS=$(delay_ms_from_s "$2")
if [ "$DELAY_MS" -le 0 ]; then
    echo "ERRORE: ritardo non valido: '$2' secondi." >&2
    exit 2
fi

sudo test -f "$FI_CONFIG"

w() { echo "$1" | sudo tee "$FI_CONFIG" >/dev/null; }

w "0 0"                    # disabilita prima di cambiare i parametri
w "6 $FAULT_MODE"          # modo
w "8 $FAULT_TARGET"        # bersaglio
w "1 100"                  # probabilita' 100%
w "12 0"                   # nessun evento saltato
w "13 0"                   # nessun limite: guasto permanente
w "14 $DELAY_MS"           # ritardo in ms

echo "Configurato: $FAULT_DIR, modo $FAULT_MODE_NAME ($FAULT_MODE), target $FAULT_TARGET, ritardo $DELAY_MS ms, permanente."
echo "Fault Injection NON abilitata. Stato dell'iniettore:"
sudo cat "$FI_STATS" | head -n 12
