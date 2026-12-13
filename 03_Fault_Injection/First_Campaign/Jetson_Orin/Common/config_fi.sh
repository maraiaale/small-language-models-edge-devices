#!/bin/bash

# config_fi.sh - configura l'iniettore per un guasto di timing.
#
# Uso:  config_fi.sh <guasto> <ritardo_secondi>
#   guasto: vedi fault_setup in fi_common.sh (sync irq_host1x ... mmap_ctrl)
#   es.:    config_fi.sh sync 3
# Versione Orin (injector v22.0 della tutor): in piu' rispetto all'Orange Pi
# si azzera il filtro sul numero di ioctl (chiave 28 = -1, "none") per IOCTL_DELAY.
#
# Imposta: modo, bersaglio, probabilita' 100%, skip 0, max 0
# (guasto PERMANENTE), ritardo. NON abilita l'iniezione.
#
# Chiavi del debugfs "config" (verificate sul codice v22.0, ramo Orin):
#   0 ENABLE   1 PROBABILITY   6 MODE   8 TARGET
#   12 SKIP_FIRST_N   13 MAX_CORRUPTIONS   14 DELAY_MS
# MODE: 5 IRQ_DELAY, 6 IOCTL_DELAY, 7 OPEN_DELAY, 8 MMAP_DELAY.
# TARGET: indice nella tabella v22.0 del modo (vedi fi_common.sh), 99 = tutti.
# 28 ORIN_IOCTL_NR: -1 = nessun filtro (solo IOCTL_DELAY, dispatcher 1..6).
# ATTENZIONE: sull'Orin la chiave 22 NON e' LOG_LEVEL (e' orin exec_id): non usarla.
# PROBABILITY va a 100: i filtri di IRQ, open e mmap la applicano
# davvero (a 99 salterebbero a caso l'1% delle occorrenze).

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/fi_common.sh"

if [ $# -ne 2 ]; then
    echo "Uso: $0 <guasto> <ritardo_secondi>   (es. $0 sync 3)" >&2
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
if [ "$FAULT_MODE" = "6" ]; then
    w "28 -1"              # Orin: nessun filtro sul numero di ioctl
fi

echo "Configurato: $FAULT_DIR, modo $FAULT_MODE_NAME ($FAULT_MODE), target $FAULT_TARGET, ritardo $DELAY_MS ms, permanente."
echo "Fault Injection NON abilitata. Stato dell'iniettore:"
sudo cat "$FI_STATS" | head -n 12
