#!/bin/bash
# Stop an active FI campaign and report its progress.
# Run from a separate SSH shell, outside campaign tmux.
# Completed repetitions remain available for resumption.




set -u
source "$(dirname "${BASH_SOURCE[0]}")/fi_common.sh"

STATE_FILE="$FI_ROOT/campagna_corrente.cmd"

mine() { pgrep -u "$USER" -f "$1" | tr "\n" " " || true; }

INNER=$(mine "$P_INNER")
CLIENT=$(mine "$P_CLIENT")
SERVER=$(mine "$P_SERVER")
ORCH=$(mine "$P_ORCH")

if [ -z "$INNER$CLIENT$SERVER$ORCH" ]; then
    echo "Nessuna campagna in corso."
else
    echo "Processi trovati: orchestratore[$ORCH] interno[$INNER] client[$CLIENT] server[$SERVER]"
    sudo -n true || true
    # 1. interno e client (Ctrl+C non funziona: serve kill -9)
    if [ -n "$INNER$CLIENT" ]; then kill -9 $INNER $CLIENT 2>/dev/null; fi
    sleep 3
    # 2. server RKLLama
    if [ -n "$SERVER" ]; then kill $SERVER 2>/dev/null; fi
    # 3. attesa del cleanup dell'orchestratore (disabilita FI, stats): mai kill -9 su di lui
    echo "Attendo la chiusura dell'orchestratore (fino a 4 minuti)..."
    for i in $(seq 1 120); do
        [ -z "$(mine "$P_ORCH")" ] && break
        sleep 2
    done
    if [ -n "$(mine "$P_ORCH")" ]; then
        echo "ATTENZIONE: l'orchestratore e' ancora attivo: non uccidere con kill -9, riprova tra poco."
    fi
    sleep 1
    for p in "$P_INNER" "$P_CLIENT" "$P_SERVER"; do
        if [ -n "$(mine "$p")" ]; then echo "ATTENZIONE: processo ancora presente ($p)"; fi
    done
fi

echo
echo "Stato iniettore:"
sudo cat "$FI_STATS" 2>/dev/null | grep -m1 'Enabled:' || echo "  (stats non leggibili)"
if ! sudo cat "$FI_STATS" 2>/dev/null | grep -Fq "Enabled: no"; then
    if [ -z "$(mine "$P_ORCH")" ]; then
        echo "Fault injection ancora abilitata senza campagna: la disabilito."
        echo "0 0" | sudo tee "$FI_CONFIG" >/dev/null
        sudo cat "$FI_STATS" 2>/dev/null | grep -m1 'Enabled:'
    fi
fi

echo
if [ -f "$STATE_FILE" ]; then
    CAMPAIGN_DIR=$(grep '^CAMPAIGN_DIR=' "$STATE_FILE" | head -n1 | cut -d= -f2-)
    TEMPS=$(grep '^TEMPERATURES=' "$STATE_FILE" | head -n1 | cut -d= -f2- | tr -d '"')
    REPS=$(grep '^REPS=' "$STATE_FILE" | head -n1 | cut -d= -f2-)
    CSV_PREFIX=$(grep '^CSV_PREFIX=' "$STATE_FILE" | head -n1 | cut -d= -f2-)
    echo "Campagna: $CAMPAIGN_DIR"
    echo "Ripetizioni (domande registrate per ripetizione):"
    for T in $TEMPS; do
        csvp="$CAMPAIGN_DIR/results/${CSV_PREFIX}_temp_${T}.csv"
        line="  T=$T:"
        for k in $(seq 1 "$REPS"); do
            line="$line rip$k=$(rows_for_rep "$csvp" "$k")"
        done
        echo "$line"
    done
    echo
    echo "Per riprendere (in un tmux nuovo):"
    echo "  $(grep '^RESUME_CMD=' "$STATE_FILE" | head -n1 | cut -d= -f2-)"
else
    echo "Nessuna campagna registrata in $STATE_FILE."
fi
