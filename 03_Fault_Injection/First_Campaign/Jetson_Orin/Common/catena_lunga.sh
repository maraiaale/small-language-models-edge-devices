#!/bin/bash

# catena_lunga.sh - campagne FI con ritardi LUNGHI (25 s, 65 s) sull'Orin,
# con raccolta dei log di un eventuale kernel panic e ripresa dopo il riavvio.
#
# NON modifica gli script esistenti: per ogni campagna chiama run_fi_qwen.sh
# con le STESSE variabili di catena_q1.sh (inferenza) e catena_q1_load.sh
# (caricamento). Va copiato nella cartella scripts/ di ogni modello
# (Qwen e Mistral): legge fi_common.sh della sua cartella.
#
# Uso (SEMPRE dentro tmux, un blocco alla volta):
#   BLOCCO=load DELAYS="25" bash catena_lunga.sh
#   BLOCCO=sync DELAYS="25" bash catena_lunga.sh
#   BLOCCO=irq  DELAYS="25" bash catena_lunga.sh
#   DRY_RUN=1 BLOCCO=load DELAYS="25 65" bash catena_lunga.sh   (mostra solo il piano)
#
# Dopo un riavvio (panic=10 o spegnimento manuale): rilanciare LO STESSO comando
# in un tmux nuovo. Lo script:
#   1. capisce dal file di stato che il boot e' cambiato durante una campagna;
#   2. copia in <campagna>/logs/crash_<n>/ pstore (dmesg/console-ramoops, anche
#      quelli archiviati da systemd-pstore), journal del boot precedente,
#      kern.log, dmesg del nuovo boot, parametri di panico, cartelle extra;
#   3. classifica: PANIC (c'e' "Kernel panic"), OOPS, RIAVVIO_SENZA_PANIC;
#   4. registra la ripetizione che era in corso come REP_CRASH in eventi.log
#      (stesso formato di run_fi_qwen.sh, quindi non viene ritentata);
#   5. secondo CHIUDI_DOPO_CRASH (default 1) chiude la campagna (file CAMPAGNA_CHIUSA):
#      dopo un crash basta quella ripetizione per quel target;
#   6. ricarica l'injector se manca e continua con le campagne successive.
#
# Variabili:
#   BLOCCO        load | sync | irq  (sceglie TARGETS se TARGETS non e' dato)
#   TARGETS       lista esplicita di target (nomi di fi_common.sh)
#   DELAYS        ritardi in secondi (obbligatorio), es. "25" o "25 65"
#   DATASETS      "squad2 asqa"      REPS 10    TIMEOUT 900    TAG _q1
#   FI_N 1  FI_GAP 6  SKIPS 0        (come le catene q1)
#   CTRL_TAG      se non vuoto: controlli none con tag CTRL_TAG all'inizio e
#                 CTRL_TAG"post" alla fine (es. CTRL_TAG=_q1e). Default: nessuno.
#   CHIUDI_DOPO_CRASH  1 = dopo QUALSIASI riavvio la campagna si chiude (default)
#                 panic = si chiude solo se c'e' traccia di panic/Oops; 0 = mai
#   FERMA_SU_ERRORI_GPU 1 = come le catene q1: nuovi errori GPU nel dmesg -> stop (default 1)
#   CARICA_INJECTOR 1 = se l'injector non e' caricato fa insmod (default 1)
#   SYNC_S        ogni quanti secondi forzare su disco i log della campagna (2)
#   EXTRA_LOG_DIRS cartelle in cui altri (es. la tutor) salvano log di panic:
#                 si copiano i file modificati dall'inizio della campagna
#   DRY_RUN       1 = non esegue nulla, mostra il piano e l'eventuale recupero
# Ordine: ritardo -> dataset -> target (tutti i 25 s prima dei 65 s).
# Fermare: touch ~/STOP_CATENA (si ferma a fine campagna) oppure ferma_fi_qwen.sh
# Riepilogo: ~/catena_lunga_<modello>.status   Log: ~/catena_lunga_<modello>.log
# Stato:     ~/catena_lunga_<modello>.stato

set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/fi_common.sh"

MODELLO="$(basename "$FI_ROOT")"
BLOCCO="${BLOCCO:-}"
case "$BLOCCO" in
    load) DEF_T="nvmap ctrl as channel tsg fence open_nvmap open_ctrl open_power open_prof open_drm open_fence mmap_nvmap mmap_ctrl" ;;
    sync) DEF_T="sync" ;;
    irq)  DEF_T="irq_host1x irq_nonstall irq_stall" ;;
    "")   DEF_T="" ;;
    *) echo "ERRORE: BLOCCO deve essere load, sync o irq." >&2; exit 2 ;;
esac
TARGETS="${TARGETS:-$DEF_T}"
DELAYS="${DELAYS:-}"
DATASETS="${DATASETS:-squad2 asqa}"
REPS="${REPS:-10}"
TIMEOUT="${TIMEOUT:-900}"
TAG="${TAG:-_q1}"
FI_N="${FI_N:-1}"
FI_GAP="${FI_GAP:-6}"
SKIPS="${SKIPS:-0}"
CTRL_TAG="${CTRL_TAG:-}"
CHIUDI_DOPO_CRASH="${CHIUDI_DOPO_CRASH:-1}"
FERMA_SU_ERRORI_GPU="${FERMA_SU_ERRORI_GPU:-1}"
CARICA_INJECTOR="${CARICA_INJECTOR:-1}"
SYNC_S="${SYNC_S:-2}"
EXTRA_LOG_DIRS="${EXTRA_LOG_DIRS:-}"
DRY_RUN="${DRY_RUN:-0}"
DS1Q_DIR="${DS1Q_DIR:-$FI_ROOT/dataset_1q}"
STOP_FILE="${STOP_FILE:-$HOME/STOP_CATENA}"
STATUS="${STATUS:-$HOME/catena_lunga_${MODELLO}.status}"
LOG="${LOG:-$HOME/catena_lunga_${MODELLO}.log}"
STATO_FILE="${STATO_FILE:-$HOME/catena_lunga_${MODELLO}.stato}"
PSTORE_NOTI="${PSTORE_NOTI:-$HOME/catena_lunga_${MODELLO}.pstore_noti}"
LOCK_FILE="$HOME/catena_lunga.lock"
PSTORE_DIR=/sys/fs/pstore
PSTORE_ARCH=/var/lib/systemd/pstore

[ -n "$TARGETS" ] || { echo "ERRORE: indica BLOCCO=load|sync|irq oppure TARGETS." >&2; exit 2; }
[ -n "$DELAYS" ]  || { echo "ERRORE: indica DELAYS (es. DELAYS=\"25\")." >&2; exit 2; }
for t in $TARGETS; do fault_setup "$t" >/dev/null || exit 2; done
for ds in $DATASETS; do
    [ -s "$DS1Q_DIR/${ds}_q1.jsonl" ] || { echo "ERRORE: manca $DS1Q_DIR/${ds}_q1.jsonl" >&2; exit 1; }
done

say()  { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
boot_id() { cat /proc/sys/kernel/random/boot_id; }
get()  { sed -n "s/^$1=//p" "$STATO_FILE" 2>/dev/null | head -n 1; }
camp_dir() {  # camp_dir ds target ritardo tag
    fault_setup "$2" >/dev/null
    local lab="${3}s"; [ -z "$FAULT_MODE" ] && lab="0s"
    echo "$FI_ROOT/inj_orin/$1/$lab/${FAULT_DIR}$4/t0.3_${REPS}rep"
}

# Allow one active campaign chain per board.
exec 9>"$LOCK_FILE"
flock -n 9 || { echo "ERRORE: un'altra catena_lunga e' gia' attiva (lock $LOCK_FILE)." >&2; exit 1; }

if [ "$DRY_RUN" != "1" ]; then
    sudo -v || { echo "ERRORE: sudo non disponibile." >&2; exit 1; }
    ( while true; do sudo -n -v 2>/dev/null; sleep 60; done ) &
    KEEPALIVE=$!
else
    KEEPALIVE=""
fi
SYNC_PID=""
fine() {
    [ -n "$SYNC_PID" ] && kill "$SYNC_PID" 2>/dev/null
    [ -n "$KEEPALIVE" ] && kill "$KEEPALIVE" 2>/dev/null
}
trap fine EXIT


# Persist state immediately to survive kernel panics.

scrivi_stato() {   # scrivi_stato STATO camp ds target ritardo
    [ "$DRY_RUN" = "1" ] && return 0
    local tmp="$STATO_FILE.tmp" i0 i0h
    if [ "$1" = "IN_CORSO" ]; then i0=$(date +%s); i0h=$(date '+%F %T')
    else i0=$(get INIZIO); i0h=$(get INIZIO_H); fi
    {
        echo "STATO=$1"; echo "BOOT_ID=$(boot_id)"; echo "CAMP=$2"
        echo "DS=$3"; echo "TGT=$4"; echo "DLY=$5"
        echo "INIZIO=$i0"; echo "INIZIO_H=$i0h"; echo "AGGIORNATO_H=$(date '+%F %T')"
    } > "$tmp" && mv -f "$tmp" "$STATO_FILE"
    sync "$STATO_FILE" "$(dirname "$STATO_FILE")" 2>/dev/null || true
}

# Identify new pstore files by checksum after reboot.
pstore_impronte() {
    sudo -n find "$PSTORE_DIR" -maxdepth 1 -type f -exec sha256sum {} + 2>/dev/null | awk '{print $1}' | sort -u
}


# Post-reboot log collection

raccogli_log() {   # raccogli_log cartella_crash inizio_epoch boot_id_precedente camp
    local cdir="$1" t0="$2" oldb="$3" camp="$4" f h jid
    mkdir -p "$cdir/pstore" "$cdir/pstore_archiviato" "$cdir/extra"

    # pstore attuale (ramoops): dmesg-ramoops-* (panic/oops), console-ramoops-* (console del boot precedente)
    if mountpoint -q "$PSTORE_DIR"; then
        sudo -n ls -la --time-style=full-iso "$PSTORE_DIR" > "$cdir/pstore_ls.txt" 2>&1
        while IFS= read -r f; do
            [ -n "$f" ] || continue
            h=$(sudo -n sha256sum "$f" | awk '{print $1}')
            sudo -n cat "$f" > "$cdir/pstore/$(basename "$f")" 2>/dev/null
            if [ -s "$PSTORE_NOTI" ] && grep -qx "$h" "$PSTORE_NOTI"; then
                echo "vecchio $(basename "$f")" >> "$cdir/pstore_nuovi.txt"
            else
                echo "NUOVO   $(basename "$f")" >> "$cdir/pstore_nuovi.txt"
                cp "$cdir/pstore/$(basename "$f")" "$cdir/pstore/NUOVO_$(basename "$f")"
            fi
        done < <(sudo -n find "$PSTORE_DIR" -maxdepth 1 -type f 2>/dev/null | sort)
        [ -s "$PSTORE_NOTI" ] || echo "(nessuna impronta precedente: tutti i file sono considerati nuovi)" >> "$cdir/pstore_nuovi.txt"
    else
        echo "$PSTORE_DIR non montato" > "$cdir/pstore_ls.txt"
    fi
    # Archived pstore records.
    if sudo -n test -d "$PSTORE_ARCH"; then
        while IFS= read -r f; do
            [ -n "$f" ] || continue
            sudo -n cat "$f" > "$cdir/pstore_archiviato/$(echo "${f#$PSTORE_ARCH/}" | tr '/' '_')" 2>/dev/null
        done < <(sudo -n find "$PSTORE_ARCH" -type f -newermt "@$t0" 2>/dev/null | sort)
    fi

    # Previous boot journal, if persistent.
    jid="${oldb//-/}"
    if timeout 120 sudo -n journalctl -k -b "$jid" -o short-iso-precise --no-pager > "$cdir/journal_kernel_boot_prec.txt" 2>&1; then
        timeout 120 sudo -n journalctl -b "$jid" -n 1000 -o short-iso-precise --no-pager > "$cdir/journal_tutto_boot_prec_ultime1000.txt" 2>&1
    else
        echo "journal del boot precedente non disponibile (journal non persistente?)" >> "$cdir/journal_kernel_boot_prec.txt"
    fi
    timeout 120 sudo -n journalctl --list-boots --no-pager 2>&1 | tail -n 5 > "$cdir/journal_list_boots.txt"

    # Syslog and kernel logs, if available.
    for f in /var/log/kern.log /var/log/syslog; do
        sudo -n test -f "$f" && sudo -n tail -n 3000 "$f" > "$cdir/$(basename "$f")_ultime3000.txt" 2>/dev/null
    done
    sudo -n ls -la /var/crash > "$cdir/var_crash_ls.txt" 2>&1

    # Additional crash log directories.
    for dir in $EXTRA_LOG_DIRS; do
        sudo -n test -d "$dir" || { echo "manca $dir" >> "$cdir/extra/LEGGIMI.txt"; continue; }
        while IFS= read -r f; do
            [ -n "$f" ] || continue
            sudo -n cat "$f" > "$cdir/extra/$(echo "$f" | sed 's#^/##; s#/#_#g')" 2>/dev/null
        done < <(sudo -n find "$dir" -type f -newermt "@$t0" -size -100M 2>/dev/null | sort)
    done

    # Current boot context
    sudo -n dmesg --time-format iso > "$cdir/dmesg_boot_successivo.txt" 2>&1
    timeout 30 last -x -n 20 > "$cdir/last_x.txt" 2>&1
    {
        echo "boot precedente: $oldb"; echo "boot attuale:    $(boot_id)"
        echo "uptime: $(cat /proc/uptime)"; echo
        grep -H . /proc/sys/kernel/{panic,panic_on_oops,panic_on_rcu_stall,panic_print,printk} \
                  /sys/module/rcupdate/parameters/rcu_cpu_stall_timeout 2>/dev/null
        echo; grep . /sys/module/ramoops/parameters/* 2>/dev/null
        echo; sudo -n nvpmodel -q 2>&1 | head -n 2
    } > "$cdir/contesto.txt"
    tail -n 300 "$camp/logs/dmesg_injector.log" > "$cdir/dmesg_injector_ultime300.txt" 2>/dev/null
    tail -n 40  "$camp/logs/eventi.log"         > "$cdir/eventi_ultime40.txt" 2>/dev/null
    sync "$cdir" 2>/dev/null || true
}

recupero() {
    [ -f "$STATO_FILE" ] || return 0
    [ "$(get STATO)" = "IN_CORSO" ] || return 0
    local oldb camp ds t dly t0 cdir n classe rep fonti chiudi
    oldb=$(get BOOT_ID); camp=$(get CAMP); ds=$(get DS); t=$(get TGT); dly=$(get DLY); t0=$(get INIZIO)

    if [ "$oldb" = "$(boot_id)" ]; then
        say "RECUPERO: catena precedente interrotta SENZA riavvio ($ds $t ${dly}s): nessun crash, la campagna riprende normalmente."
        [ "$DRY_RUN" = "1" ] || echo "INTERROTTA_SENZA_RIAVVIO $ds $t ritardo=${dly}s" >> "$STATUS"
        return 0
    fi

    say "RECUPERO: la board si e' riavviata durante $ds $t ${dly}s (iniziata $(get INIZIO_H))."
    if [ "$DRY_RUN" = "1" ]; then say "DRY_RUN: raccoglierei i log in $camp/logs/crash_<n>/ e chiuderei la campagna (CHIUDI_DOPO_CRASH=$CHIUDI_DOPO_CRASH)."; return 0; fi

    n=1; while [ -e "$camp/logs/crash_$n" ]; do n=$((n + 1)); done
    cdir="$camp/logs/crash_$n"
    raccogli_log "$cdir" "$t0" "$oldb" "$camp"

    # Classify crashes using evidence from the previous boot.
    fonti=$(ls "$cdir"/pstore/NUOVO_* "$cdir"/pstore_archiviato/* "$cdir/journal_kernel_boot_prec.txt" "$cdir"/extra/* 2>/dev/null)
    classe=RIAVVIO_SENZA_PANIC
    if [ -n "$fonti" ]; then
        if   grep -qaE 'Kernel panic' $fonti 2>/dev/null; then classe=PANIC
        elif grep -qaE 'Oops|Internal error|BUG:' $fonti 2>/dev/null; then classe=OOPS
        fi
        grep -haE 'Kernel panic|Oops|Internal error|BUG:|rcu.*(stall|detected stalls)|Injecting|nvgpu.*(time ?out|timed out)|watchdog|Rebooting' $fonti 2>/dev/null \
            | head -n 60 > "$cdir/righe_chiave.txt"
    fi

    # Identify the unfinished repetition.
    rep=$(awk '/^SERVER_START/ { t=$3; l=$4; run=1; next }
               /^(REP_END|REP_FAIL|REP_CRASH)/ { if ($3==t && $4==l) run=0; next }
               END { if (run) print t, l }' "$camp/logs/eventi.log" 2>/dev/null)
    if [ -n "$rep" ]; then
        set -- $rep
        echo "REP_CRASH $(date +%s.%N) $1 $2 riavvio_$classe" >> "$camp/logs/eventi.log"
        sync "$camp/logs/eventi.log" 2>/dev/null || true
        rep="T=$1 rip=$2"
    else
        rep="nessuna ripetizione in corso"
    fi
    {
        echo "classe: $classe"; echo "campagna: $camp"; echo "ripetizione: $rep"
        echo "boot precedente: $oldb  -> attuale: $(boot_id)"
        echo "campagna iniziata: $(get INIZIO_H)   recupero: $(date '+%F %T')"
        echo "ultimo FI_ARMED:  $(grep '^FI_ARMED' "$camp/logs/eventi.log" 2>/dev/null | tail -n 1)"
        echo "ultima iniezione: $(grep 'Injecting' "$camp/logs/dmesg_injector.log" 2>/dev/null | tail -n 1)"
        echo "fonti usate per la classe: ${fonti:-nessuna}"
    } > "$cdir/riepilogo.txt"

    chiudi=0
    case "$CHIUDI_DOPO_CRASH" in
        1) chiudi=1 ;;
        panic) case "$classe" in PANIC|OOPS) chiudi=1 ;; esac ;;
    esac
    if [ "$chiudi" = "1" ]; then
        { echo "chiusa $(date '+%F %T') dopo $classe ($rep)"; echo "log: $cdir"; } >> "$camp/CAMPAGNA_CHIUSA"
    fi
    say "RECUPERO: classe=$classe, $rep, log in $cdir"
    echo "CRASH $ds $t ritardo=${dly}s classe=$classe $rep chiusa=$chiudi log=$cdir" >> "$STATUS"
    scrivi_stato RECUPERATA "$camp" "$ds" "$t" "$dly"
}

# Avoid SIGPIPE-related false negatives under pipefail.

ensure_injector() {
    local st
    if ! grep -q '^injector ' /proc/modules; then
        [ "$CARICA_INJECTOR" = "1" ] || { say "ERRORE: injector non caricato (CARICA_INJECTOR=0)."; return 1; }
        sudo insmod "$INJECTOR_KO" || { say "ERRORE: insmod $INJECTOR_KO fallito."; return 1; }
        say "injector caricato."
    fi
    st=$(sudo cat "$FI_STATS" 2>/dev/null) || { say "ERRORE: stats dell'injector non leggibili."; return 1; }
    case "$st" in *"Injector v${INJECTOR_VERSION_ATTESA} ==="*) ;; *) say "ERRORE: injector diverso dalla v${INJECTOR_VERSION_ATTESA}: $(printf '%s\n' "$st" | head -n 1)"; return 1 ;; esac
    case "$st" in *"Enabled: no"*) ;; *) say "ERRORE: injector gia' abilitato: non parto."; return 1 ;; esac
}

iommu_count() { sudo -n dmesg 2>/dev/null | grep -ciE "$GPU_ERR_RX" || true; }
rcu_count()   { sudo -n dmesg 2>/dev/null | grep -ciE "$RCU_RX" || true; }


# Single campaign using q1 settings.

esegui() {   # esegui ds target ritardo tag  -> 0 ok, 3 stop catena
    local ds="$1" t="$2" dly="$3" tag="$4" camp rc n0 r0 n1 r1 ok ko inj ts te line tipo
    camp=$(camp_dir "$ds" "$t" "$dly" "$tag")
    fault_setup "$t" >/dev/null
    if [ -z "$FAULT_MODE" ]; then tipo=controllo; dly=0
    elif [ "$FAULT_RESTART" = "1" ]; then tipo=caricamento
    else tipo=inferenza; fi

    if [ -e "$STOP_FILE" ]; then say "STOP richiesto ($STOP_FILE)."; echo "STOP $ds $t ${dly}s" >> "$STATUS"; return 3; fi
    if [ -e "$camp/CAMPAGNA_CHIUSA" ]; then say "SALTO $ds $t ${dly}s: chiusa dopo crash ($(tail -n 2 "$camp/CAMPAGNA_CHIUSA" | head -n 1))"; return 0; fi
    if [ "$DRY_RUN" = "1" ]; then
        ok=$(grep -c '^REP_END .* ok' "$camp/logs/eventi.log" 2>/dev/null || true)
        say "PIANO  $tipo $ds $t ${dly}s -> $camp (rip ok finora: ${ok:-0}/$REPS)"; return 0
    fi
    if [ "$tipo" != "controllo" ]; then ensure_injector || return 3; fi

    mkdir -p "$camp/logs"
    scrivi_stato IN_CORSO "$camp" "$ds" "$t" "$dly"
    pstore_impronte > "$PSTORE_NOTI.tmp" && mv -f "$PSTORE_NOTI.tmp" "$PSTORE_NOTI"
    ( while sleep "$SYNC_S"; do
        sync -d "$camp/logs/dmesg_injector.log" "$camp/logs/eventi.log" "$camp"/logs/console_s*.log 2>/dev/null
      done ) &
    SYNC_PID=$!

    n0=$(iommu_count); r0=$(rcu_count); ts=$(date +%s)
    say "AVVIO  $tipo $ds $t ritardo=${dly}s"
    case "$tipo" in
        controllo)
            DS_FILE_OVERRIDE="$DS1Q_DIR/${ds}_q1.jsonl" FI_TAG="$tag" RESTART_PER_REP=1 REPS="$REPS" \
                bash "$SCRIPTS_DIR/run_fi_qwen.sh" "$ds" none 0 >> "$LOG" 2>&1 ;;
        caricamento)
            DS_FILE_OVERRIDE="$DS1Q_DIR/${ds}_q1.jsonl" \
            FI_AT_START=1 FI_MAX="$FI_N" FI_SKIP_LIST="$SKIPS" \
            FI_TAG="$tag" RESTART_PER_REP=1 REPS="$REPS" TIMEOUT="$TIMEOUT" \
                bash "$SCRIPTS_DIR/run_fi_qwen.sh" "$ds" "$t" "$dly" >> "$LOG" 2>&1 ;;
        inferenza)
            DS_FILE_OVERRIDE="$DS1Q_DIR/${ds}_q1.jsonl" \
            FI_PERQ=1 FI_PERQ_MIN=0 FI_PERQ_MAX=0 FI_PERQ_N="$FI_N" FI_PERQ_GAP="$FI_GAP" \
            FI_TAG="$tag" RESTART_PER_REP=1 REPS="$REPS" TIMEOUT="$TIMEOUT" \
                bash "$SCRIPTS_DIR/run_fi_qwen.sh" "$ds" "$t" "$dly" >> "$LOG" 2>&1 ;;
    esac
    rc=$?
    te=$(date +%s)
    kill "$SYNC_PID" 2>/dev/null; wait "$SYNC_PID" 2>/dev/null; SYNC_PID=""
    scrivi_stato FATTA "$camp" "$ds" "$t" "$dly"

    n1=$(iommu_count); r1=$(rcu_count)
    ok=$(grep -c '^REP_END' "$camp/logs/eventi.log" 2>/dev/null || true)
    ko=$(grep -cE '^REP_(FAIL|CRASH)' "$camp/logs/eventi.log" 2>/dev/null || true)
    inj=$(grep -c 'Injecting' "$camp/logs/dmesg_injector.log" 2>/dev/null || true)
    line="$ds $t ritardo=${dly}s rc=$rc rip_ok=${ok:-0} rip_fail=${ko:-0} iniezioni=${inj:-0} errori_gpu=+$((n1 - n0)) rcu_stall=+$((r1 - r0)) durata=$((te - ts))s"
    say "FINE   $line"
    echo "$line" >> "$STATUS"
    if [ "$rc" -ne 0 ]; then
        say "ATTENZIONE: run_fi_qwen.sh e' uscito con rc=$rc (controlli iniziali falliti?). CATENA FERMATA: vedi $LOG."
        echo "FERMATA rc=$rc dopo $ds $t ${dly}s" >> "$STATUS"; return 3
    fi
    if [ "$FERMA_SU_ERRORI_GPU" = "1" ] && [ "$((n1 - n0))" -gt 0 ]; then
        say "ATTENZIONE: nuovi errori GPU/driver nel dmesg. CATENA FERMATA (come le catene q1)."
        echo "BLOCCATA dopo $ds $t ${dly}s" >> "$STATUS"; return 3
    fi
    return 0
}


# Startup

say "CATENA LUNGA INIZIO ($MODELLO): blocco=${BLOCCO:-libero} target=[$TARGETS] ritardi=[$DELAYS] dataset=[$DATASETS] rip=$REPS tag=$TAG controlli=${CTRL_TAG:-no} chiudi_dopo_crash=$CHIUDI_DOPO_CRASH dry=$DRY_RUN"
say "boot $(boot_id); panic=$(cat /proc/sys/kernel/panic) panic_on_oops=$(cat /proc/sys/kernel/panic_on_oops) panic_on_rcu_stall=$(cat /proc/sys/kernel/panic_on_rcu_stall 2>/dev/null) rcu_stall_timeout=$(cat /sys/module/rcupdate/parameters/rcu_cpu_stall_timeout 2>/dev/null)"
mountpoint -q "$PSTORE_DIR" && say "pstore montato: $(sudo -n ls "$PSTORE_DIR" 2>/dev/null | tr '\n' ' ')" \
                             || say "ATTENZIONE: $PSTORE_DIR non montato: i log del panic verranno solo da journal/cartelle extra."
[ -d /var/log/journal ] || say "ATTENZIONE: /var/log/journal assente: journal del boot precedente probabilmente non disponibile."

recupero
[ "$DRY_RUN" = "1" ] || { echo "# catena lunga avviata $(date '+%F %T') blocco=${BLOCCO:-libero} ritardi=[$DELAYS]" >> "$STATUS"; rm -f "$STOP_FILE"; }

if [ -n "$CTRL_TAG" ]; then
    for ds in $DATASETS; do esegui "$ds" none 0 "$CTRL_TAG" || exit 3; done
fi
for dly in $DELAYS; do
    for ds in $DATASETS; do
        for t in $TARGETS; do
            esegui "$ds" "$t" "$dly" "$TAG" || exit 3
        done
    done
done
if [ -n "$CTRL_TAG" ]; then
    for ds in $DATASETS; do esegui "$ds" none 0 "${CTRL_TAG}post" || exit 3; done
fi
say "CATENA LUNGA FINITA ($MODELLO)"
[ "$DRY_RUN" = "1" ] || echo "# catena lunga finita $(date '+%F %T')" >> "$STATUS"
