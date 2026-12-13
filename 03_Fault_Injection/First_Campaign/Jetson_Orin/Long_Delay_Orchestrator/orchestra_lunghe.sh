#!/bin/bash
# Long-delay FI orchestrator for Jetson AGX Orin.
# Runs as a systemd service with post-reboot recovery.
# Collects crash evidence and resumes unfinished campaigns.
# Monitors progress and GPU errors.
# See README.md and orchestra.conf for configuration.
#
# Commands:
#   avvia [plan] [-y]   Start or resume the campaign plan.
#   ferma               Stop after the current campaign.
#   ferma subito        Stop immediately.
#   stato               Show campaign status.
#   piano [plan]        Show planned campaigns.
#   segui               Follow the execution log.
#   disinstalla         Remove the systemd service.
#
# Service installation and removal require root.
# Use esegui only through systemd.


















set -uo pipefail

ORCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$ORCH_DIR/$(basename "${BASH_SOURCE[0]}")"
CONF="${ORCH_CONF:-$ORCH_DIR/orchestra.conf}"
# shellcheck source=/dev/null
[ -f "$CONF" ] && source "$CONF"

: "${UTENTE:=orinagx}"
: "${HOME_UTENTE:=$(getent passwd "$UTENTE" | cut -d: -f6)}"
: "${FI_BASE:=$HOME_UTENTE/maraia/fault_injection}"
: "${UNITA:=fi-lunghe-maraia}"
: "${PIANO_DEFAULT:=$ORCH_DIR/piano.txt}"
: "${CATENA_ENV:=}"
: "${INJECTOR_VERSIONE:=22.0}"
: "${INJECTOR_KO:=$HOME_UTENTE/dsn_nike/injector_v22/injector.ko}"
: "${RIPRISTINA_KERNEL:=0}"
: "${ATTESA_DOPO_BOOT_S:=120}"
: "${SOGLIA_BLOCCO_S:=1500}"
: "${INTERVALLO_CONTROLLO_S:=30}"
: "${RIAVVIA_SU_BLOCCO:=1}"
: "${RIAVVIA_SU_ERRORI_GPU:=1}"
: "${MAX_RIAVVII_SENZA_PROGRESSI:=3}"
: "${MAX_RIAVVII_TOTALI:=400}"
: "${SCALDA_CACHE:=1}"
: "${ATTESA_BOARD_LIBERA_S:=1800}"
: "${FERMA_ALLE:=}"
: "${POWER_MODE_ATTESO:=MAXN}"
: "${MIN_LIBERO_MB:=2000}"
: "${ESCLUDI_UTENTI_GPU:=gdm}"
: "${SERVIZI_CONCORRENTI:=edgeai-doe fi-timing-orin fi-protocollo-orin}"
: "${SYNC_ORCH_S:=2}"
# Percorsi e comandi di sistema: si cambiano solo nelle prove (ORCH_TEST=1).
: "${BOOT_ID_FILE:=/proc/sys/kernel/random/boot_id}"
: "${PSTORE_DIRS:=/sys/fs/pstore /var/lib/systemd/pstore}"
: "${FI_DEBUGFS:=/sys/kernel/debug/orin_fault_injector}"
: "${MODULES_FILE:=/proc/modules}"
: "${GPU_NODO:=/dev/nvgpu/igpu0/ctrl}"
: "${SYSRQ_TRIGGER:=/proc/sysrq-trigger}"
: "${FLIGHTREC_LOG:=/var/log/bob-flightrec/flightrec.log}"
: "${UNITA_DIR:=/etc/systemd/system}"
: "${SYSTEMCTL:=systemctl}"
: "${JOURNALCTL:=journalctl}"
: "${NVPMODEL:=nvpmodel}"
: "${RMMOD:=rmmod}"
: "${INSMOD:=insmod}"
: "${ORCH_TEST:=0}"

ATTIVO="$ORCH_DIR/ATTIVO"
DIR_STATO="$ORCH_DIR/stato"
STATO="$DIR_STATO/orchestratore.stato"
PSTORE_RACCOLTI="$DIR_STATO/pstore_raccolti.sha256"
LOG_ORCH="$ORCH_DIR/orchestratore.log"
RIAVVII_TSV="$ORCH_DIR/riavvii.tsv"
BLOCCHI_TSV="$ORCH_DIR/blocchi.tsv"
DIR_RIAVVII="$ORCH_DIR/riavvii"
STOP_FILE="$HOME_UTENTE/STOP_CATENA"
# Variabili di catena_lunga.sh che si possono dare nel piano o in CATENA_ENV.
VAR_CATENA_OK="DATASETS REPS TIMEOUT TAG TARGETS FI_N FI_GAP SKIPS CHIUDI_DOPO_CRASH FERMA_SU_ERRORI_GPU CARICA_INJECTOR SYNC_S"

PIANO=""
FATTI=""
FASE=iniziale
CATENA_PID=""
CATENA_PGID=""
CATENA_MODELLO=""
SYNC_PID=""
ESITO=""

# ------------------------------------------------------------
# Utilita'
# ------------------------------------------------------------
log() {
    local l
    l="$(date '+%F %T') $*"
    echo "$l" >> "$LOG_ORCH" 2>/dev/null
    if [ -t 1 ]; then echo "$l"; fi
}
die() { echo "ERRORE: $*" >&2; exit 1; }
boot_id() { cat "$BOOT_ID_FILE" 2>/dev/null; }
uptime_s() { cut -d. -f1 /proc/uptime; }

richiedi_root() {
    [ "$ORCH_TEST" = "1" ] && return 0
    [ "$(id -u)" = "0" ] || die "serve sudo: sudo bash $SCRIPT $*"
}

# Stato dell'orchestratore: righe CHIAVE=valore, scritte in modo atomico e su disco.
kv_get() { sed -n "s/^$1=//p" "$STATO" 2>/dev/null | tail -n 1; }
kv_set() {   # kv_set CHIAVE valore [CHIAVE valore ...]
    local tmp="$STATO.tmp" k v
    mkdir -p "$DIR_STATO"
    if [ -f "$STATO" ]; then cp "$STATO" "$tmp"; else : > "$tmp"; fi
    while [ $# -ge 2 ]; do
        k="$1"; v="$2"; shift 2
        grep -v "^$k=" "$tmp" > "$tmp.2"; echo "$k=$v" >> "$tmp.2"; mv -f "$tmp.2" "$tmp"
    done
    grep -v '^AGGIORNATO=' "$tmp" > "$tmp.2"; echo "AGGIORNATO=$(date '+%F %T')" >> "$tmp.2"
    mv -f "$tmp.2" "$STATO"; rm -f "$tmp"
    sync "$STATO" 2>/dev/null || true
}

# Stato di catena_lunga.sh per un modello (file ~/catena_lunga_<modello>.stato).
catena_get() { sed -n "s/^$2=//p" "$HOME_UTENTE/catena_lunga_$1.stato" 2>/dev/null | head -n 1; }

# Processi: solo /proc/<pid>/{stat,status,comm,wchan,stack} (mai ps/pgrep -f: se un
# processo e' bloccato nel driver con mmap_lock, leggere la sua cmdline si blocca).
stato_proc() {
    local l
    { read -r l < "/proc/$1/stat"; } 2>/dev/null || return 0
    l="${l##*) }"
    echo "${l%% *}"
}
vivo() { local s; s=$(stato_proc "$1"); [ -n "$s" ] && [ "$s" != "Z" ] && [ "$s" != "X" ]; }
pids_gruppo() {   # pid dei processi con process group $1
    local g="$1" f l pg
    for f in /proc/[0-9]*/stat; do
        { read -r l < "$f"; } 2>/dev/null || continue
        l="${l##*) }"
        read -r _ _ pg _ <<< "$l"
        if [ "$pg" = "$g" ]; then f="${f#/proc/}"; echo "${f%/stat}"; fi
    done
}
descrivi_pid() { printf '%s(%s,%s,%s) ' "$1" "$(cat "/proc/$1/comm" 2>/dev/null)" "$(stato_proc "$1")" "$(cat "/proc/$1/wchan" 2>/dev/null)"; }
pid_per_comm() {   # pid dei processi con quel nome (da /proc/<pid>/comm)
    local f c
    for f in /proc/[0-9]*/comm; do
        { read -r c < "$f"; } 2>/dev/null || continue
        if [ "$c" = "$1" ]; then f="${f#/proc/}"; echo "${f%/comm}"; fi
    done
}
conta() { local n; n=$(grep -c -- "$1" "$2" 2>/dev/null); echo "${n:-0}"; }   # conta regex file

# Esegue un comando ma non lo aspetta oltre la scadenza (un processo in stato D
# non muore nemmeno con KILL: viene lasciato li' e si va avanti).
con_scadenza() {   # con_scadenza secondi comando [argomenti]
    local s="$1" p i=0
    shift
    "$@" &
    p=$!
    while vivo "$p"; do
        if [ "$i" -ge "$s" ]; then
            kill -KILL "$p" 2>/dev/null
            log "ATTENZIONE: '$*' non terminato entro ${s} s: lo abbandono"
            return 124
        fi
        sleep 1; i=$((i + 1))
    done
    wait "$p"
}

sistema_proprieta() {   # i file creati da root tornano dell'utente
    [ "$ORCH_TEST" = "1" ] && return 0
    [ "$(id -u)" = "0" ] || return 0
    local p
    for p in $(modelli_piano | sed "s#^#$FI_BASE/#") "$HOME_UTENTE"/catena_lunga* "$HOME_UTENTE/.nv" "$ORCH_DIR"; do
        [ -e "$p" ] && chown -R --from=root:root "$UTENTE:$UTENTE" "$p" 2>/dev/null
    done
    return 0
}

avvia_sync() {
    ( trap 'exit 0' TERM; while sleep "$SYNC_ORCH_S"; do sync -f "$FI_BASE" 2>/dev/null; done ) &
    SYNC_PID=$!
}
ferma_sync() {
    if [ -n "$SYNC_PID" ]; then kill "$SYNC_PID" 2>/dev/null; SYNC_PID=""; fi
    return 0
}

# ------------------------------------------------------------
# Piano
# ------------------------------------------------------------
righe_piano() { sed -e 's/#.*//' -e 's/[[:space:]]\+/ /g' -e 's/^ //' -e 's/ $//' "$PIANO" 2>/dev/null | grep -v '^$'; }
modelli_piano() { [ -f "$PIANO" ] && righe_piano | cut -d' ' -f1 | sort -u; }
imposta_fatti() { FATTI="$DIR_STATO/fatti_$(basename "$PIANO" .txt).tsv"; }
fatto() { [ -f "$FATTI" ] && cut -f2- "$FATTI" | grep -Fxq -- "$1"; }
segna_fatto() { printf '%s\t%s\n' "$(date '+%F %T')" "$1" >> "$FATTI"; sync "$FATTI" 2>/dev/null || true; }
ritardi_piano() { righe_piano | awk '$2 != "ctrl" { n = split($3, a, ","); for (i = 1; i <= n; i++) print a[i] "s" }' | sort -un; }

assegnazione_ok() {   # NOME=valore, NOME fra VAR_CATENA_OK, valore senza spazi (liste con le virgole)
    local n="${1%%=*}" v="${1#*=}"
    [ "$n" != "$1" ] || return 1
    case " $VAR_CATENA_OK " in *" $n "*) ;; *) return 1 ;; esac
    [[ "$v" =~ ^[A-Za-z0-9_.,-]*$ ]]
}

valida_piano() {   # stampa gli errori; 0 se il piano e' valido
    local riga n=0 err=0 x parti=()
    [ -f "$PIANO" ] || { echo "manca il piano $PIANO"; return 1; }
    while IFS= read -r riga; do
        n=$((n + 1))
        read -r -a parti <<< "$riga"
        if [ "${#parti[@]}" -lt 3 ]; then echo "passo $n: servono modello, blocco e argomento: '$riga'"; err=1; continue; fi
        [[ "${parti[0]}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "passo $n: nome del modello non valido '${parti[0]}'"; err=1; continue; }
        [ -f "$FI_BASE/${parti[0]}/scripts/catena_lunga.sh" ] || { echo "passo $n: manca $FI_BASE/${parti[0]}/scripts/catena_lunga.sh"; err=1; }
        case "${parti[1]}" in
            ctrl) [[ "${parti[2]}" =~ ^_[A-Za-z0-9_]+$ ]] || { echo "passo $n: tag dei controlli non valido '${parti[2]}' (es. _q1e)"; err=1; } ;;
            load|sync|irq) [[ "${parti[2]}" =~ ^[0-9]+(\.[0-9]+)?(,[0-9]+(\.[0-9]+)?)*$ ]] || { echo "passo $n: ritardi non validi '${parti[2]}' (es. 25,65)"; err=1; } ;;
            *) echo "passo $n: blocco '${parti[1]}' non valido (ctrl, load, sync, irq)"; err=1 ;;
        esac
        for x in "${parti[@]:3}"; do
            assegnazione_ok "$x" || { echo "passo $n: '$x' non ammesso (variabili: $VAR_CATENA_OK; valori senza spazi, liste con virgole)"; err=1; }
        done
    done < <(righe_piano)
    [ "$n" -gt 0 ] || { echo "il piano $PIANO non ha passi"; err=1; }
    x=$(righe_piano | sort | uniq -d | head -n 1)
    [ -z "$x" ] || { echo "passo ripetuto due volte nel piano: '$x'"; err=1; }
    for x in $CATENA_ENV; do
        assegnazione_ok "$x" || { echo "CATENA_ENV: '$x' non ammesso"; err=1; }
    done
    return "$err"
}

# Sotto systemd (root, senza terminale) il vero sudo lascia il comando nel gruppo di processi
# dello script e NON gli inoltra i segnali mandati da quel gruppo: "sudo kill $COLLECTOR_PID"
# nella chiusura di run_fi_qwen.sh non ferma "sudo dmesg -W" e lo script resta bloccato in
# "wait" (successo alla prova del 16/11). Da root sudo non serve: per la catena si mette in
# testa al PATH un sudo che esegue direttamente il comando (exec), in una cartella di root.
prepara_sudo_root() {
    [ "$(id -u)" = "0" ] || return 0
    SUDO_DIR="/run/$UNITA"
    mkdir -p "$SUDO_DIR" && chmod 755 "$SUDO_DIR"
    cat > "$SUDO_DIR/sudo" <<'EOF'
#!/bin/bash
# sudo per la catena lanciata da orchestra_lunghe.sh (gia' root): esegue il comando con exec,
# cosi' il pid resta quello del comando e "sudo kill <pid>" lo raggiunge davvero.
[ "$(id -u)" = "0" ] || exec /usr/bin/sudo "$@"
while [ $# -gt 0 ]; do
    case "$1" in
        -v|-k|-K) exit 0 ;;
        -u|-g|-p|-C|-h|-r|-t|-U|-D) shift 2 ;;
        --) shift; break ;;
        -*) shift ;;
        *) break ;;
    esac
done
[ $# -eq 0 ] && exit 0
exec "$@"
EOF
    chmod 755 "$SUDO_DIR/sudo"
    PATH="$SUDO_DIR:$PATH"
}

# Ambiente pulito per catena_lunga.sh: solo HOME, PATH, lingua e le variabili della catena.
ambiente_catena() {   # riempie l'array AMB; argomenti: assegnazioni NOME=valore (virgole -> spazi)
    local x
    AMB=(HOME="$HOME_UTENTE" USER="$(id -un)" LOGNAME="$(id -un)" PATH="$PATH" LANG=C.UTF-8)
    for x in $CATENA_ENV "$@"; do AMB+=("${x%%=*}=$(printf '%s' "${x#*=}" | tr ',' ' ')"); done
}

# ------------------------------------------------------------
# Controlli sulla board
# ------------------------------------------------------------
servizi_attivi() {   # anche quelli abilitati: ripartirebbero al prossimo avvio
    local s
    for s in $SERVIZI_CONCORRENTI; do
        if $SYSTEMCTL is-active --quiet "$s" 2>/dev/null; then printf 'servizio %s attivo; ' "$s"
        elif $SYSTEMCTL is-enabled --quiet "$s" 2>/dev/null; then printf 'servizio %s abilitato; ' "$s"; fi
    done
}
gpu_occupata() {   # processi (non esclusi) con nodi /dev/nvgpu aperti
    local d pid uid k v esclusi="" u
    for u in $ESCLUDI_UTENTI_GPU; do esclusi="$esclusi $(id -u "$u" 2>/dev/null)"; done
    find /proc/[0-9]*/fd -maxdepth 1 -lname '/dev/nvgpu/*' -printf '%h\n' 2>/dev/null | sort -u | while read -r d; do
        pid="${d#/proc/}"; pid="${pid%/fd}"
        [ "$pid" = "$$" ] && continue
        uid=""
        while read -r k v _; do if [ "$k" = "Uid:" ]; then uid="$v"; break; fi; done < "/proc/$pid/status" 2>/dev/null
        case " $esclusi " in *" $uid "*) continue ;; esac
        printf 'pid %s (%s, uid %s) ha la GPU aperta; ' "$pid" "$(cat "/proc/$pid/comm" 2>/dev/null)" "$uid"
    done
}
attendi_board_libera() {   # 0 libera, 1 occupata oltre ATTESA_BOARD_LIBERA_S, 2 STOP richiesto
    local t0 occ detto=""
    t0=$(date +%s)
    while :; do
        occ="$(servizi_attivi)$(gpu_occupata)"
        [ -z "$occ" ] && return 0
        [ -e "$STOP_FILE" ] && return 2
        if [ "$(( $(date +%s) - t0 ))" -ge "$ATTESA_BOARD_LIBERA_S" ]; then log "board ancora occupata: $occ"; return 1; fi
        [ "$occ" = "$detto" ] || { log "board occupata, attendo (max ${ATTESA_BOARD_LIBERA_S} s): $occ"; detto="$occ"; }
        sleep 60 & wait $!
    done
}
scadenza_passata() {
    local t
    [ -n "$FERMA_ALLE" ] || return 1
    t=$(date -d "$FERMA_ALLE" +%s 2>/dev/null) || return 1
    [ "$(date +%s)" -ge "$t" ]
}
controlla_scadenza() {
    if scadenza_passata && [ ! -e "$STOP_FILE" ]; then
        touch "$STOP_FILE"
        [ "$ORCH_TEST" = "1" ] || chown "$UTENTE:$UTENTE" "$STOP_FILE" 2>/dev/null
        log "FERMA_ALLE=$FERMA_ALLE raggiunto: creato $STOP_FILE (la catena si ferma a fine campagna)"
    fi
}
parametri_kernel() {
    printf 'panic=%s panic_on_oops=%s panic_on_rcu_stall=%s rcu_cpu_stall_timeout=%s' \
        "$(cat /proc/sys/kernel/panic 2>/dev/null)" "$(cat /proc/sys/kernel/panic_on_oops 2>/dev/null)" \
        "$(cat /proc/sys/kernel/panic_on_rcu_stall 2>/dev/null)" "$(cat /sys/module/rcupdate/parameters/rcu_cpu_stall_timeout 2>/dev/null)"
}
attendi_assestamento() {
    if [ "$(uptime_s)" -lt "$ATTESA_DOPO_BOOT_S" ]; then
        log "board avviata da $(uptime_s) s: attendo che l'uptime arrivi a ${ATTESA_DOPO_BOOT_S} s"
        while [ "$(uptime_s)" -lt "$ATTESA_DOPO_BOOT_S" ]; do sleep 5 & wait $!; done
    fi
}
controlli_boot() {
    local p pm libero
    p=$(cat /proc/sys/kernel/panic 2>/dev/null || echo 0)
    log "kernel: $(parametri_kernel)"
    [ "${p:-0}" -gt 0 ] 2>/dev/null || termina ERRORE "kernel.panic=$p: dopo un panic la board non si riavvierebbe (impostazione della tutor)"
    if [ -n "$POWER_MODE_ATTESO" ]; then
        pm=$($NVPMODEL -q 2>/dev/null | head -n 1)
        [ "$pm" = "NV Power Mode: $POWER_MODE_ATTESO" ] || termina ERRORE "power mode '$pm' diverso da $POWER_MODE_ATTESO"
    fi
    libero=$(df -Pm "$FI_BASE" | awk 'NR == 2 { print $4 }')
    [ "${libero:-0}" -ge "$MIN_LIBERO_MB" ] || termina ERRORE "spazio libero ${libero} MB < ${MIN_LIBERO_MB} MB"
    mountpoint -q /sys/fs/pstore 2>/dev/null || log "ATTENZIONE: /sys/fs/pstore non montato: i log del panic verranno solo dal journal"
    controlla_parametri_kernel
}

# I parametri di panico impostati a mano con sysctl NON sopravvivono al riavvio (prova del
# 16/11: panic_on_rcu_stall 1 prima del panic, 0 dopo). Quelli letti all'avvia sono il
# riferimento: se dopo un riavvio sono diversi, ci si ferma (RIPRISTINA_KERNEL=0) oppure
# si reimpostano gli stessi valori (RIPRISTINA_KERNEL=1).
ripristina_kernel() {   # ripristina_kernel "panic=10 panic_on_oops=1 ..."
    local x k v
    for x in $1; do
        k="${x%%=*}"; v="${x#*=}"
        [[ "$v" =~ ^[0-9]+$ ]] || continue
        case "$k" in
            panic|panic_on_oops|panic_on_rcu_stall) echo "$v" > "/proc/sys/kernel/$k" ;;
            rcu_cpu_stall_timeout) echo "$v" > /sys/module/rcupdate/parameters/rcu_cpu_stall_timeout ;;
        esac
    done
}
controlla_parametri_kernel() {
    local atteso ora
    atteso=$(kv_get KERNEL_ATTESO); ora=$(parametri_kernel)
    [ -z "$atteso" ] || [ "$atteso" = "$ora" ] && return 0
    if [ "$RIPRISTINA_KERNEL" = "1" ]; then
        ripristina_kernel "$atteso" 2>> "$LOG_ORCH"
        if [ "$(parametri_kernel)" = "$atteso" ]; then
            log "parametri del kernel ripristinati come all'avvia: [$ora] -> [$atteso] (RIPRISTINA_KERNEL=1)"
            return 0
        fi
        termina ERRORE "non riesco a ripristinare i parametri del kernel: atteso [$atteso], ora [$(parametri_kernel)]"
    fi
    termina ERRORE "parametri del kernel diversi da quelli dell'avvia: atteso [$atteso], ora [$ora]. Le impostazioni fatte con sysctl non sopravvivono al riavvio: vanno rese persistenti, oppure RIPRISTINA_KERNEL=1 in orchestra.conf"
}

# run_fi_qwen.sh legge le stats dell'injector anche nei controlli senza guasto: come nel
# lavoro a mano, l'injector v22.0 deve essere caricato (e disabilitato) prima di ogni passo.
assicura_injector() {
    local st
    if ! injector_caricato; then
        [ -f "$INJECTOR_KO" ] || termina ERRORE "injector non caricato e $INJECTOR_KO non trovato"
        $INSMOD "$INJECTOR_KO" >> "$LOG_ORCH" 2>&1 || termina ERRORE "insmod $INJECTOR_KO non riuscito"
        log "injector caricato ($INJECTOR_KO)"
    fi
    st=$(injector_stats)
    case "$st" in *"Injector v${INJECTOR_VERSIONE} ==="*) ;; *) termina ERRORE "l'injector caricato non e' la v$INJECTOR_VERSIONE: $(printf '%s\n' "$st" | head -n 1)" ;; esac
    case "$st" in *"Enabled: no"*) ;; *) termina ERRORE "l'injector risulta abilitato prima del passo: qualcuno lo sta usando?" ;; esac
}
injector_stats() { timeout 15 cat "$FI_DEBUGFS/stats" 2>/dev/null; }
injector_caricato() { grep -q '^injector ' "$MODULES_FILE" 2>/dev/null; }

# Riscalda la page cache del modello (dopo un riavvio il primo caricamento
# dal disco e' piu' lento e falserebbe la fase "carica").
scalda_cache() {
    [ "$SCALDA_CACHE" = "1" ] || return 0
    local m="$1" mf f t0
    mf=$(env -i HOME="$HOME_UTENTE" PATH="$PATH" bash -c 'source "$1/fi_common.sh" >/dev/null 2>&1; printf "%s" "${MODEL_FILE:-}"' _ "$FI_BASE/$m/scripts")
    if [ -z "$mf" ] || [ ! -f "$mf" ]; then log "ATTENZIONE: file del modello non trovato ('$mf'): page cache non riscaldata"; return 0; fi
    t0=$(date +%s)
    for f in "$(dirname "$mf")"/*.gguf; do cat "$f" > /dev/null 2>&1; done
    log "page cache del modello ($(basename "$(dirname "$mf")")) letta in $(( $(date +%s) - t0 )) s"
}

# ------------------------------------------------------------
# Progresso (per riconoscere i riavvii in serie senza risultati)
# ------------------------------------------------------------
progresso() {   # righe REP_END/REP_FAIL/REP_CRASH + campagne chiuse, su tutti i modelli del piano
    local m n=0 c
    for m in $(modelli_piano); do
        c=$(cat "$FI_BASE/$m"/inj_orin/*/*/*/t*rep/logs/eventi.log 2>/dev/null | grep -cE '^REP_(END|FAIL|CRASH)')
        n=$((n + ${c:-0}))
        c=$(ls "$FI_BASE/$m"/inj_orin/*/*/*/t*rep/CAMPAGNA_CHIUSA 2>/dev/null | wc -l)
        n=$((n + ${c:-0}))
    done
    echo "$n"
}
progresso_recente() {   # 0 se dopo l'istante $1 (epoch) la catena ha scritto qualcosa
    local s="$1" m="$CATENA_MODELLO" t
    t=$(stat -c %Y "$HOME_UTENTE/catena_lunga_${m}.log" 2>/dev/null || echo 0)
    [ "$t" -gt "$s" ] && return 0
    # dmesg_injector.log escluso: gli avvisi del kernel continuano anche con la catena ferma
    [ -n "$(find "$FI_BASE/$m/inj_orin" -type f ! -name dmesg_injector.log -newermt "@$s" -print -quit 2>/dev/null)" ]
}

# ------------------------------------------------------------
# Raccolta dei log
# ------------------------------------------------------------
copia_inferenza() {   # copia_inferenza cartella_campagna destinazione
    local camp="$1" d="$2" f k t
    [ -d "$camp" ] || return 0
    mkdir -p "$d"
    echo "$camp" > "$d/CAMPAGNA.txt"
    cp -p "$camp/logs/eventi.log" "$d/" 2>/dev/null
    tail -n 400 "$camp/logs/dmesg_injector.log" > "$d/dmesg_injector_ultime400.txt" 2>/dev/null
    f=$(ls -t "$camp"/results/llama_server_*.log 2>/dev/null | head -n 1)
    [ -n "$f" ] && cp -p "$f" "$d/"
    f=$(ls -t "$camp"/logs/console_s*.log 2>/dev/null | head -n 1)
    [ -n "$f" ] && tail -n 400 "$f" > "$d/$(basename "$f" .log)_ultime400.txt"
    for f in $(ls -t "$camp"/logs/stats_per_rep/* 2>/dev/null | head -n 3); do cp -p "$f" "$d/"; done
    # cartella dell'output del client della ripetizione in corso (ultimo SERVER_START)
    read -r t k < <(awk '/^SERVER_START/ { t = $3; k = $4 } END { print t, k }' "$camp/logs/eventi.log" 2>/dev/null)
    if [ -n "${k:-}" ] && [ -d "$camp/results/temp_${t//./_}/rep_$k" ]; then cp -rp "$camp/results/temp_${t//./_}/rep_$k" "$d/"; fi
    return 0
}

salva_journal() {   # salva_journal boot_id file
    $JOURNALCTL -k -b "${1//-/}" -o short-iso-precise --no-pager 2>&1 | tail -n 4000 > "$2"
}

# Dopo un riavvio: pstore nuovi, journal del boot precedente, flight recorder,
# log dell'inferenza della campagna che era in corso, classificazione.
# Imposta CLASSE, MOTIVO_PANIC, RESET_REASON, CAMP_REL.
raccogli_dopo_riavvio() {   # cartella boot_precedente tipo
    local d="$1" oldb="$2" tipo="$3" cur f h ln m camp="" nuovi=0 fonti=()
    cur=$(boot_id)
    CLASSE=""; MOTIVO_PANIC=""; RESET_REASON="n.d."; CAMP_REL="-"
    mkdir -p "$d/pstore"
    touch "$PSTORE_RACCOLTI"
    # 1. pstore: /sys/fs/pstore e archivio di systemd-pstore (bob-pstore-archive); solo file mai visti
    while IFS= read -r f; do
        h=$(sha256sum "$f" 2>/dev/null | cut -d' ' -f1)
        [ -n "$h" ] || continue
        grep -qx "$h" "$PSTORE_RACCOLTI" && continue
        cp -p "$f" "$d/pstore/$(printf '%s' "${f#/}" | tr '/' '_')" && { echo "$h" >> "$PSTORE_RACCOLTI"; nuovi=$((nuovi + 1)); }
    done < <(find $PSTORE_DIRS -type f 2>/dev/null | sort)
    # 2. journal del kernel del boot precedente (il journal sull'Orin e' persistente)
    con_scadenza 120 salva_journal "$oldb" "$d/journal_kernel_boot_prec.txt"
    # 3. flight recorder (temperature/potenze 1 Hz) prima del riavvio, e reset_reason del nuovo boot
    if [ -r "$FLIGHTREC_LOG" ]; then
        ln=$(grep -n -F "boot_id=$cur" "$FLIGHTREC_LOG" | head -n 1 | cut -d: -f1)
        if [ -n "$ln" ]; then
            head -n "$((ln - 1))" "$FLIGHTREC_LOG" | tail -n 900 > "$d/flightrec_prima_del_riavvio.txt"
            RESET_REASON=$(sed -n "${ln}p" "$FLIGHTREC_LOG" | sed -n 's/.*reset_reason=\([^ ]*\).*/\1/p')
        else
            tail -n 900 "$FLIGHTREC_LOG" > "$d/flightrec_ultime900.txt"
        fi
    fi
    # 4. inferenza: campagna che catena_lunga segnava IN_CORSO nel boot precedente
    m=$(kv_get PASSO); m="${m%% *}"
    if [ -n "$m" ]; then
        tail -n 400 "$HOME_UTENTE/catena_lunga_${m}.log" > "$d/catena_lunga_ultime400.txt" 2>/dev/null
        camp=$(catena_get "$m" CAMP)
        if [ "$(catena_get "$m" STATO)" = "IN_CORSO" ] && [ "$(catena_get "$m" BOOT_ID)" = "$oldb" ] && [ -d "$camp" ]; then
            copia_inferenza "$camp" "$d/inferenza"
            CAMP_REL="${camp#"$FI_BASE"/}"
        fi
    fi
    # 5. classificazione (solo fonti del boot precedente)
    for f in "$d"/pstore/* "$d/journal_kernel_boot_prec.txt"; do [ -s "$f" ] && fonti+=("$f"); done
    if [ "${#fonti[@]}" -gt 0 ]; then
        # Nel pstore dell'Orin il motivo e' sulla riga DOPO "Kernel panic - not syncing:"
        # (prova del 16/11: "...not syncing:" e poi "<6>[...] RCU Stall").
        MOTIVO_PANIC=$(awk '/Kernel panic - not syncing:/ && !m {
                s = $0; sub(/.*Kernel panic - not syncing:[ \t]*/, "", s)
                if (s == "" && (getline n) > 0) { sub(/^<[0-9]+>\[[ 0-9.]+\][ \t]*/, "", n); s = n }
                print "Kernel panic - not syncing: " s; m = 1 }' "${fonti[@]}" | head -n 1 | tr -d '\r' | tr '\t' ' ' | cut -c1-150)
        if [ -n "$MOTIVO_PANIC" ]; then
            case "$MOTIVO_PANIC" in *"RCU Stall"*) CLASSE=PANIC_RCU_STALL ;; *) CLASSE=PANIC ;; esac
        elif grep -qa 'Kernel panic' "${fonti[@]}"; then CLASSE=PANIC
        elif grep -qaE 'Internal error|Oops|BUG:' "${fonti[@]}"; then CLASSE=OOPS
        fi
        grep -haE 'Kernel panic|Oops|Internal error|BUG:|rcu.*(stall|detected stalls)|Injecting|nvgpu.*(time ?out|timed out)|watchdog|Rebooting|reboot' \
            "${fonti[@]}" 2>/dev/null | head -n 120 > "$d/righe_chiave.txt"
    fi
    if [ -z "$CLASSE" ]; then
        if [ "$tipo" = "pianificato" ]; then CLASSE=PIANIFICATO; else CLASSE=SENZA_TRACCIA; fi
    fi
    {
        echo "tipo di riavvio:   $tipo"
        echo "classe:            $CLASSE"
        echo "motivo del panic:  ${MOTIVO_PANIC:--}"
        echo "motivo pianificato: $( [ "$tipo" = "pianificato" ] && kv_get MOTIVO || echo -)"
        echo "reset_reason:      $RESET_REASON (dal flight recorder)"
        echo "boot precedente:   $oldb"
        echo "boot attuale:      $cur   (uptime $(uptime_s) s)"
        echo "rilevato il:       $(date '+%F %T')"
        echo "passo del piano:   $(kv_get PASSO)"
        echo "campagna in corso: ${camp:-nessuna} ($( [ "$CAMP_REL" = "-" ] && echo 'non in corso nel boot precedente' || echo 'log in inferenza/'))"
        if [ "$CAMP_REL" != "-" ]; then
            echo "ultimo FI_ARMED:   $(grep '^FI_ARMED' "$camp/logs/eventi.log" 2>/dev/null | tail -n 1)"
            echo "ultima iniezione in dmesg_injector.log: $(grep 'Injecting' "$camp/logs/dmesg_injector.log" 2>/dev/null | tail -n 1)"
        fi
        # durante uno stallo le ultime righe del kernel possono non arrivare su disco: il pstore le ha
        echo "ultima iniezione nel pstore: $(cat "$d"/pstore/* 2>/dev/null | grep -a 'Injecting' | tail -n 1)"
        echo "pstore nuovi:      $nuovi file (in pstore/)"
        echo "diagnostica prima del riavvio: $(kv_get CARTELLA_DIAG)"
        echo "kernel ora:        $(parametri_kernel)"
        echo "power mode ora:    $($NVPMODEL -q 2>/dev/null | head -n 1)"
    } > "$d/contesto.txt"
    sync -f "$d" 2>/dev/null || true
}

# Diagnostica di un blocco, prima di intervenire.
diagnostica_live() {   # cartella
    local d="$1" p t camp
    mkdir -p "$d"
    { date '+%F %T'; echo "boot $(boot_id)  uptime $(uptime_s) s"; echo "kernel: $(parametri_kernel)"; } > "$d/contesto.txt"
    for p in $(pids_gruppo "$CATENA_PGID"); do
        {
            echo "=== pid $p  comm $(cat "/proc/$p/comm" 2>/dev/null)  stato $(stato_proc "$p")  wchan $(cat "/proc/$p/wchan" 2>/dev/null)"
            grep -E '^(PPid|Threads|VmRSS|voluntary|nonvoluntary)' "/proc/$p/status" 2>/dev/null
            cat "/proc/$p/stack" 2>/dev/null
            case "$(cat "/proc/$p/comm" 2>/dev/null)" in
                llama-server|python3*)
                    for t in /proc/"$p"/task/*; do
                        echo "  -- thread ${t##*/} $(cat "$t/comm" 2>/dev/null) stato $(stato_proc "$p/task/${t##*/}") wchan $(cat "$t/wchan" 2>/dev/null)"
                        cat "$t/stack" 2>/dev/null | sed 's/^/     /'
                    done ;;
            esac
        } >> "$d/processi.txt"
    done
    echo w > "$SYSRQ_TRIGGER" 2>/dev/null   # elenco dei task bloccati nel log del kernel
    sleep 2
    dmesg --time-format iso 2>&1 | tail -n 1500 > "$d/dmesg_live.txt"
    tail -n 300 "$HOME_UTENTE/catena_lunga_${CATENA_MODELLO}.log" > "$d/catena_lunga_ultime300.txt" 2>/dev/null
    ls -l "$(dirname "$GPU_NODO")" > "$d/nodi_gpu.txt" 2>&1
    camp=$(catena_get "$CATENA_MODELLO" CAMP)
    [ "$(catena_get "$CATENA_MODELLO" STATO)" = "IN_CORSO" ] && copia_inferenza "$camp" "$d/inferenza"
    con_scadenza 15 sh -c "cat '$FI_DEBUGFS/stats' > '$d/injector_stats.txt' 2>&1"
    con_scadenza 30 sync -f "$d"
}

# ------------------------------------------------------------
# Riavvio della board deciso dall'orchestratore
# ------------------------------------------------------------
riavvio() {   # riavvio motivo forzato(0|1) [cartella_diagnostica]
    local mot="$1" forz="$2" cart="${3:-}"
    kv_set STATO RIAVVIO_PIANIFICATO MOTIVO "$mot" CARTELLA_DIAG "$cart"
    log "RIAVVIO $( [ "$forz" = "1" ] && echo FORZATO || echo pulito ) della board: $mot"
    ferma_sync
    [ "$forz" = "1" ] || sistema_proprieta
    con_scadenza 60 sync
    if [ "$forz" = "1" ]; then
        con_scadenza 30 $SYSTEMCTL reboot -ff
    else
        con_scadenza 60 $SYSTEMCTL reboot
        sleep 300 & wait $!
        log "il riavvio pulito non e' avvenuto entro 5 minuti: lo forzo"
        con_scadenza 30 $SYSTEMCTL reboot -ff
    fi
    sleep 30 & wait $!
    log "systemctl non ha riavviato la board: uso sysrq (s, b)"
    echo s > "$SYSRQ_TRIGGER" 2>/dev/null; sleep 5
    echo b > "$SYSRQ_TRIGGER" 2>/dev/null
    sleep 600 & wait $!
    exit 1
}

# Riavvio avvenuto mentre l'orchestratore lavorava: registra e raccoglie.
gestisci_riavvio_precedente() {
    local prev oldb cur tipo n d p pprec k tot mot
    prev=$(kv_get STATO); oldb=$(kv_get BOOT_ID); cur=$(boot_id)
    [ -n "$prev" ] || return 0
    if [ "$oldb" = "$cur" ]; then
        [ "$prev" = "IN_ESECUZIONE" ] && log "ATTENZIONE: l'orchestratore riparte nello stesso boot (era terminato in modo anomalo): la ripetizione in corso potrebbe risultare REP_CRASH per run_fi_qwen.sh"
        return 0
    fi
    case "$prev" in
        RIAVVIO_PIANIFICATO) tipo=pianificato; mot=$(kv_get MOTIVO) ;;
        IN_ESECUZIONE) tipo=non_pianificato; mot="-" ;;
        *) log "boot cambiato dall'ultima volta (stato precedente $prev): nessun riavvio da registrare"; return 0 ;;
    esac
    mkdir -p "$DIR_RIAVVII"
    n=$(( $(find "$DIR_RIAVVII" -mindepth 1 -maxdepth 1 -type d | wc -l) + 1 ))
    d="$DIR_RIAVVII/$(printf '%03d' "$n")_$(date +%Y%m%d_%H%M%S)"
    log "RIAVVIO $tipo rilevato (boot $oldb -> $cur): raccolgo i log in $d"
    raccogli_dopo_riavvio "$d" "$oldb" "$tipo"
    [ -f "$RIAVVII_TSV" ] || printf 'n\trilevato\ttipo\tclasse\tmotivo_pianificato\tmotivo_panic\treset_reason\tmodello\tpasso\tcampagna\tcartella\n' > "$RIAVVII_TSV"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$n" "$(date '+%F %T')" "$tipo" "$CLASSE" "${mot:--}" "${MOTIVO_PANIC:--}" \
        "${RESET_REASON:-n.d.}" "$(kv_get PASSO | cut -d' ' -f1)" "$(kv_get PASSO | cut -d' ' -f2-3)" "$CAMP_REL" "riavvii/$(basename "$d")" >> "$RIAVVII_TSV"
    sync "$RIAVVII_TSV" 2>/dev/null || true
    log "RIAVVIO $tipo: classe=$CLASSE ${MOTIVO_PANIC:+($MOTIVO_PANIC) }reset_reason=$RESET_REASON campagna=$CAMP_REL"
    # Riavvii in serie senza nuove ripetizioni registrate: qualcosa non va, mi fermo.
    p=$(progresso); pprec=$(kv_get PROGRESSO_AL_RIAVVIO); k=$(kv_get RIAVVII_SENZA_PROGRESSO)
    if [ "$p" = "$pprec" ]; then k=$(( ${k:-0} + 1 )); else k=0; fi
    tot=$(( $(kv_get RIAVVII_TOTALI || echo 0) + 1 ))
    kv_set PROGRESSO_AL_RIAVVIO "$p" RIAVVII_SENZA_PROGRESSO "$k" RIAVVII_TOTALI "$tot" ULTIMO_RIAVVIO "$d"
    [ "$k" -lt "$MAX_RIAVVII_SENZA_PROGRESSI" ] || termina ERRORE "$k riavvii di fila senza nuove ripetizioni registrate (MAX_RIAVVII_SENZA_PROGRESSI=$MAX_RIAVVII_SENZA_PROGRESSI)"
    [ "$tot" -lt "$MAX_RIAVVII_TOTALI" ] || termina ERRORE "raggiunti $tot riavvii (MAX_RIAVVII_TOTALI=$MAX_RIAVVII_TOTALI)"
}

# ------------------------------------------------------------
# Arresto della catena, blocchi
# ------------------------------------------------------------
segna_catena_interrotta() {   # interruzione voluta: alla ripresa catena_lunga non deve vederla come crash
    local m="$1" f
    f="$HOME_UTENTE/catena_lunga_$m.stato"
    [ -f "$f" ] && grep -qx 'STATO=IN_CORSO' "$f" && grep -qx "BOOT_ID=$(boot_id)" "$f" || return 0
    sed 's/^STATO=IN_CORSO$/STATO=INTERROTTA_ORCHESTRATORE/' "$f" > "$f.orch" && mv -f "$f.orch" "$f"
    sync "$f" 2>/dev/null || true
    log "stato di catena_lunga ($m) segnato INTERROTTA_ORCHESTRATORE: la ripetizione interrotta si rifa' alla ripresa (non e' un crash)"
}

ferma_catena_pulito() {
    local i rim
    [ -n "$CATENA_PID" ] || return 0
    log "arresto della catena in corso (TERM al gruppo di processi $CATENA_PGID)"
    kill -TERM -- "-$CATENA_PGID" 2>/dev/null
    for i in $(seq 1 48); do
        [ -z "$(pids_gruppo "$CATENA_PGID")" ] && break
        sleep 5
    done
    rim=$(pids_gruppo "$CATENA_PGID")
    if [ -n "$rim" ]; then
        log "ATTENZIONE: processi ancora presenti dopo 4 minuti: $(for i in $rim; do descrivi_pid "$i"; done)"
    else
        wait "$CATENA_PID" 2>/dev/null
    fi
    segna_catena_interrotta "$CATENA_MODELLO"
    CATENA_PID=""
    ferma_sync
}

gestisci_blocco() {
    local ts camp d p pids="" vivi t_kill i
    ts=$(date +%Y%m%d_%H%M%S)
    camp=""
    [ "$(catena_get "$CATENA_MODELLO" STATO)" = "IN_CORSO" ] && camp=$(catena_get "$CATENA_MODELLO" CAMP)
    if [ -n "$camp" ] && [ -d "$camp/logs" ]; then d="$camp/logs/blocco_$ts"; else d="$ORCH_DIR/blocchi/$ts"; fi
    log "BLOCCO: nessuna scrittura nei log della catena da ${SOGLIA_BLOCCO_S} s (campagna: ${camp:-nessuna}). Diagnostica in $d"
    diagnostica_live "$d"
    [ -f "$BLOCCHI_TSV" ] || printf 'rilevato\tesito\tcampagna\tprocessi\tcartella\n' > "$BLOCCHI_TSV"
    if [ "$RIAVVIA_SU_BLOCCO" != "1" ]; then
        log "RIAVVIA_SU_BLOCCO=0: non intervengo (serve un intervento a mano)"
        printf '%s\tsolo_diagnostica\t%s\t-\t%s\n' "$(date '+%F %T')" "${camp:--}" "$d" >> "$BLOCCHI_TSV"
        return 0
    fi
    for p in $(pids_gruppo "$CATENA_PGID"); do
        case "$(cat "/proc/$p/comm" 2>/dev/null)" in llama-server|python3*) pids="$pids $p" ;; esac
    done
    vivi="$pids"
    if [ -n "$pids" ]; then
        log "BLOCCO: termino client e server:$(for p in $pids; do printf ' '; descrivi_pid "$p"; done)"
        t_kill=$(date +%s)
        # shellcheck disable=SC2086
        kill -TERM $pids 2>/dev/null
        sleep 20
        for p in $pids; do vivo "$p" && kill -KILL "$p" 2>/dev/null; done
        for i in $(seq 1 12); do
            sleep 10
            vivi=""; for p in $pids; do vivo "$p" && vivi="$vivi $p"; done
            if [ -z "$vivi" ] && progresso_recente "$t_kill"; then
                log "BLOCCO SBLOCCATO: client/server terminati e la catena e' ripartita (la ripetizione risulta REP_FAIL)"
                printf '%s\tsbloccato\t%s\t%s\t%s\n' "$(date '+%F %T')" "${camp:--}" "${pids# }" "$d" >> "$BLOCCHI_TSV"
                return 0
            fi
        done
    fi
    log "BLOCCO NON RISOLTO (processi non terminabili:${vivi:- nessun client/server da terminare}): riavvio forzato"
    printf '%s\triavvio\t%s\t%s\t%s\n' "$(date '+%F %T')" "${camp:--}" "${vivi# }" "$d" >> "$BLOCCHI_TSV"
    sync "$BLOCCHI_TSV" 2>/dev/null || true
    riavvio blocco_non_terminabile 1 "$d"
}

# Finita catena_lunga.sh, nel suo gruppo possono restare processi orfani: il "sleep 60"
# del suo keepalive di sudo tiene aperto ~/catena_lunga.lock fino a 60 s e la catena
# successiva verrebbe rifiutata ("un'altra catena_lunga e' gia' attiva").
chiudi_residui_catena() {
    local r
    r=$(pids_gruppo "$CATENA_PGID")
    [ -n "$r" ] || return 0
    kill -TERM -- "-$CATENA_PGID" 2>/dev/null
    sleep 2
    r=$(pids_gruppo "$CATENA_PGID")
    [ -z "$r" ] || log "ATTENZIONE: processi rimasti dopo la fine della catena: $(for p in $r; do descrivi_pid "$p"; done)"
    return 0
}
attendi_lock_catena() {   # attende (max 120 s) che nessuna catena_lunga.sh tenga il lock
    ( flock -w 120 9 ) 9>>"$HOME_UTENTE/catena_lunga.lock"
}

# ------------------------------------------------------------
# Un passo del piano = una chiamata a catena_lunga.sh
# Imposta ESITO: ok | stop | bloccata | errore:<messaggio>
# ------------------------------------------------------------
esegui_passo() {
    local key="$1" parti=() m b a status n0 rc nuove t_passo ora ultimo_blocco=0 catena
    read -r -a parti <<< "$key"
    m="${parti[0]}"; b="${parti[1]}"; a="${parti[2]}"
    catena="$FI_BASE/$m/scripts/catena_lunga.sh"
    case "$b" in
        ctrl) ambiente_catena TARGETS=none DELAYS=0 TAG="$a" "${parti[@]:3}" ;;
        *)    ambiente_catena BLOCCO="$b" DELAYS="$a" "${parti[@]:3}" ;;
    esac
    status="$HOME_UTENTE/catena_lunga_${m}.status"
    n0=$( { wc -l < "$status"; } 2>/dev/null || echo 0)
    log "PASSO INIZIO: $key"
    attendi_lock_catena || { ESITO="errore: il lock $HOME_UTENTE/catena_lunga.lock resta occupato (un'altra catena_lunga.sh in esecuzione?)"; return 0; }
    avvia_sync
    t_passo=$(date +%s)
    env -i "${AMB[@]}" setsid bash "$catena" >> "$LOG_ORCH" 2>&1 < /dev/null 8>&- &
    CATENA_PID=$!; CATENA_PGID=$CATENA_PID; CATENA_MODELLO="$m"
    while vivo "$CATENA_PID"; do
        sleep "$INTERVALLO_CONTROLLO_S" & wait $!
        controlla_scadenza
        vivo "$CATENA_PID" || break
        ora=$(date +%s)
        if [ "$((ora - t_passo))" -ge "$SOGLIA_BLOCCO_S" ] && [ "$((ora - ultimo_blocco))" -ge "$SOGLIA_BLOCCO_S" ] \
           && ! progresso_recente "$((ora - SOGLIA_BLOCCO_S))"; then
            gestisci_blocco
            ultimo_blocco=$(date +%s)
        fi
    done
    wait "$CATENA_PID"; rc=$?
    CATENA_PID=""
    ferma_sync
    chiudi_residui_catena
    nuove=$(tail -n +"$((n0 + 1))" "$status" 2>/dev/null)
    if [ "$rc" = "0" ] && printf '%s\n' "$nuove" | grep -q '^# catena lunga finita'; then ESITO=ok
    elif printf '%s\n' "$nuove" | grep -q '^STOP '; then ESITO=stop
    elif printf '%s\n' "$nuove" | grep -q '^BLOCCATA '; then ESITO=bloccata
    else ESITO="errore: catena_lunga.sh uscita con rc=$rc $(printf '%s\n' "$nuove" | grep -E '^FERMATA' | tail -n 1) (vedi $HOME_UTENTE/catena_lunga_${m}.log e $LOG_ORCH)"
    fi
    log "PASSO FINE: $key -> $ESITO (rc=$rc, $(( $(date +%s) - t_passo )) s)"
}

# catena_lunga.sh registra il crash (REP_CRASH, crash_<n>/, CAMPAGNA_CHIUSA) solo quando
# riparte. Se ci si ferma subito dopo un riavvio, la si lancia con STOP_FILE = una
# cartella: "rm -f" non la toglie, quindi fa il recupero e si ferma al primo controllo.
solo_recupero_se_serve() {
    local m dir parti=()
    read -r -a parti <<< "$(kv_get PASSO)"
    m="${parti[0]:-}"
    [ -n "$m" ] || return 0
    [ "$(catena_get "$m" STATO)" = "IN_CORSO" ] || return 0
    [ "$(catena_get "$m" BOOT_ID)" != "$(boot_id)" ] || return 0
    dir="$DIR_STATO/solo_recupero.d"; mkdir -p "$dir"
    log "registro il crash della campagna interrotta dal riavvio (catena_lunga.sh solo per il recupero)"
    echo "# orchestratore $(date '+%F %T'): catena lanciata solo per il recupero dopo il riavvio; la riga STOP seguente e' voluta" >> "$HOME_UTENTE/catena_lunga_${m}.status"
    # stesse variabili del passo (es. CHIUDI_DOPO_CRASH), poi quelle per fermarsi subito
    ambiente_catena "${parti[@]:3}" STOP_FILE="$dir" BLOCCO=sync TARGETS=sync DELAYS=25
    attendi_lock_catena || log "ATTENZIONE: lock di catena_lunga occupato: provo comunque"
    con_scadenza 900 env -i "${AMB[@]}" bash "$FI_BASE/$m/scripts/catena_lunga.sh" >> "$LOG_ORCH" 2>&1 < /dev/null 8>&-
}

pulizia() {
    local st
    ferma_sync
    if injector_caricato; then
        st=$(injector_stats)
        case "$st" in
            *"Injector v${INJECTOR_VERSIONE} ==="*)
                echo "0 0" > "$FI_DEBUGFS/config" 2>/dev/null
                if $RMMOD injector >> "$LOG_ORCH" 2>&1; then log "injector v$INJECTOR_VERSIONE disattivato e scaricato"
                else log "ATTENZIONE: rmmod injector non riuscito (modulo in uso?)"; fi ;;
            *) log "injector caricato ma non e' la v$INJECTOR_VERSIONE (o stats illeggibili): non lo tocco" ;;
        esac
    fi
    sistema_proprieta
}

termina() {   # termina STATO motivo
    local st="$1" mot="$2"
    trap '' TERM INT
    FASE=fine
    if [ -n "$CATENA_PID" ] && vivo "$CATENA_PID"; then ferma_catena_pulito; fi
    solo_recupero_se_serve
    pulizia
    rm -f "$ATTIVO"
    kv_set STATO "$st" MOTIVO "$mot" BOOT_ID "$(boot_id)"
    log "=== FINE orchestratore: $st - $mot"
    con_scadenza 30 $SYSTEMCTL disable "$UNITA" > /dev/null 2>&1
    sistema_proprieta
    exit 0
}

su_term() {
    trap '' TERM INT
    if [ "$FASE" = "iniziale" ] || [ "$(kv_get STATO)" = "RIAVVIO_PIANIFICATO" ]; then exit 0; fi
    log "segnale di arresto ricevuto"
    ferma_catena_pulito
    if [ -e "$ATTIVO" ]; then
        rm -f "$ATTIVO"
        termina SOSPESO "arresto della board o del servizio non chiesto con 'ferma': per riprendere sudo bash $SCRIPT avvia"
    fi
    termina FERMATO "ferma subito"
}

# ------------------------------------------------------------
# Comando: esegui (lo lancia systemd)
# ------------------------------------------------------------
cmd_esegui() {
    local key err passi=()
    richiedi_root esegui
    mkdir -p "$DIR_STATO" "$DIR_RIAVVII"
    exec 8>"$DIR_STATO/esegui.lock"
    flock -n 8 || { log "esegui gia' in esecuzione: esco"; exit 0; }
    [ -e "$ATTIVO" ] || { log "ATTIVO assente: niente da fare"; exit 0; }
    PIANO=$(kv_get PIANO); PIANO="${PIANO:-$PIANO_DEFAULT}"; imposta_fatti
    prepara_sudo_root
    FASE=iniziale
    trap su_term TERM INT
    log "=== orchestratore: avvio (boot $(boot_id), uptime $(uptime_s) s, piano $PIANO)"
    attendi_assestamento
    gestisci_riavvio_precedente
    kv_set STATO IN_ESECUZIONE BOOT_ID "$(boot_id)" MOTIVO "" CARTELLA_DIAG ""
    FASE=lavoro
    err=$(valida_piano) || termina ERRORE "piano non valido: $(echo "$err" | tr '\n' ' ')"
    controlli_boot
    sistema_proprieta
    mapfile -t passi < <(righe_piano)
    for key in "${passi[@]}"; do
        fatto "$key" && continue
        [ -e "$STOP_FILE" ] && termina FERMATO "trovato $STOP_FILE"
        scadenza_passata && termina FERMATO "raggiunto FERMA_ALLE=$FERMA_ALLE"
        attendi_board_libera
        case $? in
            0) ;;
            2) termina FERMATO "trovato $STOP_FILE" ;;
            *) termina OCCUPATA "board usata da altri per piu' di $ATTESA_BOARD_LIBERA_S s" ;;
        esac
        [ -e "$GPU_NODO" ] || riavvio gpu_assente_$(basename "$GPU_NODO") 0
        assicura_injector
        kv_set PASSO "$key"
        scalda_cache "${key%% *}"
        esegui_passo "$key"
        case "$ESITO" in
            ok) segna_fatto "$key" ;;
            stop) termina FERMATO "STOP richiesto ($STOP_FILE)" ;;
            bloccata)
                if [ "$RIAVVIA_SU_ERRORI_GPU" = "1" ]; then riavvio errori_gpu_dopo_campagna 0
                else termina ERRORE "catena fermata per errori GPU (RIAVVIA_SU_ERRORI_GPU=0)"; fi ;;
            *) termina ERRORE "$ESITO" ;;
        esac
        sistema_proprieta
    done
    termina FINITO "piano completato ($PIANO)"
}

# ------------------------------------------------------------
# Comando: avvia
# ------------------------------------------------------------
scrivi_unita() {
    cat > "$UNITA_DIR/$UNITA.service" <<EOF
[Unit]
Description=Orchestratore FI ritardi lunghi su Orin ($ORCH_DIR): riprende le campagne dopo un riavvio
After=network-online.target local-fs.target systemd-pstore.service bob-pstore-archive.service
Wants=network-online.target
ConditionPathExists=$ATTIVO
StartLimitIntervalSec=3600
StartLimitBurst=3

[Service]
Type=simple
WorkingDirectory=$ORCH_DIR
ExecStart=/bin/bash $SCRIPT esegui
KillMode=mixed
TimeoutStopSec=360
Restart=on-failure
RestartSec=60
UMask=0002
StandardOutput=append:$ORCH_DIR/servizio.log
StandardError=append:$ORCH_DIR/servizio.log

[Install]
WantedBy=multi-user.target
EOF
}

riepilogo_piano() {
    local key nf=0 nd=0
    while IFS= read -r key; do
        if fatto "$key"; then echo "  [fatto]   $key"; nf=$((nf + 1)); else echo "  [da fare] $key"; nd=$((nd + 1)); fi
    done < <(righe_piano)
    echo "  passi fatti: $nf, da fare: $nd"
}

cmd_avvia() {
    local conferma=1 piano="" x st occ prev prevb r
    for x in "$@"; do case "$x" in -y) conferma=0 ;; *) piano="$x" ;; esac; done
    richiedi_root avvia
    mkdir -p "$DIR_STATO" "$DIR_RIAVVII"
    if [ -n "$piano" ]; then
        [ -f "$piano" ] || die "piano '$piano' non trovato"
        PIANO="$(cd "$(dirname "$piano")" && pwd)/$(basename "$piano")"
    else
        PIANO=$(kv_get PIANO); PIANO="${PIANO:-$PIANO_DEFAULT}"
    fi
    imposta_fatti
    echo "Piano: $PIANO"
    x=$(valida_piano) || die "piano non valido:"$'\n'"$x"
    if $SYSTEMCTL is-active --quiet "$UNITA" 2>/dev/null; then die "il servizio $UNITA e' gia' attivo (bash $SCRIPT stato)"; fi
    x=$(cat /proc/sys/kernel/panic 2>/dev/null || echo 0)
    [ "${x:-0}" -gt 0 ] 2>/dev/null || die "kernel.panic=$x: dopo un panic la board non si riavvierebbe. Le impostazioni di panico sono della tutor."
    echo "Kernel (letto ora): $(parametri_kernel)"
    st=$(kv_get KERNEL_ATTESO)
    if [ -n "$st" ] && [ "$st" != "$(parametri_kernel)" ]; then
        echo "ATTENZIONE: all'avvia precedente il kernel era [$st]: i parametri sono cambiati (un riavvio li riporta ai valori di boot)."
    fi
    echo "Dopo ogni riavvio i parametri devono restare questi: RIPRISTINA_KERNEL=$RIPRISTINA_KERNEL ($( [ "$RIPRISTINA_KERNEL" = "1" ] && echo 'li reimposto' || echo 'se cambiano mi fermo con ERRORE'))"
    [ -f "$INJECTOR_KO" ] || die "manca l'injector $INJECTOR_KO"
    occ="$(servizi_attivi)$(gpu_occupata)"
    [ -z "$occ" ] || die "board occupata: $occ"
    if injector_caricato; then
        st=$(injector_stats)
        case "$st" in *"Injector v${INJECTOR_VERSIONE} ==="*) ;; *) die "e' caricato un injector diverso dalla v$INJECTOR_VERSIONE: $(printf '%s\n' "$st" | head -n 1)" ;; esac
        case "$st" in *"Enabled: no"*) ;; *) die "l'injector risulta abilitato: qualcuno lo sta usando?" ;; esac
    fi
    if [ -n "$FERMA_ALLE" ]; then
        x=$(date -d "$FERMA_ALLE" +%s 2>/dev/null) || die "FERMA_ALLE='$FERMA_ALLE' non e' una data valida (es. \"2026-11-18 08:00\")"
        [ "$x" -gt "$(date +%s)" ] || die "FERMA_ALLE=$FERMA_ALLE e' gia' passato"
        echo "Fine turno: nessuna nuova campagna dopo $FERMA_ALLE"
    fi
    x=$(df -Pm "$FI_BASE" | awk 'NR == 2 { print $4 }')
    [ "${x:-0}" -ge "$MIN_LIBERO_MB" ] || die "spazio libero ${x} MB < ${MIN_LIBERO_MB} MB"
    if ! ( flock -n 9 ) 9>>"$HOME_UTENTE/catena_lunga.lock"; then die "una catena_lunga.sh e' gia' in esecuzione (lock $HOME_UTENTE/catena_lunga.lock)"; fi
    [ -z "$(pid_per_comm llama-server)" ] || die "c'e' un llama-server in esecuzione (pid $(pid_per_comm llama-server | tr '\n' ' '))"
    mountpoint -q /sys/fs/pstore 2>/dev/null || echo "ATTENZIONE: /sys/fs/pstore non montato: i log del panic verranno solo dal journal"
    echo "Passi del piano:"
    riepilogo_piano
    echo "Parametri: soglia blocco ${SOGLIA_BLOCCO_S} s, riavvio su blocco=$RIAVVIA_SU_BLOCCO, riavvio su errori GPU=$RIAVVIA_SU_ERRORI_GPU, catena: ${CATENA_ENV:-default}"
    if [ "$conferma" = "1" ]; then
        read -r -p "Avvio la campagna autonoma (servizio $UNITA, riavvii automatici)? [s/N] " r
        [[ "$r" =~ ^[sSyY] ]] || die "annullato"
    fi
    rm -f "$STOP_FILE"
    prev=$(kv_get STATO); prevb=$(kv_get BOOT_ID)
    if { [ "$prev" = "IN_ESECUZIONE" ] || [ "$prev" = "RIAVVIO_PIANIFICATO" ]; } && [ "$prevb" != "$(boot_id)" ]; then
        echo "Nota: c'e' un riavvio non ancora registrato (stato $prev): lo registra l'orchestratore appena parte."
        kv_set PIANO "$PIANO"
    else
        # i pstore gia' presenti appartengono al passato: non vanno attribuiti a questa campagna
        find $PSTORE_DIRS -type f -exec sha256sum {} + 2>/dev/null | cut -d' ' -f1 >> "$PSTORE_RACCOLTI"
        kv_set STATO AVVIATO BOOT_ID "$(boot_id)" PIANO "$PIANO" MOTIVO "" CARTELLA_DIAG "" \
               RIAVVII_SENZA_PROGRESSO 0 RIAVVII_TOTALI 0 PROGRESSO_AL_RIAVVIO ""
    fi
    # riferimento per i controlli dopo ogni riavvio
    kv_set KERNEL_ATTESO "$(parametri_kernel)"
    scrivi_unita || die "non riesco a scrivere $UNITA_DIR/$UNITA.service"
    $SYSTEMCTL daemon-reload
    $SYSTEMCTL reset-failed "$UNITA" > /dev/null 2>&1
    touch "$ATTIVO"
    log "avvia: piano $PIANO, kernel $(parametri_kernel)"
    sistema_proprieta
    $SYSTEMCTL enable --now "$UNITA" || die "systemctl enable --now $UNITA non riuscito"
    echo
    echo "Avviato. La campagna gira come servizio $UNITA (anche dopo i riavvii)."
    echo "  stato:           bash $SCRIPT stato"
    echo "  log:             tail -F $LOG_ORCH"
    echo "  fermare:         sudo bash $SCRIPT ferma          (a fine campagna in corso)"
    echo "                   sudo bash $SCRIPT ferma subito   (subito)"
}

# ------------------------------------------------------------
# Comando: ferma
# ------------------------------------------------------------
cmd_ferma() {
    richiedi_root ferma
    if [ "${1:-}" = "subito" ]; then
        rm -f "$ATTIVO"
        if $SYSTEMCTL is-active --quiet "$UNITA" 2>/dev/null; then
            echo "Arresto immediato: interrompo la ripetizione in corso (si rifa' alla ripresa). Puo' richiedere qualche minuto..."
            $SYSTEMCTL stop "$UNITA"
        fi
        $SYSTEMCTL disable "$UNITA" > /dev/null 2>&1
        PIANO=$(kv_get PIANO); PIANO="${PIANO:-$PIANO_DEFAULT}"
        pulizia
        case "$(kv_get STATO)" in FERMATO|FINITO|ERRORE|SOSPESO|OCCUPATA) ;; *) kv_set STATO FERMATO MOTIVO "ferma subito" BOOT_ID "$(boot_id)" ;; esac
        echo "Fermato. Stato: $(kv_get STATO) - $(kv_get MOTIVO)"
        if injector_caricato; then echo "ATTENZIONE: injector ancora caricato"; else echo "injector scaricato"; fi
        if [ -z "$(pid_per_comm llama-server)" ]; then echo "nessun llama-server in esecuzione"; else echo "ATTENZIONE: llama-server ancora in esecuzione"; fi
    else
        if ! $SYSTEMCTL is-active --quiet "$UNITA" 2>/dev/null; then
            echo "Il servizio $UNITA non e' attivo (stato: $(kv_get STATO))."
            if [ -e "$ATTIVO" ]; then rm -f "$ATTIVO"; echo "Tolto $ATTIVO: non ripartira' al prossimo avvio."; fi
            return 0
        fi
        touch "$STOP_FILE"
        [ "$ORCH_TEST" = "1" ] || chown "$UTENTE:$UTENTE" "$STOP_FILE" 2>/dev/null
        echo "Creato $STOP_FILE: la catena si ferma alla fine della campagna in corso;"
        echo "poi l'orchestratore spegne la FI, scarica l'injector e disattiva il servizio."
        echo "Se nel frattempo la board va in panic, al riavvio salva i log, registra il crash e si ferma."
        echo "Per seguire: tail -F $LOG_ORCH"
    fi
}

# ------------------------------------------------------------
# Comandi: stato, piano, segui, disinstalla
# ------------------------------------------------------------
cmd_stato() {
    local m dly c n ok cr fl ch camp
    PIANO=$(kv_get PIANO); PIANO="${PIANO:-$PIANO_DEFAULT}"; imposta_fatti
    echo "== Servizio $UNITA: $($SYSTEMCTL is-active "$UNITA" 2>/dev/null) / $($SYSTEMCTL is-enabled "$UNITA" 2>/dev/null)   ATTIVO: $( [ -e "$ATTIVO" ] && echo si || echo no )"
    echo "== Orchestratore: $(kv_get STATO) $(kv_get MOTIVO)   (aggiornato $(kv_get AGGIORNATO))"
    echo "   passo: $(kv_get PASSO)"
    echo "   riavvii: $(kv_get RIAVVII_TOTALI) totali, $(kv_get RIAVVII_SENZA_PROGRESSO) di fila senza progressi"
    [ -e "$STOP_FILE" ] && echo "   STOP richiesto ($STOP_FILE presente)"
    [ -n "$FERMA_ALLE" ] && echo "   FERMA_ALLE=$FERMA_ALLE"
    echo "== Piano $PIANO"
    riepilogo_piano
    for m in $(modelli_piano); do
        echo "== $m"
        if [ "$(catena_get "$m" STATO)" = "IN_CORSO" ]; then
            camp=$(catena_get "$m" CAMP)
            echo "   in corso: ${camp#"$FI_BASE"/} (dalle $(catena_get "$m" INIZIO_H))"
            echo "   ultimo evento: $(tail -n 1 "$camp/logs/eventi.log" 2>/dev/null | cut -c1-120)"
        fi
        for dly in $(ritardi_piano); do
            n=0; ok=0; cr=0; fl=0; ch=0
            for c in "$FI_BASE/$m"/inj_orin/*/"$dly"/*/t*rep; do
                [ -d "$c" ] || continue
                n=$((n + 1))
                ok=$((ok + $(conta '^REP_END .* ok' "$c/logs/eventi.log")))
                cr=$((cr + $(conta '^REP_CRASH' "$c/logs/eventi.log")))
                fl=$((fl + $(conta '^REP_FAIL' "$c/logs/eventi.log")))
                [ -e "$c/CAMPAGNA_CHIUSA" ] && ch=$((ch + 1))
            done
            printf '   %-4s campagne %3d  rip_ok %4d  REP_CRASH %3d  REP_FAIL %3d  chiuse dopo crash %3d\n' "$dly" "$n" "$ok" "$cr" "$fl" "$ch"
        done
        echo "   ultime righe di ~/catena_lunga_${m}.status:"
        tail -n 4 "$HOME_UTENTE/catena_lunga_${m}.status" 2>/dev/null | sed 's/^/     /'
    done
    if [ -f "$RIAVVII_TSV" ]; then
        echo "== Riavvii ($(($(wc -l < "$RIAVVII_TSV") - 1)) in riavvii.tsv); per classe:"
        tail -n +2 "$RIAVVII_TSV" | cut -f3,4 | sort | uniq -c | sed 's/^/   /'
        echo "   ultimi:"
        tail -n 5 "$RIAVVII_TSV" | cut -f1-4,6,10 | sed 's/^/   /'
    fi
    [ -f "$BLOCCHI_TSV" ] && { echo "== Blocchi senza panic:"; tail -n 5 "$BLOCCHI_TSV" | sed 's/^/   /'; }
    echo "== Ultime righe di $LOG_ORCH"
    tail -n 6 "$LOG_ORCH" 2>/dev/null | sed 's/^/   /'
}

cmd_piano() {
    local key parti=() tmp m b a
    if [ -n "${1:-}" ]; then PIANO="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; else PIANO=$(kv_get PIANO); PIANO="${PIANO:-$PIANO_DEFAULT}"; fi
    imposta_fatti
    echo "Piano: $PIANO"
    valida_piano || exit 1
    tmp=$(mktemp -d)
    while IFS= read -r key; do
        if fatto "$key"; then echo "[fatto]   $key"; continue; fi
        echo "[da fare] $key"
        read -r -a parti <<< "$key"
        m="${parti[0]}"; b="${parti[1]}"; a="${parti[2]}"
        case "$b" in
            ctrl) ambiente_catena TARGETS=none DELAYS=0 TAG="$a" "${parti[@]:3}" ;;
            *)    ambiente_catena BLOCCO="$b" DELAYS="$a" "${parti[@]:3}" ;;
        esac
        env -i "${AMB[@]}" DRY_RUN=1 LOG="$tmp/log" STATUS="$tmp/status" bash "$FI_BASE/$m/scripts/catena_lunga.sh" 2>&1 \
            | grep -E 'PIANO|SALTO|RECUPERO|ERRORE|lock' | sed -e 's/^[0-9-]* [0-9:]* /   /' -e "s#$FI_BASE/##"
    done < <(righe_piano)
    rm -rf "$tmp"
}

cmd_disinstalla() {
    richiedi_root disinstalla
    $SYSTEMCTL is-active --quiet "$UNITA" 2>/dev/null && die "il servizio e' attivo: prima sudo bash $SCRIPT ferma subito"
    rm -f "$ATTIVO"
    $SYSTEMCTL disable "$UNITA" > /dev/null 2>&1
    rm -f "$UNITA_DIR/$UNITA.service"
    $SYSTEMCTL daemon-reload
    echo "Servizio $UNITA rimosso. Dati, log e stato restano in $ORCH_DIR."
}

case "${1:-}" in
    esegui)      shift; cmd_esegui "$@" ;;
    avvia)       shift; cmd_avvia "$@" ;;
    ferma)       shift; cmd_ferma "$@" ;;
    stato)       shift; cmd_stato "$@" ;;
    piano)       shift; cmd_piano "$@" ;;
    segui)       tail -n 40 -F "$LOG_ORCH" ;;
    disinstalla) shift; cmd_disinstalla "$@" ;;
    *) sed -n '2,32p' "$SCRIPT"; exit 2 ;;
esac
