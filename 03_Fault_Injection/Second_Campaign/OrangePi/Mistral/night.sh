#!/bin/bash
N=$HOME/night; R=$HOME/baseline_npu/fault_injection/mistral-7b-instruct-v0.3
CF="${1:-$N/cells.txt}"
L=$N/night.log; log(){ echo "$(date '+%F %T') $*" >> $L; }
do_reboot(){ log "$1: riavvio"; sync; sudo -n systemctl reboot; sleep 40; sudo -n sh -c 'echo 1 > /proc/sys/kernel/sysrq; echo b > /proc/sysrq-trigger'; sleep 120; exit 0; }
nio(){ sudo -n dmesg 2>/dev/null | grep -ci "iommu domain time out"; }
[ -e $N/ENABLED ] || exit 0
if [ -z "$DRY" ]; then
  b=$(( $(cat $N/boots 2>/dev/null || echo 0) + 1 )); echo $b > $N/boots
  [ $b -gt 25 ] && { log "troppi riavvii ($b): mi fermo"; exit 0; }
  log "=== avvio #$b $(uptime -p) celle=$CF"
  sudo -n wdctl >/dev/null 2>&1
  sudo -n sh -c 'echo 1 > /proc/sys/kernel/panic_on_rcu_stall; echo 0 > /proc/sys/kernel/panic'
  lsmod | grep -q '^injector' || sudo -n insmod $HOME/injector_v20/injector.ko
  pgrep -f "dmesg -w" >/dev/null || sudo -n -b sh -c "dmesg -w | while IFS= read -r l; do echo \"\$l\" >> $HOME/kmsg_live_$(date +%H%M).log; sync; done"
fi
cd $R/scripts || exit 1
export STATUS=$HOME/catena_mistral.status LOG=$HOME/catena_mistral.log
cnt(){ local c; c=$(grep -c '^REP_END' "$1/logs/eventi.log" 2>/dev/null); echo "${c:-0}"; }
while read -r -u 3 ds pq n gap tag reps tgt; do
  [[ -z "$ds" || "$ds" == \#* ]] && continue
  [ -e $N/STOP ] && { log "STOP richiesto"; exit 0; }
  tgt=${tgt:-irq0}
  fd=$(source $R/scripts/fi_common.sh >/dev/null 2>&1; fault_setup $tgt >/dev/null 2>&1; echo $FAULT_DIR)
  [ -n "$fd" ] || { log "FAULT_DIR vuoto per $tgt: mi fermo"; echo "FAULT_DIR vuoto per $tgt"; exit 1; }
  cell=$R/inj_orange/$ds/25s/$fd$tag
  ok=$(cnt $cell/t0.3_${reps}rep)
  if [ -n "$DRY" ]; then echo "$tgt $ds pq=$pq tag=$tag reps=$reps -> ${cell#$R/} ok=$ok"; continue; fi
  [ "$ok" -ge "$reps" ] && continue
  key=$tgt$ds$tag
  a=$(( $(cat $N/att_$key 2>/dev/null || echo 0) + 1 ))
  [ $a -gt 8 ] && { log "$key: gia' 8 tentativi, salto"; continue; }
  [ -d "$cell" ] && { mv "$cell" "${cell}_interrotta$(date +%H%M%S)"; log "rinominata cella parziale $key (ok=$ok)"; }
  echo $a > $N/att_$key
  log "AVVIO $tgt $ds pq=$pq tag=$tag reps=$reps (tentativo $a)"
  n0=$(nio); t0=$SECONDS; se=0
  PQ=$pq FI_N=$n FI_GAP=$gap DATASETS=$ds TARGETS=$tgt DELAYS=25 REPS=$reps TAG=$tag bash catena_mid.sh </dev/null >> $N/catena_out.log 2>&1 &
  cp=$!
  while kill -0 $cp 2>/dev/null; do
    sleep 15
    [ "$(nio)" -gt "$n0" ] && { pkill -f catena_mid.sh; do_reboot "NPU bloccata durante $key"; }
    [ $((SECONDS - t0)) -gt $((reps * 300)) ] && { log "tempo massimo superato per $key"; pkill -f catena_mid.sh; pkill -f run_fi_qwen; do_reboot "timeout cella $key"; }
    if grep -q '^SESSION_END' $cell/t0.3_${reps}rep/logs/eventi.log 2>/dev/null; then
      se=$((se + 15))
      if [ $se -ge 90 ]; then
        log "fine cella ma catena appesa: chiudo il collector dmesg"
        sudo -n pkill -f "[d]mesg -W --time-format iso"; sleep 20
        if kill -0 $cp 2>/dev/null; then log "ancora appesa: chiudo la catena"; pkill -f run_fi_qwen; pkill -f catena_mid.sh; sudo -n pkill -f "[d]mesg -W --time-format iso"; sleep 5; fi
        se=0
      fi
    fi
  done
  wait $cp; rc=$?; ok=$(cnt $cell/t0.3_${reps}rep)
  log "FINE $key rc=$rc rep_ok=$ok"
  [ "$(nio)" -gt "$n0" ] && do_reboot "NPU bloccata dopo $key"
  [ $rc -eq 3 ] && do_reboot "rc=3 dopo $key"
  [ "$ok" -eq 0 ] && { log "nessuna ripetizione valida: mi fermo per controllo"; exit 0; }
done 3< $CF
log "TUTTE LE CELLE FATTE"
