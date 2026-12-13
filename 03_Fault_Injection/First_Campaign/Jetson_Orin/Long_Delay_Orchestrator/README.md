# Orchestratore autonomo delle campagne a ritardi lunghi (Orin)

`orchestra_lunghe.sh` esegue in sequenza le campagne FI a 25 s e 65 s per Qwen2.5-7B e Mistral-7B. Se la board va in kernel panic riparte da solo, salva i log del panic e dell'inferenza e prosegue.

Non sostituisce e non modifica gli script esistenti. Ogni passo del piano è una chiamata a `catena_lunga.sh` della cartella `scripts/` del modello, con le stesse variabili che si usano a mano (`BLOCCO`, `DELAYS`, `TAG`, `REPS`, …). Le campagne, le cartelle `inj_orin/...`, `eventi.log`, i CSV e i file `~/catena_lunga_<modello>.{status,log,stato}` restano quelli di sempre.

## Cosa aggiunge rispetto al lancio a mano

| Situazione | A mano | Con l'orchestratore |
|---|---|---|
| Kernel panic (il kernel riavvia dopo `panic=10` s) | rilanciare a mano lo stesso comando in un tmux nuovo | riparte da solo al boot (servizio systemd), salva i log, `catena_lunga.sh` registra il crash e si prosegue |
| sudo dopo un riavvio | serve la password | non serve: il servizio gira come root |
| Log dell'inferenza al momento del panic | `catena_lunga.sh` forza su disco solo `eventi.log`, `dmesg_injector.log` e `console_s*.log` | in più forza su disco **tutto** il filesystem ogni 2 s (log di llama-server, CSV, output del client) e copia i log della ripetizione in corso in `riavvii/NNN_*/inferenza/` |
| Blocco senza panic (nessun log scritto per 25 min) | la catena resta ferma | diagnostica (stato e stack dei processi, task bloccati, dmesg), termina client e server; se non muoiono, riavvia la board |
| Nuovi errori GPU a fine campagna (riga `BLOCCATA`) | la catena si ferma, serve un reboot a mano | riavvio pulito e si prosegue con la campagna successiva |
| Più blocchi e modelli | un blocco alla volta | tutto il `piano.txt` in fila: Qwen (controlli, load, sync, irq, controlli), poi Mistral |
| Page cache dopo un riavvio | primo caricamento dal disco, più lento | prima di ogni passo rilegge i `.gguf` del modello (page cache calda) |

**Parametri del kernel.** `panic`, `panic_on_oops`, `panic_on_rcu_stall` e `rcu_cpu_stall_timeout` li gestisce la tutor. L'orchestratore li legge all'`avvia` e li usa come riferimento.
- Con `kernel.panic=0` non parte.
- Impostati con `sysctl` **non sopravvivono al riavvio**. Nella prova del 16/11 `panic_on_rcu_stall` era 1 prima del panic e 0 dopo.
- Dopo ogni riavvio li confronta con quelli dell'`avvia`. Se sono diversi, con `RIPRISTINA_KERNEL=0` (default) si ferma con `ERRORE` senza toccarli; con `RIPRISTINA_KERNEL=1` reimposta gli stessi valori e prosegue.
- Senza una delle due soluzioni (parametri resi persistenti, oppure `RIPRISTINA_KERNEL=1`) la campagna si ferma al primo panic.

**Watchdog hardware.** Non lo gestisce l'orchestratore, ma sulla board è già attivo: systemd ha `RuntimeWatchdogSec=120`, e il log di boot riporta «Using hardware watchdog 'NVIDIA Tegra186 WDT' … Set hardware watchdog to 2min». Se il kernel si congela del tutto senza panic, la board dovrebbe riavviarsi entro circa 2 minuti.

**Injector.** Prima di ogni passo l'orchestratore controlla che sia caricato l'injector v22.0, disabilitato, e lo carica se manca. Serve anche per i controlli senza guasto: `run_fi_qwen.sh` ne legge le stats e senza injector esce con `rc=1`. Dopo un riavvio il modulo non c'è più.

## File

| File | Cosa |
|---|---|
| `orchestra_lunghe.sh` | l'orchestratore (comandi sotto) |
| `orchestra.conf` | parametri (soglie, riavvii, fine turno, …) |
| `piano.txt` | campagna completa: 10 passi, Qwen poi Mistral |
| `piano_prova.txt` | prova breve (circa 10-15 min, 1 riavvio atteso) da fare prima |
| creati durante l'uso | `orchestratore.log`, `riavvii.tsv`, `riavvii/NNN_<data>/`, `blocchi.tsv`, `stato/`, `servizio.log`, `ATTIVO` |

Cartella sulla board: `~/maraia/fault_injection/orchestratore_lunghe/`.

## Uso

Tutti i comandi si danno dalla cartella dell'orchestratore:

```bash
cd ~/maraia/fault_injection/orchestratore_lunghe
```

### 1. Prova breve (da fare una volta)

```bash
bash orchestra_lunghe.sh piano piano_prova.txt
```

```bash
sudo bash orchestra_lunghe.sh avvia piano_prova.txt
```

`avvia` mostra i controlli (kernel, board libera, injector, spazio), i passi del piano e chiede conferma. Poi installa e avvia il servizio `fi-lunghe-maraia`. La sessione SSH cadrà al riavvio della board. Dopo circa 3 minuti ci si ricollega e si guarda:

```bash
bash orchestra_lunghe.sh stato
```

Cosa controllare alla fine della prova:
- `riavvii.tsv` ha una riga `non_pianificato  PANIC_RCU_STALL` (o `PANIC`);
- `riavvii/001_*/` contiene `pstore/` (con `Kernel panic`), `journal_kernel_boot_prec.txt`, `flightrec_prima_del_riavvio.txt` e `inferenza/` (`eventi.log`, log di llama-server, output del client);
- `inj_orin/squad2/25s/tegra_drm_ioctl_syncpoint_wait_lungoprova/t0.3_2rep/` ha `REP_CRASH ... riavvio_PANIC` in `logs/eventi.log`, oltre a `logs/crash_1/` e `CAMPAGNA_CHIUSA`;
- lo stato finale è `FINITO`, l'injector è scaricato e il servizio è disattivato.

Se la ripetizione non va in panic, la campagna di prova fa le sue 2 ripetizioni e finisce lo stesso.

### 2. Campagna completa

```bash
sudo bash orchestra_lunghe.sh avvia piano.txt
```

Il piano scelto viene ricordato: dopo i riavvii il servizio riprende quello. Per seguire:

```bash
bash orchestra_lunghe.sh stato
```

```bash
tail -F orchestratore.log
```

Il comando `stato` mostra:
- i passi fatti e quelli da fare;
- per modello e ritardo: le campagne, le ripetizioni ok, `REP_CRASH`, `REP_FAIL` e le campagne chiuse dopo un crash;
- i riavvii per classe e i blocchi;
- le ultime righe del log.

Il piano con le campagne già fatte o chiuse (DRY_RUN di `catena_lunga.sh`, non esegue nulla):

```bash
bash orchestra_lunghe.sh piano
```

### 3. Fermare (fine turno: la board è condivisa)

Si ferma alla fine della campagna in corso, poi disattiva la FI, scarica l'injector e disattiva il servizio:

```bash
sudo bash orchestra_lunghe.sh ferma
```

Si ferma subito. La ripetizione in corso viene interrotta e rifatta alla ripresa (non conta come crash):

```bash
sudo bash orchestra_lunghe.sh ferma subito
```

La fine turno si può anche impostare in anticipo in `orchestra.conf`, per esempio `FERMA_ALLE="2026-11-18 08:00"`. Da quell'ora non parte nessuna nuova campagna.

Per riprendere si rilancia `avvia`: i passi e le campagne già fatti vengono saltati. Se qualcuno riavvia o spegne la board durante la campagna (riavvio pulito, non un panic), l'orchestratore interrompe la ripetizione in corso e si mette in stato `SOSPESO`. Al boot successivo non riparte da solo, per non disturbare il turno di altri: serve di nuovo `avvia`.

Prima di lasciare la board si controlla:

```bash
bash orchestra_lunghe.sh stato
```

Deve risultare: servizio `inactive / disabled`, `ATTIVO: no`, stato `FINITO`, `FERMATO` o `SOSPESO`. Il controllo di fine turno di sempre resta valido.

Rimuovere il servizio (dati e log restano):

```bash
sudo bash orchestra_lunghe.sh disinstalla
```

## Il piano

Un passo per riga: `modello  blocco  argomento  [VARIABILE=valore ...]`.
- `ctrl _q1e`: controlli senza guasto, con il tag (`none_q1e`). Va prima e dopo i blocchi di ogni modello, come nella fase 1. L'analisi prende i controlli con `none<tag>*`, quindi `_q1e` e `_q1epost` rientrano in `--tag _q1`.
- `load|sync|irq 25,65`: i blocchi di `catena_lunga.sh`. Dentro un blocco fa tutti i 25 s prima dei 65 s, poi passa da un dataset all'altro e da un target all'altro.
- Variabili ammesse: `DATASETS REPS TIMEOUT TAG TARGETS FI_N FI_GAP SKIPS CHIUDI_DOPO_CRASH FERMA_SU_ERRORI_GPU CARICA_INJECTOR SYNC_S`. Le liste si scrivono con le virgole, per esempio `TARGETS=open_nvmap,nvmap`.

Un passo finito viene scritto in `stato/fatti_<piano>.tsv` e non si rifà. Se si modifica una riga già fatta, quella riga conta come passo nuovo.

## Cosa succede a un kernel panic

1. Il kernel va in panic: con `panic_on_rcu_stall=1` basta un ritardo di più di 21 s con la CPU bloccata. Il dump finisce in ramoops (pstore). Dopo `panic=10` s la board si riavvia.
2. Al boot `bob-pstore-archive` copia i record pstore in `/var/lib/systemd/pstore/`. Il servizio parte e aspetta che l'uptime arrivi a 120 s.
3. L'orchestratore vede che il boot è cambiato mentre lavorava, quindi il riavvio non era pianificato. Allora:
   - crea `riavvii/NNN_<data>/` con i file pstore **nuovi**. I file già presenti all'`avvia` sono esclusi tramite l'impronta sha256, quindi i panic vecchi di altri non vengono attribuiti alla campagna;
   - salva il journal del kernel del boot precedente (il journal è persistente), le ultime 900 righe del flight recorder prima del riavvio (temperature e potenze a 1 Hz) e la `reset_reason`;
   - copia i log dell'inferenza della ripetizione in corso;
   - scrive `contesto.txt` (classe, motivo del panic, passo, campagna, ultimo `FI_ARMED`, ultima iniezione, parametri del kernel) e `righe_chiave.txt`;
   - aggiunge una riga a `riavvii.tsv`.
4. Rilancia lo stesso passo. `catena_lunga.sh` fa il suo recupero:
   - copia i log in `crash_<n>/` della campagna;
   - registra `REP_CRASH ... riavvio_PANIC` in `eventi.log`, così la ripetizione non viene ritentata;
   - con `CHIUDI_DOPO_CRASH=1` chiude la campagna;
   - prosegue con la campagna successiva.

Classi in `riavvii.tsv`:
- `PANIC_RCU_STALL`, `PANIC`, `OOPS`: dalle tracce in pstore e nel journal;
- `PIANIFICATO`: riavvio deciso dall'orchestratore (colonna `motivo_pianificato`);
- `SENZA_TRACCIA`: riavvio non pianificato senza panic registrato (watchdog, alimentazione, qualcuno ha staccato la corrente).

## Blocchi ed errori GPU

**Blocco.** Se per `SOGLIA_BLOCCO_S` (1500 s) nessun log della catena cambia, l'orchestratore interviene. `dmesg_injector.log` non conta, perché gli avvisi del kernel continuano anche a catena ferma.
1. Salva la diagnostica in `logs/blocco_<data>/` della campagna:
   - stato, `wchan` e stack di tutti i processi della catena, thread per thread per llama-server e il client;
   - `sysrq w` (task bloccati) e `dmesg`;
   - i log dell'inferenza.
2. Termina client e server con TERM e poi KILL.
   - Se muoiono e la catena riparte: la ripetizione risulta `REP_FAIL rc=...` (come un timeout) e in `blocchi.tsv` c'è `sbloccato`.
   - Se restano vivi (stato D: blocco nel driver), o se non c'è nessun client o server da terminare: `sync` e riavvio forzato (`systemctl reboot -ff`, poi sysrq). Al boot, `catena_lunga.sh` registra la ripetizione come `REP_CRASH ... riavvio_RIAVVIO_SENZA_PANIC`.

**Errori GPU.** Se `catena_lunga.sh` trova nuovi errori nvgpu/host1x nel dmesg alla fine di una campagna, si ferma con `BLOCCATA`. L'orchestratore allora riavvia la board in modo pulito e riprende dalla campagna successiva. La campagna che ha dato errore è già completa.

**Protezioni.**
- Dopo 3 riavvii di fila senza nessuna nuova ripetizione registrata (`REP_END`, `REP_FAIL`, `REP_CRASH`, campagne chiuse), l'orchestratore si ferma con `ERRORE`.
- Si ferma anche dopo 400 riavvii in totale.
- Se la GPU (`/dev/nvgpu/*`) è aperta da altri, o un servizio concorrente (`edgeai-doe`, `fi-timing-orin`, `fi-protocollo-orin`) è attivo o abilitato, aspetta fino a 30 minuti, poi si ferma con `OCCUPATA`.
- Si ferma anche se il power mode non è MAXN o se lo spazio libero scende sotto 2 GB.

## Differenze di ambiente rispetto al lancio a mano (da sapere per l'analisi)

- **Utente.** Le catene girano come **root** (servizio systemd), con `HOME=/home/orinagx`: percorsi, file di stato e lock sono gli stessi. Alla fine di ogni passo i file creati da root tornano di `orinagx` (`chown --from=root:root`). `ferma_fi_qwen.sh` cerca solo i processi del proprio utente, quindi con il servizio attivo si usa `orchestra_lunghe.sh ferma`.
- **Ambiente.** È pulito: `PATH` di sistema e `LANG=C.UTF-8`. `llama-server` trova le librerie CUDA anche senza l'ambiente della shell (verificato con `ldd`).
- **sudo.** Per la catena, `sudo` è un piccolo script in `/run/fi-lunghe-maraia/` che esegue direttamente il comando, perché si è già root.
  - Motivo: senza terminale il vero `sudo` non inoltra al comando i segnali che arrivano dal gruppo di processi dello script. Così `sudo kill` del collector `sudo dmesg -W` non lo fermava, e `run_fi_qwen.sh` restava bloccato in chiusura (prima prova vera, 16/11).
  - In tmux il problema non c'è, perché c'è un terminale.
  - Effetto collaterale: i comandi non compaiono più come `sudo` in `auth.log`.
- **Clock.** Nessun `jetson_clocks`, come nella fase 1: governor `schedutil` e GPU dinamica (dagli snapshot `system_devices_before_s1.txt` della fase 1). Il power mode MAXN resta dopo i riavvii.
- **Page cache.** Viene riscaldata prima di ogni passo. Nella fase 1 la prima ripetizione dopo un cambio di modello era più lenta perché il modello si caricava dal disco.

## Parametri principali (`orchestra.conf`)

| Parametro | Default | Significato |
|---|---|---|
| `CATENA_ENV` | `CHIUDI_DOPO_CRASH=1` | variabili per ogni chiamata a `catena_lunga.sh` (il piano ha la precedenza) |
| `ATTESA_DOPO_BOOT_S` | 120 | uptime minimo prima di ripartire dopo un boot |
| `SOGLIA_BLOCCO_S` | 1500 | secondi senza log = blocco (TIMEOUT 900 + attesa server 180 + margine) |
| `RIAVVIA_SU_BLOCCO` | 1 | 0 = solo diagnostica, nessun intervento |
| `RIAVVIA_SU_ERRORI_GPU` | 1 | 0 = con `BLOCCATA` si ferma (`ERRORE`) invece di riavviare |
| `MAX_RIAVVII_SENZA_PROGRESSI` / `MAX_RIAVVII_TOTALI` | 3 / 400 | protezioni |
| `SCALDA_CACHE` | 1 | rilegge i `.gguf` prima di ogni passo |
| `FERMA_ALLE` | vuoto | fine turno |
| `ATTESA_BOARD_LIBERA_S` | 1800 | attesa massima se la board è occupata |

## Prove fatte (16/11/2026)

**MISURATO.** In una sandbox sulla Orin (`/tmp`, utente normale, senza GPU, sudo, injector o servizio veri) ho usato la vera `catena_lunga.sh`. Ne ho ridiretto solo boot_id, pstore e `/proc/modules` verso file finti. `run_fi_qwen.sh` era finto: stessi marcatori, stesso `crash_check` e stesso salto delle ripetizioni fallite dell'originale. Il riavvio era simulato: tutti i processi uccisi e boot_id nuovo.

| Caso simulato | Risultato |
|---|---|
| panic RCU stall alla rip. 1 | `riavvii/001` con pstore nuovo (il vecchio escluso), journal, flight recorder, `inferenza/`; classe `PANIC_RCU_STALL`; `REP_CRASH riavvio_PANIC`, `crash_1/`, `CAMPAGNA_CHIUSA` |
| blocco con client terminabile | diagnostica, client terminato, `REP_FAIL rc=143`, la catena prosegue |
| errori GPU a fine campagna | `BLOCCATA`, riavvio pulito, si riprende dal passo successivo |
| blocco senza processi terminabili | riavvio forzato, `REP_CRASH riavvio_RIAVVIO_SENZA_PANIC`, campagna chiusa |
| arresto esterno a metà ripetizione | `SOSPESO`; dopo `avvia` la ripetizione interrotta viene rifatta, nessun `REP_CRASH` |
| `ferma` pendente + panic | log salvati, crash registrato, stato `FERMATO` |
| piano completo con 2 modelli | 6/6 passi, `FINITO`, injector scaricato |

In una prova è emerso un difetto: finita una `catena_lunga.sh`, un `sleep 60` orfano del suo keepalive di sudo tiene il lock per fino a 60 s. La catena successiva veniva quindi rifiutata. L'orchestratore ora chiude i processi rimasti nel gruppo della catena e aspetta il lock. `catena_lunga.sh` non è stato toccato.

**Prove vere sulla board (16/11, `piano_prova.txt`, MISURATO).**
1. **12:36.** Il servizio è partito e il controllo ha completato la ripetizione. Poi `run_fi_qwen.sh` è rimasto bloccato in chiusura (problema di `sudo`, vedi sopra). Corretto.
2. **12:51.** La prova riparte.
   - **Iniezione e panic.** In `sync 25`, ripetizione 1: iniezione di 25 s a 10639,97 s di uptime. Stallo RCU sulla CPU 9 (`llama-server` dentro il kprobe) 21 s dopo, panic subito.
   - **Ripartenza.** Riavvio, poi systemd ha rilanciato l'orchestratore a 72 s di uptime. Circa 1 minuto e 50 secondi dopo il panic aveva salvato `riavvii/001_*` (pstore con il panic, journal, flight recorder, log di llama-server ed `eventi.log`, `reset_reason=MAINSWRST/L1`). Subito dopo `catena_lunga.sh` ha registrato `REP_CRASH ... riavvio_PANIC`, `crash_1/` e `CAMPAGNA_CHIUSA`.
   - **Tre difetti emersi, corretti e riprovati in sandbox:**
     - il controllo finale è uscito con `rc=1` perché dopo il riavvio l'injector non era caricato;
     - il motivo del panic è su due righe e veniva classificato `PANIC` invece di `PANIC_RCU_STALL`;
     - `panic_on_rcu_stall` era tornato a 0.
   - **Riga dell'iniezione persa.** La riga «Injecting 25000 ms» dell'ultima iniezione c'è nel pstore ma **non** in `dmesg_injector.log` della campagna: gli ultimi ~20 s prima del panic non sono arrivati su disco (ipotesi: lo stallo blocca la scrittura). Per le ripetizioni finite in panic l'iniezione va contata dal pstore. `contesto.txt` riporta entrambe le righe.

**NON ANCORA PROVATO con un panic vero:** il giro completo dopo le ultime correzioni (injector ricaricato, classe `PANIC_RCU_STALL`, controllo dei parametri del kernel).
