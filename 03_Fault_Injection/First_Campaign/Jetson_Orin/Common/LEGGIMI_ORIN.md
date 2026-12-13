# Campagna FI fase 1 sull'Orin — script derivati dall'Orange Pi

Cartella sulla board: `~/maraia/fault_injection/qwen2.5-7b-instruct/scripts/`
Campagne: `~/maraia/fault_injection/qwen2.5-7b-instruct/inj_orin/<dataset>/<ritardo>s/<target>_q1/t0.3_10rep/`
Injector: **v22.0 della tutor**, usato così com'è (`~/dsn_nike/injector_v22/injector.ko`, debugfs `/sys/kernel/debug/orin_fault_injector`).

## Protocollo (identico all'Orange Pi)
- Qwen2.5-7B-Instruct (sull'Orin Q8_0 GGUF, llama.cpp CUDA, parametri di llama-server delle baseline: `-ngl 99 -c 2048 --parallel 1 --perf`), T = 0.3.
- Una domanda per dataset, scelta per **id**: SQuAD2 `571ce9bddd7acb1400e4c1a2` (max 64 token), ASQA `7204208827008494698` (max 768 token).
- 10 ripetizioni per configurazione; ogni ripetizione = avvio del server + warm-up + 1 domanda + arresto.
- N_sys = 1: una iniezione sulla prima chiamata del target dopo l'armamento (`MAX = contatore+1`, `SKIP 0`).
  - Target di inferenza: armati subito dopo il warm-up (`FI_PERQ=1`, `catena_q1.sh`).
  - Target di caricamento: armati prima dell'avvio del server (`FI_AT_START=1`, `catena_q1_load.sh`).
- Controlli senza guasto nella stessa sessione: `none_q1` all'inizio e `none_q1post` alla fine.
- δ per fase = (media fase con guasto − media fase controllo) / (N · d).

## File: cosa è uguale e cosa cambia rispetto all'Orange Pi

| File | Rispetto all'Orange Pi |
|---|---|
| `run_fi_qwen.sh` | stessa logica. Cambiano: cartella `inj_orin`; controllo che l'injector caricato sia la v22.0; controllo della riga `Target:` nel formato v22.0 per tutti i modi; README della campagna con board e power mode |
| `run_fi_qwen_inner.sh` | stessa logica (warm-up, armamento, FI_PERQ, FI_AT_START, quiesce 15 s, merge dei CSV). Cambia solo l'avvio del server: llama-server al posto di RKLLama. Log del server: `results/llama_server_t<T>_rep<k>.log` |
| `fi_common.sh` | percorsi `~/maraia`, modello GGUF, alias preso dallo script della baseline, debugfs `orin_fault_injector`, processi `llama-server` e `benchmark_*_gpu_interleaved`, **tabella dei target v22.0** (sotto), pattern di errore della GPU per le catene |
| `config_fi.sh` | uguale; in più `28 -1` (nessun filtro sul numero di ioctl) per IOCTL_DELAY. **La chiave 22 sull'Orin non è LOG_LEVEL**: non si usa |
| `catena_q1.sh`, `catena_q1_load.sh` | uguali; target di default Orin; cartella `inj_orin`; il controllo di blocco cerca errori nvgpu/host1x/Oops al posto di "iommu domain time out"; gli RCU stall si contano e si riportano, ma non fermano la catena |
| `ferma_fi_qwen.sh` | uguale (processi Orin tramite `fi_common.sh`) |
| `snapshot_sistema.sh` | stessi file; contenuto Orin (board, power mode, device GPU, moduli, parametri di panico del kernel). Corretto il caso `before_sN` / `after_sN`, che sull'Orange Pi non scriveva `system_devices.txt` |
| `analizza_q1_orin.py` | stessa analisi di `analizza_q1.py`; percorsi delle baseline Orin; nome dell'injector nel dmesg |
| `analizza_load_q1_orin.py` | stessa analisi di `analizza_load_q1.py`. **carica** = tempo della riga `llama_server: model loaded` dal log del server, misurato da llama.cpp dall'avvio del processo. Con llama.cpp il modello si carica all'avvio del server, non alla prima richiesta come RKLLama. In più c'è la fase **avvio** = WARMUP_START − SERVER_START |
| `prepara_client_fi.sh` (nuovo) | copia i client delle baseline aggiungendo **una sola riga** dopo il warm-up: `print('Warm-up completato', flush=True)`. Il client dell'Orin non la stampava, e serve per armare dopo il warm-up |
| `applica_1q_orin.sh` (nuovo) | crea `dataset_1q/{squad2,asqa}_q1.jsonl` dalle righe con quegli id e mostra token e latenza della baseline per la stessa domanda |

## Target (indici dell'injector v22.0)

| Nome | Modo / indice | Simbolo | Fase |
|---|---|---|---|
| `sync` | IOCTL 0 | tegra_drm_ioctl_syncpoint_wait | inferenza (lat) |
| `irq_host1x` | IRQ 0 | host1x_intr_handle_interrupt | inferenza (lat) |
| `irq_stall` | IRQ 1 | gk20a_intr_isr_stall | inferenza (lat) |
| `irq_nonstall` | IRQ 2 | gk20a_intr_isr_nonstall | inferenza (lat) |
| `nvmap` | IOCTL 1 | nvmap_ioctl | caricamento |
| `ctrl` | IOCTL 2 | gk20a_ctrl_dev_ioctl | caricamento |
| `as` | IOCTL 3 | gk20a_as_dev_ioctl | caricamento |
| `channel` | IOCTL 4 | gk20a_channel_ioctl | caricamento |
| `tsg` | IOCTL 5 | nvgpu_ioctl_tsg_dev_ioctl | caricamento |
| `fence` | IOCTL 6 | dev_file_ioctl | caricamento (da verificare) |
| `open_nvmap` … `open_fence` | OPEN 0–5 | nvmap_open, gk20a_ctrl_dev_open, gk20a_power_open, gk20a_prof_gpu_dev_open, tegra_drm_open, dev_file_open | caricamento |
| `mmap_nvmap`, `mmap_ctrl` | MMAP 0–1 | nvmap_dmabuf_mmap, gk20a_ctrl_dev_mmap | caricamento |

Le fasi vengono dal test a ritardo 0 del 2/11. Quel test però è stato fatto con la v21.2-orin, con Llama-2 e senza i target IRQ e `dev_file_*`. Gli IRQ e i target di host1x-fence vanno verificati con la prova iniziale. Se un target non viene mai chiamato, la ripetizione risulta "senza_inj" nell'analisi.

## Differenze dell'injector v22.0 sull'Orin (verificate sul sorgente)
- Tutti i ritardi sono `mdelay`, anche per open e mmap: sull'Orange Pi open e mmap usano `msleep` sopra i 10 ms. Il ritardo gira quindi in contesto atomico.
- Gli IRQ ignorano `SKIP_FIRST_N`, come sull'RK3588.
- `MAX_CORRUPTIONS` confronta il contatore cumulativo, quindi l'armamento con `contatore+1` è identico all'Orange Pi.
- In stats c'è un contatore di chiamate per ogni simbolo (`calls N`), anche a injector disabilitato.

## Ritardi lunghi (25 s, 65 s)
Kernel dell'Orin (misurato): `panic=10`, `panic_on_oops=1`, `panic_on_rcu_stall=0`, `rcu_cpu_stall_timeout=21`. Non ci sono `watchdog_thresh` né `softlockup_panic`, quindi il rilevatore di soft lockup è assente.

Con ritardi superiori a 21 s ci si aspetta **un avviso RCU stall, senza panico**. Un Oops invece riavvia la board dopo 10 s. Il caso più delicato sono gli IRQ, perché il ritardo gira dentro l'interrupt. Per i 25 s si fa prima una prova a 1 ripetizione per target; i 65 s si decidono con la tutor.
