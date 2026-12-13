FAULT INJECTION RKNPU - TIMING FAULT PERMANENTE
Guasto:       rknpu_irq_core1 (modo IRQ_DELAY 5, target 1), ritardo 25000 ms, probabilita' 100, skip 0, max 0
Modello:      Mistral-7B-Instruct-v0.3 W8A8 (.rkllm), RKLLM runtime 1.2.3, server RKLLama
Dataset:      squad2 (1 domande), ripetizioni: 10, max 64 token, top-p 0.9
Temperature:  0.3
Quando (FI):  prob=100 max=0 skip_list="0" (max 0 = permanente)
Per domanda:  FI_PERQ=1 finestra 0.5-0.5 s (con FI_PERQ=1 il limite per domanda e' FI_MAX, default 1)
Riavvio server per ripetizione: 1  | timeout richiesta: 900 s
Creata il:    2026-11-26 03:39:20 CST (ora board)
File:         logs/dmesg_injector.log (accodato), logs/eventi.log (tempi per ripetizione),
              logs/stats_per_rep/ (stats iniettore a inizio/warm-up/fine di ogni ripetizione)
Sessione 1: avvio 2026-11-26 03:39:20 CST
