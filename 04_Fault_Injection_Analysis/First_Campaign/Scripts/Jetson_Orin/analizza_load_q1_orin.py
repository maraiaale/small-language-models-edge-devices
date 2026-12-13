#!/usr/bin/env python3
# analizza_load_q1_orin.py - versione Jetson AGX Orin di analizza_load_q1.py (stessa logica e stesse formule).
# Differenza: con llama.cpp il modello si carica all'AVVIO del server, prima che risponda, quindi
#   carica = tempo della riga 'llama_server: model loaded' nel log del server, misurato da llama.cpp
#            stesso dall'avvio del processo (prefisso m.ss.mmm.uuu): nessun orologio da allineare.
#   avvio  = WARMUP_START - SERVER_START (avvio + caricamento + attesa del server pronto, risoluzione ~1 s)
# warm qui e' solo la prima generazione (il modello e' gia' caricato).
#
# Testo originale:
# analizza_load_q1.py - analisi delle campagne FI "una iniezione per ripetizione" sui target di CARICAMENTO
# (open, mmap, create, map) e di SPEGNIMENTO (destroy). Cartelle <root>/<dataset>/<ritardo>s/<guasto><tag>/t*rep.
#
# Ogni ripetizione e' scomposta in fasi con i marcatori di eventi.log e il CSV della domanda:
#   warm = WARMUP_END - WARMUP_START        (primo avvio: carica il modello e fa la prima richiesta)
#   lat  = latenza della domanda (CSV)
#   carica = (riga 'Worker for model ... created and running' del log del server) - WARMUP_START
#            (solo il caricamento del modello; piu' stabile di warm, che include anche la prima generazione)
#   coda = REP_END - WARMUP_END - lat       (dopo la domanda: chiusura benchmark + arresto del server)
# Lo zero e' la campagna di controllo senza guasto (cartella none* con lo stesso protocollo):
#   dT_fase = media(fase con guasto) - media(fase controllo)
#   delta   = dT_fase_di_interesse / (N * d)     fase di interesse: coda per destroy, carica (o warm) per gli altri
# N = iniezioni contate nel dmesg per ripetizione (l'i-esimo ENABLED corrisponde all'i-esimo FI_ARMED).
#
# Uso: python3 -I analizza_load_q1_orin.py [--root DIR] [--tag _q1] [--dettaglio]
import argparse, csv, datetime, glob, math, os, re, statistics as st, collections, sys

HOME = os.path.expanduser('~')
ap = argparse.ArgumentParser()
ap.add_argument('--root', default=os.path.join(HOME, 'maraia/fault_injection/qwen2.5-7b-instruct/inj_orin'))
ap.add_argument('--tag', default='_q1')
ap.add_argument('--dettaglio', action='store_true')
ap.add_argument('--out', default=os.getcwd())
a = ap.parse_args()
csv.field_size_limit(10 ** 9)
RX_ENABLED = re.compile(r'orin_fault_injector: ENABLED')
RX_INJ = re.compile(r'orin_fault_injector: .*Injecting')
RX_LOADED = re.compile(r'^(\d+)\.(\d\d)\.(\d{3})\.(\d{3}) .*llama_server: model loaded')


def loaded_rel(camp, lab):
    # secondi dall'avvio di llama-server alla riga 'model loaded' (log della ripetizione lab)
    fs = sorted(glob.glob(os.path.join(camp, 'results', 'llama_server_t*_rep%s.log' % lab)) +
                glob.glob(os.path.join(camp, 'results', 'llama_server_t*_rep%s_*.log' % lab)))
    for f in fs:
        for line in open(f, errors='replace'):
            m = RX_LOADED.match(line)
            if m:
                mi, se, msec, usec = (int(g) for g in m.groups())
                return mi * 60 + se + msec / 1e3 + usec / 1e6
    return None


def fl(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load_camp(camp):
    ev = os.path.join(camp, 'logs', 'eventi.log')
    if not os.path.exists(ev):
        return None
    t = collections.defaultdict(dict)
    arms, fails = [], 0
    for line in open(ev):
        p = line.split()
        if len(p) < 4:
            continue
        if p[0] in ('WARMUP_START', 'WARMUP_END', 'REP_END', 'SERVER_START'):
            t[p[3]][p[0]] = float(p[1])
        elif p[0] == 'FI_ARMED':
            arms.append(p[3])
        elif p[0] in ('REP_FAIL', 'REP_CRASH'):
            fails += 1
    lat = {}
    res = glob.glob(os.path.join(camp, 'results', '*_temp_*.csv'))
    if res:
        for r in csv.DictReader(open(res[0], newline='', encoding='utf-8')):
            L = fl(r.get('total_latency_s'))
            if L is not None:
                lat[str(r.get('execution_number'))] = L
    N = collections.defaultdict(int)
    dm = os.path.join(camp, 'logs', 'dmesg_injector.log')
    if arms and os.path.exists(dm):
        inj, i = [], -1
        for line in open(dm, errors='replace'):
            if RX_ENABLED.search(line):
                i += 1
                inj.append(0)
            elif RX_INJ.search(line) and i >= 0:
                inj[i] += 1
        if len(inj) == len(arms):
            for lab, n in zip(arms, inj):
                N[lab] += n
        else:
            print('  ATTENZIONE %s: %d ENABLED nel dmesg ma %d FI_ARMED: N non affidabile' % (camp, len(inj), len(arms)))
    rows = []
    for lab, d in t.items():
        if all(k in d for k in ('WARMUP_START', 'WARMUP_END', 'REP_END')) and lab in lat:
            tl = loaded_rel(camp, lab)
            x = {'rep': lab, 'warm': d['WARMUP_END'] - d['WARMUP_START'], 'lat': lat[lab],
                 'coda': d['REP_END'] - d['WARMUP_END'] - lat[lab], 'N': N.get(lab, 0)}
            if tl is not None and tl > 0:
                x['carica'] = tl
            if 'SERVER_START' in d:
                x['avvio'] = d['WARMUP_START'] - d['SERVER_START']
            rows.append(x)
    return rows, fails


def ms(v):
    return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0)


ctrl = {}
ctrl_rows = collections.defaultdict(list)
for camp in sorted(glob.glob(os.path.join(a.root, '*', '*s', 'none' + a.tag + '*', 't*rep'))):
    ds = camp.split(os.sep)[-4]
    r = load_camp(camp)
    if r and r[0]:
        ctrl_rows[ds].extend(r[0])
        if 'carica' in r[0][0]:
            cm = ms([x['carica'] for x in r[0] if 'carica' in x])
            print('  controllo %-7s %-14s carica %.2f+-%.2f  warm %.2f  lat %.2f  coda %.2f  (n=%d)' % (
                ds, os.path.basename(os.path.dirname(camp)), cm[0], cm[1],
                ms([x['warm'] for x in r[0]])[0], ms([x['lat'] for x in r[0]])[0], ms([x['coda'] for x in r[0]])[0], len(r[0])))
for ds, rows in ctrl_rows.items():
    phs = ['warm', 'lat', 'coda'] + [p for p in ('carica', 'avvio') if all(p in x for x in rows)]
    ctrl[ds] = {ph: ms([x[ph] for x in rows]) + (len(rows),) for ph in phs}
if not ctrl:
    print('ATTENZIONE: nessuna campagna di controllo none* trovata: dT non calcolabile.')
else:
    print('CONTROLLO senza guasto (media +- sd, n):')
    for ds, c in sorted(ctrl.items()):
        print('  %-7s warm %.2f+-%.2f  lat %.2f+-%.2f  coda %.2f+-%.2f  carica %s  (n=%d)' % (
            ds, c['warm'][0], c['warm'][1], c['lat'][0], c['lat'][1], c['coda'][0], c['coda'][1],
            ('%.2f+-%.2f' % (c['carica'][0], c['carica'][1])) if 'carica' in c else 'n.d.', c['warm'][2]))

summ, det = [], []
for camp in sorted(glob.glob(os.path.join(a.root, '*', '*s', '*' + a.tag, 't*rep'))):
    parts = camp.split(os.sep)
    ds, dl, fault = parts[-4], parts[-3], parts[-2]
    if fault.startswith('none'):
        continue
    try:
        d = float(dl.rstrip('s'))
    except ValueError:
        continue
    r = load_camp(camp)
    if not r or not r[0]:
        print('%s %s %s: dati incompleti, salto' % (ds, dl, fault))
        continue
    rows, fails = r
    if ds not in ctrl:
        print('%s %s %s: manca il controllo del dataset, salto' % (ds, dl, fault))
        continue
    ph = 'coda' if 'destroy' in fault else ('carica' if ('carica' in ctrl[ds]) else 'warm')
    if ph == 'carica' and not all('carica' in x for x in rows):
        ph = 'warm'
    nz = [x for x in rows if x['N'] > 0]
    sN = sum(x['N'] for x in nz)
    row = {'dataset': ds, 'd_s': d, 'fault': fault, 'rip_ok': len(rows), 'rip_fail': fails, 'inj': sN,
           'N_medio': round(sN / len(rows), 2) if rows else ''}
    for p in ('avvio', 'warm', 'carica', 'lat', 'coda'):
        if p not in ctrl[ds] or not all(p in x for x in rows):
            row['dT_' + p] = ''
            continue
        m, s = ms([x[p] for x in rows])
        row['dT_' + p] = round(m - ctrl[ds][p][0], 2)
    m, s = ms([x[ph] for x in rows])
    dT = m - ctrl[ds][ph][0]
    se = math.sqrt(s ** 2 / len(rows) + ctrl[ds][ph][1] ** 2 / ctrl[ds][ph][2])
    nm = sN / len(rows) if sN else None
    row['fase'] = ph
    row['delta'] = round(dT / (nm * d), 2) if nm else ''
    row['delta_SE'] = round(se / (nm * d), 2) if nm else ''
    summ.append(row)
    if a.dettaglio:
        for x in rows:
            det.append((ds, d, fault, x['rep'], x['N'], round(x['warm'], 2), round(x.get('carica', -1), 2), round(x['lat'], 2), round(x['coda'], 2)))

if not summ:
    sys.exit('Niente da riportare.')
print()
hdr = ('dataset', 'd_s', 'fault', 'rip_ok', 'rip_fail', 'inj', 'N_medio', 'dT_avvio', 'dT_warm', 'dT_carica', 'dT_lat', 'dT_coda', 'fase', 'delta', 'delta_SE')
w = [max(len(h), 7) for h in hdr]
w[2] = max(w[2], 26)
print('  '.join(h.ljust(w[i]) for i, h in enumerate(hdr)))
for r in summ:
    print('  '.join(str(r[h]).ljust(w[i]) for i, h in enumerate(hdr)))
if det:
    print('\nDettaglio: dataset d fault rep N warm carica lat coda')
    for x in det:
        print(*x)
os.makedirs(a.out, exist_ok=True)
with open(os.path.join(a.out, 'riepilogo_load_q1.csv'), 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
    wr.writeheader(); wr.writerows(summ)
print('\nScritto: riepilogo_load_q1.csv in ' + a.out)
