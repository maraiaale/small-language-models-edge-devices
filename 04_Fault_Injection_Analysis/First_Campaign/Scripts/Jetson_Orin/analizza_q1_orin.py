#!/usr/bin/env python3
# analizza_q1_orin.py - analisi delle campagne FI con UNA domanda per dataset (cartelle *_q1).
# Versione Jetson AGX Orin di analizza_q1.py: stessa logica e stesse formule; cambiano solo i percorsi
# di default (inj_orin, baseline Qwen2.5-7B Q8_0 dell'Orin) e il nome dell'injector nel dmesg.
#
# Per ogni campagna (dataset, ritardo, target):
#  * ogni ripetizione = un avvio del server + una domanda + (di norma) 1 iniezione.
#    L'i-esimo "ENABLED" del dmesg corrisponde all'i-esimo FI_ARMED di eventi.log; le righe "Injecting"
#    che seguono sono le iniezioni di quella ripetizione (non si usano gli orari: il dmesg e' sfasato).
#  * latenza attesa dalla baseline della STESSA domanda (id) per i token generati:
#    attesa = media_lat_q + pendenza * (token - token_medi_q), pendenza globale del dataset.
#  * delta = (latenza - attesa) / (N * d).
#  * Se esiste la campagna di controllo senza guasto (cartella none_q1, vedi run_fi_qwen.sh <ds> none 0),
#    delta_corr = delta - dT_controllo/(N*d): toglie l'eventuale scostamento fra sessione e baseline.
#  * delta_SE = errore standard fra le ripetizioni; delta_SE_tot include l'incertezza della baseline
#    (sd residua della domanda / radice del numero di esecuzioni di baseline).
#
# Uso: python3 -I analizza_q1_orin.py [--root DIR] [--tag _q1] [--dettaglio] [--out DIR]
import argparse, csv, glob, math, os, re, statistics, sys, collections

HOME = os.path.expanduser('~')
ap = argparse.ArgumentParser()
ap.add_argument('--root', default=os.path.join(HOME, 'maraia/fault_injection/qwen2.5-7b-instruct/inj_orin'))
ap.add_argument('--tag', default='_q1')
ap.add_argument('--baseline-squad2', default=os.path.join(HOME, 'maraia/baseline_gpu/baseline_squad/results/qwen2.5-7b-q8_0/squad2_qwen2.5-7b_q8_0_gpu_warm_temp_0.3.csv'))
ap.add_argument('--baseline-asqa', default=os.path.join(HOME, 'maraia/baseline_gpu/baseline_asqa/results/qwen2.5-7b-q8_0/asqa_qwen2.5-7b_q8_0_gpu_warm_temp_0.3.csv'))
ap.add_argument('--dettaglio', action='store_true')
ap.add_argument('--out', default=os.getcwd())
a = ap.parse_args()
csv.field_size_limit(10 ** 9)


def read_csv(p):
    with open(p, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def fl(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


class Baseline:
    def __init__(self, rows):
        g = collections.defaultdict(list)
        for r in rows:
            L, t, q = fl(r.get('total_latency_s')), fl(r.get('generated_tokens')), r.get('question_id')
            if L is not None and t is not None and q:
                g[q].append((t, L))
        self.m = {q: (sum(t for t, _ in v) / len(v), sum(L for _, L in v) / len(v), len(v)) for q, v in g.items()}
        sxx = sxy = 0.0
        for q, v in g.items():
            mt, mL, _ = self.m[q]
            for t, L in v:
                sxx += (t - mt) ** 2
                sxy += (t - mt) * (L - mL)
        self.b = sxy / sxx if sxx > 1e-9 else 0.0
        self.sd = {}
        for q, v in g.items():
            mt, mL, _ = self.m[q]
            res = [L - (mL + self.b * (t - mt)) for t, L in v]
            self.sd[q] = math.sqrt(sum(e * e for e in res) / max(1, len(res) - 1))

    def expect(self, q, tok):
        if q not in self.m:
            return None
        mt, mL, _ = self.m[q]
        return mL + self.b * ((tok if tok is not None else mt) - mt)

    def se(self, q):
        return self.sd[q] / math.sqrt(self.m[q][2])


bases = {}
for ds, p in (('squad2', a.baseline_squad2), ('asqa', a.baseline_asqa)):
    if os.path.exists(p):
        bases[ds] = Baseline(read_csv(p))
        print('Baseline %s: %.3f s/token' % (ds, bases[ds].b))
    else:
        print('ATTENZIONE: baseline %s non trovata: %s' % (ds, p))

RX_ENABLED = re.compile(r'orin_fault_injector: ENABLED')
RX_INJ = re.compile(r'orin_fault_injector: .*Injecting')

camps = sorted(glob.glob(os.path.join(a.root, '*', '*s', '*' + a.tag, 't*rep')))
if not camps:
    sys.exit('Nessuna campagna *%s trovata in %s' % (a.tag, a.root))

ctrl = {}   # dataset -> (media dT, SE, n): campagne senza guasto (cartelle none<tag>*), mediate insieme
ctrl_v = collections.defaultdict(list)
for camp in sorted(glob.glob(os.path.join(a.root, '*', '*s', 'none' + a.tag + '*', 't*rep'))):
    parts = camp.split(os.sep)
    ds, cname = parts[-4], parts[-2]
    if ds not in bases:
        continue
    res_csvs = glob.glob(os.path.join(camp, 'results', '*_temp_*.csv'))
    if not res_csvs:
        continue
    v = []
    for r in read_csv(res_csvs[0]):
        L, tok, q = fl(r.get('total_latency_s')), fl(r.get('generated_tokens')), r.get('question_id')
        exp = bases[ds].expect(q, tok) if (L is not None and q) else None
        if exp is not None:
            v.append(L - exp)
    if v:
        ctrl_v[ds].extend(v)
        print('  controllo %-7s %-14s dT_medio=%+.2f s  (n=%d)' % (ds, cname, statistics.mean(v), len(v)))
for ds, v in ctrl_v.items():
    ctrl[ds] = (statistics.mean(v), (statistics.stdev(v) / math.sqrt(len(v))) if len(v) > 1 else 0.0, len(v))
if ctrl:
    print()
    print('CONTROLLO senza guasto (latenza - attesa dalla baseline, tutti i controlli insieme):')
    for ds, (m, se, n) in sorted(ctrl.items()):
        print('  %-8s n=%d  dT_medio=%+.2f s  SE=%.2f s' % (ds, n, m, se))

summ, obs_all = [], []
for camp in camps:
    parts = camp.split(os.sep)
    ds, dl, fault = parts[-4], parts[-3], parts[-2]
    if fault.startswith('none'):
        continue
    try:
        d = float(dl.rstrip('s'))
    except ValueError:
        continue
    ev = os.path.join(camp, 'logs', 'eventi.log')
    dm = os.path.join(camp, 'logs', 'dmesg_injector.log')
    res_csvs = glob.glob(os.path.join(camp, 'results', '*_temp_*.csv'))
    if not (os.path.exists(ev) and os.path.exists(dm) and res_csvs):
        print('%-8s %-6s %-30s dati incompleti, salto' % (ds, dl, fault))
        continue
    arms, fails, ends = [], 0, 0
    for line in open(ev):
        p = line.split(None, 4)
        if not p:
            continue
        if p[0] == 'FI_ARMED' and len(p) >= 4:
            arms.append(p[3])
        elif p[0] in ('REP_FAIL', 'REP_CRASH'):
            fails += 1
        elif p[0] == 'REP_END':
            ends += 1
    inj, i = [], -1
    for line in open(dm, errors='replace'):
        if RX_ENABLED.search(line):
            i += 1
            inj.append(0)
        elif RX_INJ.search(line) and i >= 0:
            inj[i] += 1
    if len(inj) != len(arms):
        print('%-8s %-6s %-30s ATTENZIONE: %d "ENABLED" nel dmesg ma %d FI_ARMED: assegnazione non affidabile, salto.' % (ds, dl, fault, len(inj), len(arms)))
        continue
    N = collections.defaultdict(int)
    for lab, n in zip(arms, inj):
        N[str(lab)] += n
    if ds not in bases:
        continue
    B = bases[ds]
    obs, noN = [], 0
    for r in read_csv(res_csvs[0]):
        L, tok, q, rep = fl(r.get('total_latency_s')), fl(r.get('generated_tokens')), r.get('question_id'), r.get('execution_number')
        if L is None or not q:
            continue
        exp = B.expect(q, tok)
        if exp is None:
            print('  (domanda %s non presente nella baseline)' % q)
            continue
        n = N.get(str(rep), 0)
        if n == 0:
            noN += 1
            continue
        dT = L - exp
        obs.append({'dataset': ds, 'd_s': d, 'fault': fault, 'rep': rep, 'q': q, 'N': n, 'tokens': tok,
                    'lat': round(L, 3), 'attesa': round(exp, 3), 'dT': round(dT, 3), 'delta': round(dT / (n * d), 3)})
    obs_all.extend(obs)
    nobs = len(obs)
    deltas = [o['delta'] for o in obs]
    qs = {o['q'] for o in obs}
    sN = sum(o['N'] for o in obs)
    sdT = sum(o['dT'] for o in obs)
    se = statistics.stdev(deltas) / math.sqrt(nobs) if nobs > 1 else None
    seb = (B.se(next(iter(qs))) / (d * (sN / nobs))) if nobs and len(qs) == 1 else None
    summ.append({
        'dataset': ds, 'd_s': d, 'fault': fault, 'rip_ok': ends, 'rip_fail': fails, 'obs': nobs,
        'senza_inj': noN, 'N_medio': round(sN / nobs, 2) if nobs else '',
        'dT_medio_s': round(sdT / nobs, 2) if nobs else '',
        'delta_media': round(statistics.mean(deltas), 2) if nobs else '',
        'delta_SE': round(se, 3) if se is not None else '',
        'delta_SE_tot': round(math.sqrt(se ** 2 + seb ** 2), 3) if se is not None and seb is not None else '',
        'dT_ctrl': round(ctrl[ds][0], 2) if ds in ctrl else '',
        'delta_corr': round(statistics.mean(deltas) - ctrl[ds][0] / (d * sN / nobs), 2) if (ds in ctrl and nobs) else '',
        'delta_corr_SE': round(math.sqrt(se ** 2 + (ctrl[ds][1] / (d * sN / nobs)) ** 2), 3) if (ds in ctrl and se is not None) else '',
    })

if not summ:
    sys.exit('Niente da riportare.')
print()
hdr = ('dataset', 'd_s', 'fault', 'rip_ok', 'rip_fail', 'obs', 'senza_inj', 'N_medio', 'dT_medio_s', 'delta_media', 'delta_SE', 'delta_SE_tot', 'dT_ctrl', 'delta_corr', 'delta_corr_SE')
w = [max(len(h), 8) for h in hdr]
w[2] = max(w[2], 24)
print('  '.join(h.ljust(w[i]) for i, h in enumerate(hdr)))
for r in summ:
    print('  '.join(str(r[h]).ljust(w[i]) for i, h in enumerate(hdr)))
if a.dettaglio:
    print()
    for o in obs_all:
        print(o['dataset'], o['d_s'], o['fault'], 'rep', o['rep'], 'N', o['N'], 'tok', o['tokens'], 'lat', o['lat'], 'attesa', o['attesa'], 'dT', o['dT'], 'delta', o['delta'])
os.makedirs(a.out, exist_ok=True)
with open(os.path.join(a.out, 'riepilogo_q1.csv'), 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
    wr.writeheader(); wr.writerows(summ)
if obs_all:
    with open(os.path.join(a.out, 'osservazioni_q1.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(obs_all[0].keys()))
        wr.writeheader(); wr.writerows(obs_all)
print('\nScritti: riepilogo_q1.csv e osservazioni_q1.csv in ' + a.out)
