#!/usr/bin/env python3

# analizza_output.py - analisi degli OUTPUT generati sotto guasto temporale.
# Sola lettura. Scorre TUTTE le campagne (tutti i target, 2 dataset, 2 modelli,
# tutti i ritardi) e, confrontando ogni risposta con la baseline della STESSA
# domanda, segnala per ogni ripetizione:
#   - troncata:   generated_tokens >= max (64 SQuAD2 / 768 ASQA)
#   - lingua:     script non latino, o testo che non sembra inglese
#   - divergente: poca somiglianza col testo della baseline (possibile
#                 corruzione del calcolo). La soglia e' AUTO-CALIBRATA sulla
#                 variabilita' interna della baseline (SQuAD2 e' quasi
#                 deterministico -> soglia alta; ASQA varia -> soglia bassa).
# Ipotesi di riferimento: un ritardo puro non cambia i token prodotti, quindi
# le risposte sotto guasto dovrebbero coincidere con la baseline. Ogni anomalia
# e' il segnale che il guasto ha toccato anche la correttezza, non solo la latenza.
#
# Uso:
#   python3 -I analizza_output.py --root ~/maraia/fault_injection \
#           --baseline-root ~/maraia/baseline_gpu [--max-esempi 40] [--out DIR]

import argparse
import csv
import glob
import os
import re
import statistics
import sys
from collections import defaultdict

csv.field_size_limit(10 ** 9)

MAX_TOK = {'squad2': 64, 'asqa': 768}
# parole-funzione inglesi molto comuni: se un testo lungo non ne ha quasi, forse non e' inglese
EN_WORDS = set('the a an of to in and or is are was were be been being that this these those it its he she '
               'they we you i on for with as by at from not no yes but if then than which who what when where '
               'there their his her our your my have has had do does did will would can could should'.split())
# intervalli di script non latini (cirillico, greco, CJK, hiragana/katakana, hangul, arabo, ebraico, devanagari)
NONLATIN = [(0x0370, 0x03FF), (0x0400, 0x04FF), (0x0590, 0x05FF), (0x0600, 0x06FF),
            (0x0900, 0x097F), (0x3040, 0x30FF), (0x3400, 0x9FFF), (0xAC00, 0xD7AF)]


def parole(t):
    return re.findall(r"[a-zA-Z0-9']+", (t or '').lower())


def jaccard(a, b):
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


def non_latin_ratio(t):
    lett = [c for c in (t or '') if c.isalpha()]
    if not lett:
        return 0.0
    nl = sum(1 for c in lett if any(lo <= ord(c) <= hi for lo, hi in NONLATIN))
    return nl / len(lett)


def forse_non_inglese(t):
    w = parole(t)
    if len(w) < 12:
        return False  # troppo corto per decidere
    if non_latin_ratio(t) > 0.30:
        return True
    frac_en = sum(1 for x in w if x in EN_WORDS) / len(w)
    return frac_en < 0.03


def leggi_righe(camp):
    """Read result CSVs and deduplicate by execution_id."""
    righe = {}
    for f in sorted(glob.glob(os.path.join(camp, 'results', '**', '*.csv'), recursive=True)):
        try:
            rd = csv.DictReader(open(f, newline='', encoding='utf-8', errors='replace'))
            for r in rd:
                k = r.get('execution_id') or (r.get('question_id', ''), r.get('execution_number', ''), f)
                righe[k] = r
        except Exception:
            continue
    return list(righe.values())


def baseline_per_modello(baseline_root, modello):
    """Group baseline responses, token counts and thresholds by dataset and question."""
    chiave = 'qwen' if 'qwen' in modello else ('mistral' if 'mistral' in modello else modello.split('-')[0])
    out = {}
    for ds, sub in (('squad2', 'baseline_squad'), ('asqa', 'baseline_asqa')):
        fs = glob.glob(os.path.join(baseline_root, sub, 'results', chiave + '*', '*temp_0.3.csv'))
        perq = defaultdict(lambda: {'cands': [], 'toks': []})
        for f in fs:
            try:
                for r in csv.DictReader(open(f, newline='', encoding='utf-8', errors='replace')):
                    qid = r.get('question_id')
                    if not qid:
                        continue
                    perq[qid]['cands'].append(parole(r.get('candidate')))
                    try:
                        perq[qid]['toks'].append(int(float(r.get('generated_tokens'))))
                    except (TypeError, ValueError):
                        pass
            except Exception:
                continue
        # soglia auto-calibrata: per ogni rep baseline, max jaccard verso le ALTRE; prendo il minimo (meno 0.05)
        for qid, d in perq.items():
            cs = d['cands']
            sims = []
            for i, a in enumerate(cs):
                altri = [jaccard(a, b) for j, b in enumerate(cs) if j != i]
                if altri:
                    sims.append(max(altri))
            d['soglia'] = (min(sims) - 0.05) if sims else 0.5
        out[ds] = perq
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.expanduser('~/maraia/fault_injection'))
    ap.add_argument('--baseline-root', default=os.path.expanduser('~/maraia/baseline_gpu'))
    ap.add_argument('--modelli', default='qwen2.5-7b-instruct,mistral-7b-instruct')
    ap.add_argument('--max-esempi', type=int, default=40)
    ap.add_argument('--out', default=os.getcwd())
    a = ap.parse_args()

    riepilogo = []     # (modello, dataset, ritardo, target, nrep, ntronc, nling, ndiv)
    esempi = []        # righe anomale dettagliate
    tot_rep = 0

    for modello in a.modelli.split(','):
        base = baseline_per_modello(a.baseline_root, modello)
        camps = sorted(glob.glob(os.path.join(a.root, modello, 'inj_orin', '*', '*', '*', 't0.3_*rep')))
        for camp in camps:
            parti = camp.split('/inj_orin/')[1].split('/')
            dataset, ritardo, target = parti[0], parti[1], parti[2]
            if dataset not in MAX_TOK:
                continue
            righe = leggi_righe(camp)
            if not righe:
                continue
            maxtok = MAX_TOK[dataset]
            ntronc = nling = ndiv = 0
            for r in righe:
                tot_rep += 1
                cand = r.get('candidate') or ''
                qid = r.get('question_id', '')
                try:
                    tok = int(float(r.get('generated_tokens')))
                except (TypeError, ValueError):
                    tok = -1
                flags = []
                if tok >= maxtok:
                    ntronc += 1; flags.append('TRONCATA(%d)' % tok)
                if forse_non_inglese(cand):
                    nling += 1; flags.append('LINGUA')
                bq = base.get(dataset, {}).get(qid)
                sim = None
                if bq and bq['cands']:
                    wc = parole(cand)
                    sim = max(jaccard(wc, b) for b in bq['cands'])
                    if sim < bq['soglia']:
                        ndiv += 1; flags.append('DIVERGENTE(sim=%.2f<%.2f)' % (sim, bq['soglia']))
                if flags:
                    vicino = ''
                    if bq and bq['cands']:
                        # candidato baseline piu' simile, in testo (ricostruito dalle parole: solo per confronto rapido)
                        vicino = ' '.join(max(bq['cands'], key=lambda b: jaccard(parole(cand), b))[:25])
                    esempi.append((modello, dataset, ritardo, target,
                                   r.get('execution_number', '?'), ';'.join(flags),
                                   cand.replace('\n', ' ')[:220], vicino[:160]))
            riepilogo.append((modello, dataset, ritardo, target, len(righe), ntronc, nling, ndiv))

    # ---- stampa ----
    print('Ripetizioni analizzate:', tot_rep)
    print('\n== Campagne con almeno un\'anomalia (modello dataset ritardo target: nrep tronc lingua diverg) ==')
    anom = [x for x in riepilogo if (x[5] + x[6] + x[7]) > 0]
    for x in sorted(anom):
        print('  %-22s %-7s %-4s %-32s  nrep=%-3d tronc=%-2d lingua=%-2d diverg=%-2d'
              % (x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]))
    if not anom:
        print('  NESSUNA anomalia: tutte le risposte sotto guasto coincidono con la baseline',
              '(nei limiti della variabilita\' a T=0.3), nessuna troncatura ne\' cambio lingua.')

    print('\n== Totali per tipo ==')
    print('  campagne totali:', len(riepilogo),
          ' con troncature:', sum(1 for x in riepilogo if x[5]),
          ' con lingua:', sum(1 for x in riepilogo if x[6]),
          ' con divergenze:', sum(1 for x in riepilogo if x[7]))

    print('\n== Esempi (max %d) ==' % a.max_esempi)
    for e in esempi[:a.max_esempi]:
        print('  [%s %s %s %s rip %s] %s' % (e[0], e[1], e[2], e[3], e[4], e[5]))
        print('     out : %s' % e[6])
        if e[7]:
            print('     base: %s' % e[7])

    # CSV completo
    outp = os.path.join(a.out, 'anomalie_output.csv')
    with open(outp, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['modello', 'dataset', 'ritardo', 'target', 'execution_number', 'flags', 'candidate', 'baseline_vicino'])
        w.writerows(esempi)
    rp = os.path.join(a.out, 'riepilogo_output.csv')
    with open(rp, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['modello', 'dataset', 'ritardo', 'target', 'nrep', 'troncate', 'lingua', 'divergenti'])
        w.writerows(sorted(riepilogo))
    print('\nScritti:', rp, 'e', outp)


if __name__ == '__main__':
    main()
