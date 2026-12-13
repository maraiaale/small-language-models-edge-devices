#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Score second-campaign Orange Pi IRQ responses.

Reuse the baseline scoring pipeline.
Keep models, datasets, IRQ targets, configurations and repetitions
separate. Missing results do not establish kernel panics.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

CANDIDATES = ('candidate', 'generated_response', 'generated_text', 'response_text',
              'response', 'output_text', 'answer_text', 'model_answer')
QID_FIELDS = ('question_id', 'questionid', 'qid', 'fi_question_id')
REP_FIELDS = ('execution_number', 'rep', 'rep_number', 'run_number', 'repetition')
TIME_FIELDS = {
    'ttft_s': ('ttft_s', 'ttft', 'time_to_first_token_s'),
    'tgs_tokens_s': ('tgs_tokens_s', 'tgs', 'tokens_per_second', 'tgs_token_s'),
    'total_latency_s': ('total_latency_s', 'total_latency', 'latency_s', 'total_time_s'),
    'generated_tokens': ('generated_tokens', 'num_generated_tokens', 'tokens_generated'),
}
TARGET_RE = re.compile(r'^(rknpu_irq_core[012])_(f\d+(?:p\d+)?|g\d+(?:p\d+)?|p\d+|q1)$', re.I)


def arguments():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[3]/'03_Fault_Injection'/'Second_Campaign'/'OrangePi'/'Raw_Results',
                    help='Cartella seconda_fi_irq_orange')
    ap.add_argument('--scan-only', action='store_true', help='Inventario e input, senza valutatori NLP')
    ap.add_argument('--score', action='store_true', help='Calcola tutte le metriche con cache incrementale')
    ap.add_argument('--device', default='auto', help='auto, cuda:0 o cpu')
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--skip-bert', action='store_true', help='Diagnostica: non calcolare BERTScore')
    ap.add_argument('--skip-qa', action='store_true', help='Diagnostica: non calcolare Disambig-F1/EM')
    ap.add_argument('--only-model', choices=['qwen', 'mistral', 'both'], default='both')
    return ap.parse_args()


def get(row, names):
    lower = {str(k).strip().lower(): k for k in row if k is not None}
    for name in names:
        key = lower.get(name)
        if key is not None:
            val = str(row[key] if row[key] is not None else '').strip()
            if val and val.lower() not in ('none', 'nan', 'null'):
                return val
    return ''


def read_csv_file(path):
    with path.open('r', encoding='utf-8-sig', errors='replace', newline='') as f:
        first = f.readline()
        f.seek(0)
        delim = ';' if first.count(';') > first.count(',') else ','
        reader = csv.DictReader(f, delimiter=delim)
        if not reader.fieldnames:
            return []
        return list(reader)


def source_files(camp):
    res = camp / 'results'
    if not res.is_dir():
        return [], 'RISULTATI_ASSENTI'
    files = sorted(res.glob('*.csv'))
    if files:
        temp_files = [p for p in files if re.search(r'(?:temp|t)[_\-]0(?:\.|_)3(?=\D|$)',p.stem,re.I)]
        # Exclude files from other temperatures.
        if temp_files:
            return temp_files, 'AGGREGATO_TEMP_0_3'
        tagged = [p for p in files if 'temp_' in p.stem.lower()]
        if tagged:
            return [], 'TEMPERATURA_0_3_NON_TROVATA'
        return files, 'AGGREGATO_SENZA_TEMP_NEL_NOME'
    parts = sorted((res / 'rep_csv').glob('*.csv'))
    return (parts, 'CSV_PER_RIPETIZIONE') if parts else ([], 'CSV_NON_TROVATO')


def campaign_paths(root, filter_model):
    specs = [
        ('Mistral 7B', 'mistral', root/'mistral_fi_irq_punti'/'mistral_fi_irq_punti'),
        ('Qwen 2.5 7B', 'qwen', root/'qwen_fi_irq_punti'/'qwen_fi_irq_punti'/'inj_orange'),
    ]
    for model, code, base in specs:
        if filter_model not in ('both', code):
            continue
        for ds, folder in (('asqa','asqa'), ('squad','squad2')):
            parent = base/folder if code == 'mistral' else base/folder/'25s'
            if not parent.is_dir():
                yield model, ds, '', '', None, 'CARTELLA_DATASET_ASSENTE', str(parent)
                continue
            for folderpath in sorted(parent.iterdir()):
                if not folderpath.is_dir():
                    continue
                match = TARGET_RE.fullmatch(folderpath.name)
                if not match:
                    continue
                target, config = match.group(1).lower(), match.group(2).lower()
                camp = folderpath/'t0.3_10rep'
                if not camp.is_dir():
                    yield model, ds, target, config, None, 'CAMPAGNA_10REP_ASSENTE', str(camp)
                else:
                    yield model, ds, target, config, camp, '', str(camp)


def validated_gold(path):
    if not path.is_file():
        raise FileNotFoundError(f'File gold assente: {path}')
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    for ds in ('asqa', 'squad'):
        item = data[ds]
        assert isinstance(item['question_id'], str) and item['question_id']
        assert isinstance(item['references'], list) and len(item['references']) > 0
        assert all(isinstance(ref, str) and ref.strip() for ref in item['references'])
        if ds == 'asqa':
            assert isinstance(item['qa_pairs'], list) and len(item['qa_pairs']) > 0
    return data


def extract_campaign(model, dataset, target, config, camp, gold):
    paths, source_kind = source_files(camp)
    qid_expected = gold[dataset]['question_id']
    valid = {}
    notes = []
    seen_qid = 0
    raw_count = 0
    for path in paths:
        try:
            rows = read_csv_file(path)
        except Exception as ex:
            notes.append(f'CSV_NON_LEGGIBILE:{path.name}:{type(ex).__name__}')
            continue
        for row_idx, row in enumerate(rows, 1):
            raw_count += 1
            answer = get(row, CANDIDATES)
            row_qid = get(row, QID_FIELDS)
            if row_qid.endswith('.0'):
                row_qid = row_qid[:-2]
            if row_qid:
                seen_qid += 1
                if row_qid != qid_expected:
                    notes.append(f'ID_DIFFERENTE:{path.name}:{row_idx}:{row_qid}')
                    continue
            if not answer:
                notes.append(f'RISPOSTA_VUOTA:{path.name}:{row_idx}')
                continue
            raw_rep = get(row, REP_FIELDS)
            if raw_rep:
                try:
                    rep = int(float(raw_rep))
                except ValueError:
                    rep = None
            else:
                match_rep = re.search(r'rep[_\-]?(\d+)',path.stem,re.I)
                rep = int(match_rep.group(1)) if match_rep else None
                if rep is None and len(paths) == 1 and len(rows) == 10:
                    rep = row_idx
                    notes.append('INDICE_RIPETIZIONE_DA_ORDINE_AGGREGATO')
                elif rep is None and len(paths) == 1 and len(rows) == 1:
                    rep = 1
                    notes.append('INDICE_RIPETIZIONE_INFERITO_DA_CSV_SINGOLO')
            if rep is None or not 1 <= rep <= 10:
                notes.append(f'REP_NON_VALIDA:{path.name}:{row_idx}')
                continue
            if rep in valid:
                # Report duplicate records for review.
                notes.append(f'REP_DUPLICATA:{rep}:{path.name}:{row_idx}')
                valid[rep] = None
                continue
            exid = f"irq2_{'mistral' if model.startswith('Mistral') else 'qwen'}_{dataset}_{target}_{config}_rep{rep}"
            data = dict(
                source_type='fi', dataset=dataset, model=model, target=target,
                configurazione=config, nome_campagna=f'{target}_{config}',
                delay_seconds='25' if model.startswith('Qwen') else '',
                delay_verificato='DA_PERCORSO_25S' if model.startswith('Qwen') else 'DA_VERIFICARE_NEI_LOG',
                execution_number=rep, execution_id=exid, question_id=qid_expected,
                question_id_verificato='SI_CSV' if row_qid else 'DA_CARTELLA_E_GOLD_Q1',
                candidate=answer, references_json=json.dumps(gold[dataset]['references'],ensure_ascii=False),
                qa_pairs_json=json.dumps(gold[dataset].get('qa_pairs',[]),ensure_ascii=False) if dataset=='asqa' else '',
                control='', source_csv=str(path), row_in_file=row_idx,
            )
            for name,aliases in TIME_FIELDS.items():
                data[name] = get(row, aliases)
            valid[rep] = data
    rows_out = [valid[k] for k in sorted(valid) if valid[k] is not None]
    return rows_out, dict(
        model=model,dataset=dataset,target=target,configurazione=config,
        nome_campagna=f'{target}_{config}',percorso=str(camp),
        tipo_csv=source_kind,n_file_csv=len(paths),n_righe_originali=raw_count,
        n_id_domanda_espliciti=seen_qid,n_risposte_valide=len(rows_out),
        ripetizioni_valide=';'.join(map(str,sorted([k for k in valid if valid[k] is not None]))),
        note=' | '.join(sorted(set(notes))[:30]),
        stato='OK_10_RISPOSTE' if len(rows_out)==10 and not any('DUPLICATA' in n for n in notes) else 'DA_VERIFICARE',
    )


def gather(root, gold, out, model_filter):
    import pandas as pd
    points, inventory = [], []
    for model, ds, target, config, camp, err, loc in campaign_paths(root,model_filter):
        if camp is None:
            inventory.append(dict(model=model,dataset=ds,target=target,configurazione=config,
                         nome_campagna=f'{target}_{config}',percorso=loc,tipo_csv=err,
                         n_file_csv=0,n_righe_originali=0,n_id_domanda_espliciti=0,
                         n_risposte_valide=0,ripetizioni_valide='',note=err,stato='DA_VERIFICARE'))
            continue
        group, stat = extract_campaign(model,ds,target,config,camp,gold)
        points.extend(group)
        inventory.append(stat)
    if not inventory:
        raise RuntimeError('Nessuna campagna IRQ trovata. Verifica --root e cartelle Qwen/Mistral.')
    out.mkdir(parents=True,exist_ok=True)
    inv = pd.DataFrame(inventory)
    inv.to_csv(out/'INVENTARIO_SECONDA_CAMPAGNA.csv',index=False,encoding='utf-8-sig')
    result = pd.DataFrame(points)
    if not result.empty and result.execution_id.duplicated().any():
        raise RuntimeError('execution_id duplicati: interrompo per evitare score inesatto')
    result.to_csv(out/'INPUT_SCORING_SECONDA_CAMPAGNA.csv',index=False,encoding='utf-8-sig')
    print('\n=== INVENTARIO SECONDA CAMPAGNA ===')
    print(inv.groupby(['model','dataset','stato'],dropna=False).agg(
        campagne=('nome_campagna','size'), risposte=('n_risposte_valide','sum')).to_string())
    print('Righe valide totali:',len(result))
    print('Campagne da verificare:',int((inv.stato!='OK_10_RISPOSTE').sum()))
    print('Inventario:',out/'INVENTARIO_SECONDA_CAMPAGNA.csv')
    print('Input:',out/'INPUT_SCORING_SECONDA_CAMPAGNA.csv')
    print('NOTA: cartelle e risposte NON certificano la riuscita dell iniezione. Consultare i log.')
    return result, inv


def summarize(scored, out):
    import numpy as np
    import pandas as pd
    metric_names = ['rouge1','rouge2','rougeL','rougeLsum','bertscore_precision',
        'bertscore_recall','bertscore_f1','disambig_f1','disambig_em',
        'exact_match','token_f1','ttft_s','tgs_tokens_s','total_latency_s','generated_tokens']
    records=[]
    for keys, sub in scored.groupby(['model','dataset','target','configurazione'],dropna=False,sort=True):
        for metric in metric_names:
            if metric not in sub.columns: continue
            series = pd.to_numeric(sub[metric],errors='coerce').dropna()
            series = series[np.isfinite(series)]
            if series.empty:continue
            records.append(dict(zip(['model','dataset','target','configurazione'],keys)) |
               dict(metrica=metric,n=len(series),media=float(series.mean()),
                    mediana=float(series.median()),minimo=float(series.min()),
                    q1=float(series.quantile(.25)),q3=float(series.quantile(.75)),
                    iqr=float(series.quantile(.75)-series.quantile(.25)),
                    massimo=float(series.max()),dev_std=float(series.std(ddof=1)) if len(series)>1 else None))
    summary = pd.DataFrame(records)
    summary.to_csv(out/'RIEPILOGO_METRICHE_SECONDA_CAMPAGNA.csv',index=False,encoding='utf-8-sig')
    return summary


def main():
    args=arguments()
    if not args.scan_only and not args.score:
        raise SystemExit('Seleziona --scan-only oppure --score')
    if args.batch_size<1:raise SystemExit('--batch-size deve essere >=1')
    root=args.root.expanduser().resolve()
    out=Path(__file__).resolve().parents[3]/'Generated_Results'/'Second_Campaign'/'Metrics'
    gold=validated_gold(Path(__file__).with_name('gold_domande_fi_verificato.json'))
    rows,inv=gather(root,gold,out,args.only_model)
    if args.scan_only:
        return
    if rows.empty:
        raise SystemExit('Nessuna risposta valida; verifica prima INVENTARIO_SECONDA_CAMPAGNA.csv')
    import pandas as pd
    helper=Path(__file__).resolve().parents[2]/'Common'/'metriche_originali_riuso.py'
    spec=importlib.util.spec_from_file_location('metriche_originali_riuso',helper)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pipeline=Path(__file__).resolve().parents[3]/'02_Baseline'/'Analysis'/'calcola_metriche_baseline.py'
    if not pipeline.is_file():
        raise FileNotFoundError(pipeline)
    qa_path=Path(__file__).resolve().parents[3]/'02_Baseline'/'Analysis'/'asqa_official'/'roberta-squad'
    device=args.device
    if device=='auto':
        import torch
        device='cuda:0' if torch.cuda.is_available() else 'cpu'
    if not args.skip_qa and not qa_path.is_dir():
        raise SystemExit(f'Checkpoint ASQA non trovato: {qa_path}. Non inventare Disambig-F1. Per diagnostica usa --skip-qa.')
    opts=SimpleNamespace(pipeline=pipeline,qa_model=qa_path,bert_model='roberta-large',
        device=device,batch_size=args.batch_size,skip_bert=args.skip_bert,skip_qa=args.skip_qa)
    print('Pipeline:',pipeline)
    print('Device:',device)
    print('BERTScore: roberta-large, no rescaling; Disambig: roberta-squad')
    # Resume scoring from the incremental cache.
    empty=rows.iloc[:0].copy()
    scored,_ = module.score_all(rows,empty,opts,out)
    final=out/'METRICHE_DETTAGLIO_SECONDA_CAMPAGNA.csv'
    scored.to_csv(final,index=False,encoding='utf-8-sig')
    summaries=summarize(scored,out)
    note = [
        'SECONDA CAMPAGNA IRQ Orange Pi: metriche NLP calcolate dalla stessa pipeline baseline.',
        'ASQA/SQuAD: gold originali verificati; un quesito per dataset.',
        'Configurazioni f/g/p/q1 mantenute con il nome originale; non interpretate come durata.',
        'Per Qwen percorso 25s; per Mistral la durata non si deduce dal percorso e va verificata nei log.',
        't0.3_10rep indica temperatura 0.3 e dieci ripetizioni, non un ritardo di 0.3 s.',
        'Qualunque risposta valida nel CSV NON prova l avvenuta fault injection.',
        'Gli esiti KP NON vengono dedotti dalle assenze nel CSV.',
        'Righe valutate: '+str(len(scored)),
        'Riepilogo: '+str(len(summaries))+' righe',
        'BERTScore saltato: '+str(args.skip_bert),
        'Disambig saltato: '+str(args.skip_qa),
    ]
    (out/'LEGGIMI_RISULTATI.txt').write_text('\n'.join(note)+'\n',encoding='utf-8')
    print('\nMETRICHE CALCOLATE:',final)
    print('RIEPILOGO:',out/'RIEPILOGO_METRICHE_SECONDA_CAMPAGNA.csv')

if __name__=='__main__':
    main()
