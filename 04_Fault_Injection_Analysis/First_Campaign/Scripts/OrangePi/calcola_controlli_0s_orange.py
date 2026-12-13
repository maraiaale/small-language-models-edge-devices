#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Collect Orange Pi none_q1 controls at 0 s.

Use campaign-specific controls rather than historical baselines.
Compute missing NLP metrics with the shared scoring pipeline.
"""
from __future__ import annotations
import argparse
import csv
import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace
import pandas as pd

REPO = Path(__file__).resolve().parents[4]
ROOT = REPO / '04_Fault_Injection_Analysis' / 'First_Campaign' / 'Results' / 'OrangePi' / 'Scoring'
RAW = REPO / '03_Fault_Injection' / 'First_Campaign' / 'OrangePi' / 'Raw_Results'
TESI = REPO
OUT = REPO / 'Generated_Results' / 'First_Campaign' / 'OrangePi' / 'CONTROLLO_0S'
QIDS = {'asqa':'7204208827008494698', 'squad':'571ce9bddd7acb1400e4c1a2'}
DSDIR = {'asqa':'asqa', 'squad':'squad2'}
MODELS = {
    'Qwen 2.5 7B': RAW/'qwen2.5-7b-instruct'/'inj_orange',
    'Mistral 7B': RAW/'mistral-7b-instruct-v0.3'/'dati_mistral_2026-11-18'/'inj_orange'
}
ANS = ('candidate','generated_response','generated_text','response_text','response','output_text','answer_text','model_answer')
TIMES = {
    'ttft_s':('ttft_s','ttft','time_to_first_token_s'),
    'tgs_tokens_s':('tgs_tokens_s','tgs','tokens_per_second','tgs_token_s'),
    'total_latency_s':('total_latency_s','total_latency','latency_s','total_time_s'),
    'generated_tokens':('generated_tokens','tokens_generated','num_generated_tokens')
}

def value(row, keys):
    keys_lower={str(k).strip().lower():k for k in row}
    for name in keys:
        k=keys_lower.get(name)
        if k is None: continue
        z=str(row.get(k) or '').strip()
        if z.lower() not in ('','nan','none','null'):return z
    return ''

def files_for(folder):
    res=folder/'results'
    if not res.is_dir():return []
    top=list(res.glob('*.csv'))
    if top:
        preferred=[p for p in top if 'temp_0.3' in p.name.lower() or 'temp_0_3' in p.name.lower()]
        return sorted(preferred or top)
    rep=list((res/'rep_csv').glob('*.csv'))
    return sorted(rep or res.rglob('*.csv'))

def csvrows(path):
    with path.open('r',encoding='utf-8-sig',errors='replace',newline='') as h:
        head=h.readline();h.seek(0)
        return list(csv.DictReader(h, delimiter=';' if head.count(';') > head.count(',') else ','))

def gold():
    candidates=[ROOT/'analisi_fault_q1'/'metriche'/'baseline_domande_fi_verificata.csv',
                ROOT/'fi_analysis'/'baseline_domande_fi_verificata.csv']
    p=next((x for x in candidates if x.is_file()),None)
    if p is None:raise FileNotFoundError('Gold ASQA/SQuAD non trovato: baseline_domande_fi_verificata.csv')
    d=pd.read_csv(p,dtype=str,keep_default_na=False,encoding='utf-8-sig')
    out={}
    for ds,qid in QIDS.items():
        sub=d[(d.dataset.str.lower()==ds)&(d.question_id==qid)]
        if sub.empty:raise ValueError('Riferimenti gold assenti per '+ds)
        rr=sub.iloc[0].get('references_json',''); qq=sub.iloc[0].get('qa_pairs_json','')
        if not isinstance(json.loads(rr),list) or not json.loads(rr):raise ValueError('References non valide '+ds)
        if ds=='asqa' and not isinstance(json.loads(qq),list):raise ValueError('QA pairs ASQA non valide')
        out[ds]=(rr,qq)
    return out

def extract():
    refs=gold(); rows=[]; inventory=[]
    for model,root in MODELS.items():
        for ds,qid in QIDS.items():
            dsroot=root/DSDIR[ds]/'0s'
            # Use none_q1 controls only; exclude smoke and post runs.
            chosen=dsroot/'none_q1'/'t0.3_10rep'
            sources=files_for(chosen)
            seen={}; exclusions=[]
            for file in sources:
                for index,r in enumerate(csvrows(file),1):
                    ans=value(r,ANS)
                    if not ans:exclusions.append('RISPOSTA_VUOTA');continue
                    found_qid=value(r,('question_id','questionid','qid','fi_question_id'))
                    if found_qid.endswith('.0'):found_qid=found_qid[:-2]
                    if found_qid and found_qid!=qid:exclusions.append('QUESTION_ID_DIVERSO');continue
                    repstr=value(r,('execution_number','rep','rep_number','run_number'))
                    if not repstr:
                        m=re.search(r'rep[_-]?(\d+)',str(file.relative_to(chosen)),re.I)
                        repstr=m.group(1) if m else ''
                    try:rep=int(float(repstr))
                    except (ValueError,TypeError):exclusions.append('REP_NON_IDENTIFICATA');continue
                    if rep not in range(1,11):exclusions.append('REP_FUORI_RANGE');continue
                    if rep in seen:
                        if ans != seen[rep]['candidate']:exclusions.append('DUPLICATA_CONFLITTUALE')
                        continue
                    entry=dict(source_type='control',dataset=ds,model=model,target='baseline',
                        delay_seconds=0.,execution_number=rep,rep=rep,
                        execution_id=f'orange_0s_{ds}_{model.replace(" ","_")}_{rep}',
                        question_id=qid,candidate=ans,
                        references_json=refs[ds][0],qa_pairs_json=refs[ds][1],
                        control='none_q1',campagna_controllo=str(chosen),source_csv=str(file))
                    for met,aliases in TIMES.items():entry[met]=value(r,aliases)
                    seen[rep]=entry
            rows.extend(seen[x] for x in sorted(seen))
            inventory.append(dict(board='Orange Pi 5 Plus', dataset=ds, model=model,
                controllo='0s/none_q1/t0.3_10rep',path=str(chosen),n_file=len(sources),
                n_risposte=len(seen),rep=', '.join(map(str,sorted(seen))),
                numero_esclusioni=len(exclusions),motivi=';'.join(exclusions[:15]),
                status='COMPLETO' if len(seen)==10 else 'INCOMPLETO'))
            print(f'{ds} | {model} | controllo 0s: {len(seen)}/10 risposte | {chosen}',flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    d=pd.DataFrame(rows)
    d.to_csv(OUT/'RISPOSTE_CONTROLLO_0S.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(inventory).to_csv(OUT/'INVENTARIO_CONTROLLO_0S.csv',index=False,encoding='utf-8-sig')
    if d.empty:raise RuntimeError('Nessun 0s/none_q1 trovato: grafici di controllo non generabili')
    return d

def valid_scored(frame):
    path=OUT/'metriche_controlli_0s.csv'
    if not path.is_file():return False
    try: saved=pd.read_csv(path,low_memory=False)
    except Exception:return False
    if not {'dataset','model','rep','candidate'}.issubset(saved):return False
    if len(saved)!=len(frame):return False
    for _,r in frame.iterrows():
        sub=saved[(saved['dataset']==r['dataset']) & (saved['model']==r['model']) & (pd.to_numeric(saved['rep'],errors='coerce')==r['rep'])]
        if len(sub)!=1 or str(sub.iloc[0]['candidate'])!=str(r['candidate']):return False
        required=('rouge1','rougeL','bertscore_f1', 'disambig_f1' if r['dataset']=='asqa' else 'token_f1')
        if any(k not in sub or pd.isna(pd.to_numeric(sub.iloc[0][k],errors='coerce')) for k in required):return False
    return True

def score(frame):
    if valid_scored(frame):
        print('Metriche 0s gia calcolate per le stesse risposte: riutilizzo cache.',flush=True)
        return
    helper=Path(__file__).resolve().parents[3]/'Common'/'metriche_originali_riuso.py'
    if not helper.is_file():raise FileNotFoundError('Manca metriche_originali_riuso.py accanto a questo script')
    spec=importlib.util.spec_from_file_location('original_scoring_0s',helper)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    args=SimpleNamespace(pipeline=Path(__file__).resolve().parents[4]/'02_Baseline'/'Analysis'/'calcola_metriche_baseline.py',
        qa_model=Path(__file__).resolve().parents[4]/'02_Baseline'/'Analysis'/'asqa_official'/'roberta-squad',
        bert_model='roberta-large',device='cpu',batch_size=8,skip_bert=False,skip_qa=False)
    # Build the reference distribution from control runs only.
    _,scored=module.score_all(frame.iloc[0:0].copy(),frame,args,OUT/'SCORING_CACHE')
    scored.to_csv(OUT/'metriche_controlli_0s.csv',index=False,encoding='utf-8-sig')
    print('Metriche controllo 0s calcolate:',len(scored),flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--scan-only',action='store_true')
    a=ap.parse_args()
    d=extract()
    if not a.scan_only:score(d)

if __name__=='__main__':main()
