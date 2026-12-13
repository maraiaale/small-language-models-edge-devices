#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Score Mistral single-question runs on Orange Pi.

Include delays of 0, 0.5, 3 and 25 s.
Exclude incomplete 65 s stall1b campaigns from numeric metrics.
Record an inventory for separate injection verification.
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
MROOT = (RAW/'mistral-7b-instruct-v0.3'/
         'dati_mistral_2026-11-18'/'inj_orange')
OUT = REPO/'Generated_Results'/'First_Campaign'/'OrangePi'/'SCORING_MISTRAL'
QIDS = {'asqa':'7204208827008494698','squad':'571ce9bddd7acb1400e4c1a2'}
DSDIR = {'asqa':'asqa','squad':'squad2'}
TARGETS = ['drm_open','rknpu_gem_mmap','rknpu_gem_create_ioctl',
           'rknpu_gem_map_ioctl','rknpu_irq_core0','rknpu_irq_core1',
           'rknpu_irq_core2','rknpu_submit_ioctl','rknpu_gem_sync_ioctl',
           'rknpu_gem_destroy_ioctl']
CAND = ('candidate','generated_response','generated_text','response_text',
        'response','output_text','answer_text','model_answer')
TIMING = {
 'ttft_s':('ttft_s','ttft','time_to_first_token_s'),
 'tgs_tokens_s':('tgs_tokens_s','tgs','tokens_per_second','tgs_token_s'),
 'total_latency_s':('total_latency_s','total_latency','latency_s','total_time_s'),
 'generated_tokens':('generated_tokens','num_generated_tokens','tokens_generated'),
}


def csv_rows(p):
 try:
  with p.open('r',encoding='utf-8-sig',errors='replace',newline='') as f:
   head=f.readline();f.seek(0)
   delim=';' if head.count(';')>head.count(',') else ','
   return list(csv.DictReader(f,delimiter=delim))
 except (OSError,csv.Error):return []


def val(r,keys):
 kmap={str(k).strip().lower():k for k in r}
 for k in keys:
  if k in kmap:
   v=str(r[kmap[k]] or '').strip()
   if v.lower() not in ('','nan','none','null'):
    return v
 return ''


def source_files(folder):
 results=folder/'results'
 if not results.exists():return []
 top=sorted(results.glob('*.csv'))
 if top:
  temp=[p for p in top if 'temp_0.3' in p.name.lower() or 'temp_0_3' in p.name.lower()]
  return temp or top
 reps=sorted((results/'rep_csv').glob('*.csv'))
 return reps or sorted(results.rglob('*.csv'))


def ref_gold():
 paths=[ROOT/'analisi_fault_q1'/'metriche'/'baseline_domande_fi_verificata.csv',
        ROOT/'fi_analysis'/'baseline_domande_fi_verificata.csv']
 p=next((f for f in paths if f.is_file()),None)
 if not p:raise FileNotFoundError('Gold delle due domande non trovati: baseline_domande_fi_verificata.csv')
 df=pd.read_csv(p,dtype=str,keep_default_na=False,encoding='utf-8-sig')
 out={}
 for ds,qid in QIDS.items():
  rows=df[(df.dataset.astype(str).str.lower()==ds)&(df.question_id.astype(str)==qid)]
  if rows.empty:raise ValueError(f'Gold non trovato per {ds} {qid}')
  a=rows.iloc[0]
  refs=a.get('references_json','');qa=a.get('qa_pairs_json','')
  try:
   assert isinstance(json.loads(refs),list) and len(json.loads(refs))>=1
   if ds=='asqa':assert isinstance(json.loads(qa),list)
  except Exception as e:raise ValueError(f'Gold non valido per {ds}') from e
  out[ds]=(refs,qa)
 return out


def gather():
 refs=ref_gold();data=[];audit=[]
 for ds,qid in QIDS.items():
  for delay in (0,0.5,3,25):
   for target in (['none'] if delay==0 else TARGETS):
    base=MROOT/DSDIR[ds]/f'{delay:g}s'/((target+'_q1') if delay else 'none_q1')/'t0.3_10rep'
    files=source_files(base)
    options={}
    invalid=[]
    for file in files:
     for ix,r in enumerate(csv_rows(file),1):
      candidate=val(r,CAND)
      if not candidate:
       invalid.append((str(file),ix,'RISPOSTA_VUOTA'))
       continue
      row_qid=val(r,('question_id','questionid','qid','fi_question_id'))
      if row_qid and row_qid!=qid:
       invalid.append((str(file),ix,'DOMANDA_DIFFERENTE'))
       continue
      repstr=val(r,('execution_number','rep','rep_number','run_number'))
      if not repstr:
       mm=re.search(r'rep[_-]?(\d+)',str(file),re.I)
       repstr=mm.group(1) if mm else ''
      try:rep=int(float(repstr))
      except (ValueError,TypeError):
       invalid.append((str(file),ix,'REP_NON_IDENTIFICATA'))
       continue
      if not 1<=rep<=10:
       invalid.append((str(file),ix,'REP_FUORI_1_10'))
       continue
      if rep in options:
       # Prefer aggregated results and report duplicates.
       invalid.append((str(file),ix,'REP_DUPLICATA'))
       continue
      record=dict(source_type='control' if delay==0 else 'fi',
          dataset=ds,model='Mistral 7B',target='baseline' if delay==0 else target,
          delay_seconds=delay,execution_number=rep,
          execution_id=f'mistral_orange_{ds}_{target}_{delay:g}_rep{rep}',
          question_id=qid,question_id_verificato='SI' if row_qid else 'DA_PERCORSO_Q1',
          candidate=candidate,references_json=refs[ds][0],qa_pairs_json=refs[ds][1],
          control='baseline' if delay==0 else '',source_csv=str(file),row_in_file=ix)
      for met,aliases in TIMING.items():record[met]=val(r,aliases)
      options[rep]=record
    data+=list(options.values())
    audit.append(dict(dataset=ds,model='Mistral 7B',delay_seconds=delay,target=target,
       cartella=str(base),cartella_esistente=base.is_dir(),n_file_csv=len(files),
       n_risposte_valide=len(options),ripetizioni_presenti=','.join(map(str,sorted(options))),
       anomalie=' | '.join(f'{err}@{Path(src).name}:{ix}' for src,ix,err in invalid[:20]),
       stato='10_RISPOSTE' if len(options)==10 else 'INCOMPLETA_DA_VERIFICARE'))
 OUT.mkdir(parents=True,exist_ok=True)
 frame=pd.DataFrame(data); inventory=pd.DataFrame(audit)
 frame.to_csv(OUT/'INPUT_SCORING_MISTRAL.csv',index=False,encoding='utf-8-sig')
 inventory.to_csv(OUT/'INVENTARIO_MISTRAL.csv',index=False,encoding='utf-8-sig')
 print('Risposte Mistral estratte:',len(frame),'| FI:',int((frame.source_type=='fi').sum()) if not frame.empty else 0,
       '| baseline:',int((frame.source_type=='control').sum()) if not frame.empty else 0)
 print('Campagne incomplete:',sum(inventory.stato!='10_RISPOSTE'))
 print('Inventario:',OUT/'INVENTARIO_MISTRAL.csv')
 return frame


def score(frame):
 if frame.empty:raise ValueError('Non sono state trovate risposte Mistral')
 # Use the shared scoring pipeline.
 helper=Path(__file__).resolve().parents[3]/'Common'/'metriche_originali_riuso.py'

 if not helper.is_file():raise FileNotFoundError('Motore di scoring comune non trovato')
 spec=importlib.util.spec_from_file_location('score_originale_mistral',helper)
 mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 args=SimpleNamespace(pipeline=Path(__file__).resolve().parents[4]/'02_Baseline'/'Analysis'/'calcola_metriche_baseline.py',
     qa_model=Path(__file__).resolve().parents[4]/'02_Baseline'/'Analysis'/'asqa_official'/'roberta-squad',
     bert_model='roberta-large',device='cpu',batch_size=8,skip_bert=False,skip_qa=False)
 fi=frame[frame.source_type.eq('fi')].copy()
 ctrl=frame[frame.source_type.eq('control')].copy()
 scored_fi,scored_base=mod.score_all(fi,ctrl,args,OUT)
 
 dest=OUT/'metriche_fi_mistral_dettaglio.csv'
 scored_fi.to_csv(dest,index=False,encoding='utf-8-sig')
 bdest=OUT/'baseline_mistral_fi_q1.csv'
 scored_base.to_csv(bdest,index=False,encoding='utf-8-sig')
 print('PUNTEGGI MISTRAL FI:',dest,'righe:',len(scored_fi))
 print('BASELINE MISTRAL:',bdest,'righe:',len(scored_base))


def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--scan-only',action='store_true',help='Estrai e valida CSV; non avvia modelli NLP')
 a=ap.parse_args()
 frame=gather()
 if not a.scan_only:score(frame)

if __name__=='__main__':main()
