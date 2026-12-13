#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Jetson Orin FI inventory, scoring and boxplots.

Reuse the baseline scoring pipeline.
Keep completed runs separate from confirmed kernel panics.
Original experimental data are read-only.
"""
from __future__ import annotations
import argparse
import csv
import importlib.util
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[4]
ROOT = REPO / '03_Fault_Injection' / 'First_Campaign' / 'Jetson_Orin' / 'Raw_Results'
TESI = REPO
OUT = REPO / 'Generated_Results' / 'First_Campaign' / 'Jetson_Orin'
QIDS = {'asqa': '7204208827008494698', 'squad': '571ce9bddd7acb1400e4c1a2'}
MODELS = {'Qwen 2.5 7B': 'qwen2.5-7b-instruct', 'Mistral 7B': 'mistral-7b-instruct'}
DSDIR = {'asqa': 'asqa', 'squad': 'squad2'}
DELAYS = [('Baseline', 0.0), ('0,5 s', .5), ('3 s', 3.), ('25 s', 25.), ('65 s', 65.)]

DELAYS = [(label, delay) for label, delay in DELAYS if float(delay) > 0]
# 18 targets shared across models and datasets.
PHASES = {
    'open_mmap': [
        'dev_file_open', 'gk20a_ctrl_dev_open', 'gk20a_power_open',
        'gk20a_prof_gpu_dev_open', 'nvmap_open', 'tegra_drm_open',
        'gk20a_ctrl_dev_mmap', 'nvmap_dmabuf_mmap'],
    'ioctl': [
        'dev_file_ioctl', 'gk20a_as_dev_ioctl', 'gk20a_channel_ioctl',
        'gk20a_ctrl_dev_ioctl', 'nvgpu_ioctl_tsg_dev_ioctl',
        'nvmap_ioctl', 'tegra_drm_ioctl_syncpoint_wait'],
    'interrupt': [
        'gk20a_intr_isr_nonstall', 'gk20a_intr_isr_stall',
        'host1x_intr_handle_interrupt']
}
TARGETS = sum(PHASES.values(), [])
assert len(TARGETS) == len(set(TARGETS)) == 18
COLORS = [
 '#005A9C','#C2185B','#008577','#BB4C00','#6933B6','#797000','#9E2A2B','#176B35',
 '#0050B5','#D45500','#622E91','#087A91','#AB4E65','#4F6513','#A65A00','#067676','#713F21','#5F7796']
COLOR = dict(zip(TARGETS, COLORS))
SHORT = {t: t.replace('gk20a_', 'gk20a ').replace('nvmap_', 'nvmap ').replace('tegra_drm_', 'tegra ').replace('host1x_', 'host1x ') for t in TARGETS}
METRICS = {
 'rouge1':'ROUGE-1', 'rouge2':'ROUGE-2','rougeL':'ROUGE-L','rougeLsum':'ROUGE-Lsum',
 'bertscore_precision':'BERTScore Precision','bertscore_recall':'BERTScore Recall',
 'bertscore_f1':'BERTScore F1','disambig_f1':'Disambig-F1','disambig_em':'Disambig-EM',
 'exact_match':'Exact Match','token_f1':'Token-F1', 'ttft_s':'TTFT [s]',
 'tgs_tokens_s':'TGS [tokens/s]','total_latency_s':'Latenza totale [s]',
 'generated_tokens':'Token generati'
}
COMMON = ['rouge1','rouge2','rougeL','bertscore_precision','bertscore_recall',
          'bertscore_f1','ttft_s','tgs_tokens_s','total_latency_s','generated_tokens']
SPECIFIC = {'asqa':['rougeLsum','disambig_f1','disambig_em'], 'squad':['exact_match','token_f1']}
TIMES = ('ttft_s','tgs_tokens_s','total_latency_s','generated_tokens')
ANS = ('candidate','generated_response','generated_text','response_text','response','output_text','answer_text','model_answer')
QCOLS = ('question_id','questionid','qid','id','example_id')
PANIC = re.compile(r'(?:Kernel panic\s*[-:]|panic\s*[-:]\s*not syncing)', re.I)
INJECT = re.compile(r'\b(?:Injecting\s+\d+\s*ms|FI_INJECT(?:ED|ING)?|fault\s+injected)\b',re.I)
REP_END = re.compile(r'\bREP_END\b',re.I)
TICK_RE = re.compile(r'rep[_-]?(\d+)',re.I)


def is_blank(x):
 return x is None or str(x).strip().lower() in ('','nan','none','null')


def to_float(x):
 try:
  z=float(str(x).strip().replace(',','.'))
  return z if np.isfinite(z) else np.nan
 except Exception:return np.nan


def getv(row, *aliases):
 keys = {str(k).lower().strip():k for k in row}
 for key in aliases:
  if key in keys: return str(row[keys[key]] or '').strip()
 return ''


def safe_csv(path):
 try:
  with path.open('r',encoding='utf-8-sig',errors='replace',newline='') as f:
   first=f.readline()
   f.seek(0)
   delim=';' if first.count(';')>first.count(',') else ','
   return list(csv.DictReader(f,delimiter=delim))
 except (OSError, csv.Error,UnicodeError):return []


def pick_sources(folder):
 results=folder/'results'
 if not results.exists():return [],'RESULTS_ASSENTI'
 top=[p for p in results.glob('*.csv') if p.is_file()]
 if top:
  picks=[p for p in top if 'temp_0.3' in p.name.lower() or 'temp_0_3' in p.name.lower()]
  return sorted(picks or top),'AGGREGATO'
 per_rep=[p for p in (results/'rep_csv').glob('*.csv') if p.is_file()]
 if per_rep:return sorted(per_rep),'REP_CSV'
 # Fallback to result CSVs.
 all_csv=[p for p in results.rglob('*.csv') if p.is_file()]
 return sorted(all_csv),'FALLBACK_CSV'


def read_log_events(folder):
 """Identify kernel panics from execution, crash and pstore logs, excluding generic snapshots."""
 logs=folder/'logs'
 evidence=[]; injections=[]; endings=[]; files=0
 if not logs.is_dir():return dict(kp=False,evidence='',n_inject=0,n_rep_end=0,log_files=0)
 for p in logs.rglob('*'):
  if not p.is_file():continue
  rel=str(p.relative_to(logs)).lower().replace('\\','/')
  basename=p.name.lower()
  # Exclude pre-injection monitoring artifacts.
  if '/snapshot/' in '/'+rel or '/stats_per_rep/' in '/'+rel:continue
  if not (p.suffix.lower() in ('.log','.txt','.out','.err','.json','.dmesg') or
          'pstore' in rel or 'ramoops' in basename or 'dmesg' in basename or 'event' in basename or 'console' in basename):continue
  try:
   if p.stat().st_size>25_000_000:continue
   lines=p.read_text(encoding='utf-8',errors='replace').splitlines()
   files+=1
   for ln,line in enumerate(lines,1):
    if PANIC.search(line):evidence.append(f'{p.relative_to(folder)}:{ln}: {line[:145].strip()}')
    if INJECT.search(line):injections.append((p.name,ln,line[:110]))
    if REP_END.search(line):endings.append((p.name,ln,line[:110]))
  except OSError:continue
 return dict(kp=bool(evidence),evidence=' | '.join(evidence[:3]),
             n_inject=len(injections),n_rep_end=len(endings),log_files=files)


def gold_refs(root):
 # Share gold references only for matching question IDs, not timing baselines.
 choices=[
  REPO/'04_Fault_Injection_Analysis'/'First_Campaign'/'Results'/'OrangePi'/'Scoring'/'analisi_fault_q1'/'metriche'/'baseline_domande_fi_verificata.csv',
  
  root/'baseline_domande_fi_verificata.csv'
 ]
 path=next((p for p in choices if p.is_file()),None)
 if path is None:
  print('ATTENZIONE: gold references non trovati. Scoring qualitativo disabilitato.',flush=True)
  return {},None
 d=pd.read_csv(path,dtype=str,keep_default_na=False,encoding='utf-8-sig',low_memory=False)
 out={}
 for ds,qid in QIDS.items():
  filt=d[(d.get('dataset',pd.Series(dtype=str)).astype(str).str.lower()==ds)&
         (d.get('question_id',pd.Series(dtype=str)).astype(str)==qid)]
  if filt.empty:continue
  row=filt.iloc[0]
  refs=row.get('references_json',''); pairs=row.get('qa_pairs_json','')
  try:
   valid=isinstance(json.loads(refs),list) and bool(json.loads(refs))
   if ds=='asqa':valid=valid and isinstance(json.loads(pairs),list) and bool(json.loads(pairs))
  except Exception:valid=False
  if valid:out[ds]=(refs,pairs)
 return out,path


def run_folder(model,ds,delay,target):
 root=ROOT/MODELS[model]/'inj_orin'/DSDIR[ds]
 return root/('0s' if delay==0 else f'{delay:g}s')/(('none_q1' if delay==0 else target+'_q1'))/'t0.3_10rep'


def script_of(text):
 t=str(text)
 if re.search(r'[\u4e00-\u9fff]',t):return 'CJK'
 if re.search(r'[\u0400-\u04ff]',t):return 'CIRILLICO'
 if re.search(r'[\u0600-\u06ff]',t):return 'ARABO'
 if re.search(r'[\u0900-\u097f]',t):return 'DEVANAGARI'
 return 'LATINO_O_ALTRO'


def collect():
 answers=[]; inventory=[]; problems=[]
 for ds in QIDS:
  for model in MODELS:
   for delay in [0,.5,3,25,65]:
    for target in (['baseline'] if delay==0 else TARGETS):
     folder=run_folder(model,ds,delay,target)
     if not folder.is_dir():
      inventory.append(dict(dataset=ds,model=model,target=target,delay_seconds=delay,
                            campagna=str(folder),stato='CARTELLA_ASSENTE',n_risposte=0,
                            rep_previste=10,kp_confermato=False,evidenza_kp=''))
      continue
     files,src_kind=pick_sources(folder)
     events=read_log_events(folder)
     selected={}
     discards=0
     for csv_file in files:
      for i,row in enumerate(safe_csv(csv_file),1):
       cand=getv(row,*ANS)
       if is_blank(cand):continue
       qid=getv(row,*QCOLS)
       if qid.endswith('.0'):qid=qid[:-2]
       if qid and qid!=QIDS[ds]:
        discards+=1
        problems.append(dict(dataset=ds,model=model,delay=delay,target=target,source=str(csv_file),reason='QUESTION_ID_DIFFERENTE',row=i,question_id=qid))
        continue
       m=TICK_RE.search(str(csv_file.relative_to(folder)))
       if src_kind!='AGGREGATO' and m: rep=int(m.group(1))
       else:
        e=getv(row,'execution_number','rep','rep_number','run_number')
        try:rep=int(float(e))
        except (ValueError,TypeError):rep=i
       if rep not in range(1,11):
        discards+=1;continue
       if rep in selected:
        # Avoid duplicate repetitions.
        if selected[rep]['candidate']!=cand:
         problems.append(dict(dataset=ds,model=model,delay=delay,target=target,source=str(csv_file),reason='RISPOSTA_DUPLICATA_DIVERSA',row=i,question_id=qid))
        continue
       rec=dict(dataset=ds,model=model,target=target,delay_seconds=float(delay),
                rep=rep,execution_number=rep,
                execution_id=f"orin_{ds}_{MODELS[model]}_{delay:g}_{target}_{rep}",
                question_id=QIDS[ds],question_id_verificato='SI' if qid else 'NON_PRESENTE_NEL_CSV',
                candidate=cand,source_csv=str(csv_file),row_in_file=i,
                tipo_csv=src_kind,campagna=str(folder),script_lingua=script_of(cand),
                source_type='control' if delay==0 else 'fi',control='none_q1' if delay==0 else '')
       for metric in TIMES:
        aliases={'ttft_s':('ttft_s','ttft','time_to_first_token_s'),
                 'tgs_tokens_s':('tgs_tokens_s','tgs','tgs_token_s','tokens_per_second'),
                 'total_latency_s':('total_latency_s','total_latency','latency_s','total_time_s'),
                 'generated_tokens':('generated_tokens','tokens_generated','num_generated_tokens')}[metric]
        rec[metric]=to_float(getv(row,*aliases))
       selected[rep]=rec
     complete_ids=sorted(selected)
     # Se c'è un segnale REP_END aggregato, un CSV da solo non certifica ogni REP_END,
     # ma se NON esiste alcun REP_END e c'è panic, scartiamo i CSV da quella campagna.
     confirmed=[]
     for rep in complete_ids:
      r=selected[rep]
      if events['kp'] and events['n_rep_end']==0:
       problems.append(dict(dataset=ds,model=model,delay=delay,target=target,source=r['source_csv'],reason='CSV_SENZA_REP_END_CON_KP',row=r['row_in_file'],question_id=QIDS[ds]))
       continue
      # Se il log contiene REP_END non attribuibili per rep, la verifica resta parziale
      r['stato_validazione']='INIEZIONE_DA_VERIFICARE' if delay else 'CONTROLLO'
      r['n_eventi_iniezione_campagna']=events['n_inject']
      r['n_rep_end_campagna']=events['n_rep_end']
      if delay and events['n_inject']:
       r['stato_validazione']='INIEZIONE_RILEVATA_NELLA_CAMPAGNA'
      confirmed.append(r)
      answers.append(r)
     n=len(confirmed)
     if events['kp'] and n<10:status='KP_CONFERMATO'
     elif n==10:status='10_RISPOSTE_DISPONIBILI'
     elif n>0:status='INCOMPLETA_NON_KP' if not events['kp'] else 'KP_LOG_CON_RISPOSTE'
     else:status='NC_NON_KP' if not events['kp'] else 'KP_CONFERMATO'
     inventory.append(dict(dataset=ds,model=model,target=target,delay_seconds=float(delay),
                           campagna=str(folder),stato=status,n_risposte=n,
                           rep_previste=10,kp_confermato=events['kp'],
                           evidenza_kp=events['evidence'],n_eventi_iniezione=events['n_inject'],
                           n_rep_end=events['n_rep_end'],n_file_log=events['log_files'],
                           n_file_csv=len(files),tipo_csv=src_kind,n_righe_scartate=discards))
 raw=pd.DataFrame(answers)
 inv=pd.DataFrame(inventory)
 probs=pd.DataFrame(problems)
 OUT.mkdir(parents=True,exist_ok=True)
 raw.to_csv(OUT/'RISPOSTE_GREZZE.csv',index=False,encoding='utf-8-sig')
 inv.to_csv(OUT/'INVENTARIO_CAMPAGNE.csv',index=False,encoding='utf-8-sig')
 probs.to_csv(OUT/'PROVE_SCARTATE.csv',index=False,encoding='utf-8-sig')
 kp=inv[inv.kp_confermato.eq(True)]
 kp.to_csv(OUT/'KP_CONFERMATI_DA_PSTORE_LOG.csv',index=False,encoding='utf-8-sig')
 print('Risposte validamente estratte:',len(raw),'| KP confermati nei log:',len(kp),flush=True)
 print('ATTENZIONE: 25s/65s non diventano KP senza messaggio di panic nei log/pstore.',flush=True)
 return raw,inv


def scoring(cpu=True,skip_qa=False,skip_bert=False):
 src=OUT/'RISPOSTE_GREZZE.csv'
 if not src.is_file():raise RuntimeError('Esegui prima --scan')
 raw=pd.read_csv(src,low_memory=False,dtype={'question_id':str}).fillna('')
 if raw.empty:
  print('Nessuna risposta completa da valutare');return
 refs,goldpath=gold_refs(ROOT)
 if len(refs)!=2:
  print('STOP SCORING: gold references per entrambe le domande non trovati.',refs)
  print('I grafici dei tempi sono comunque possibili: usa --plot.');return
 print('GOLD usati per la stessa question_id:',goldpath)
 # Use the shared scoring pipeline.
 helper=Path(__file__).resolve().parents[3]/'Common'/'metriche_originali_riuso.py'
 spec=importlib.util.spec_from_file_location('metriche_orin_originali',helper)
 mod=importlib.util.module_from_spec(spec)
 spec.loader.exec_module(mod)
 for ds,(references,pairs) in refs.items():
  mask=raw.dataset.eq(ds)
  raw.loc[mask,'references_json']=references
  raw.loc[mask,'qa_pairs_json']=pairs
 fi=raw.loc[raw.source_type.eq('fi')].copy()
 control=raw.loc[raw.source_type.eq('control')].copy()
 args=SimpleNamespace(
  pipeline=Path(__file__).resolve().parents[4]/'02_Baseline'/'Analysis'/'calcola_metriche_baseline.py',
  qa_model=Path(__file__).resolve().parents[4]/'02_Baseline'/'Analysis'/'asqa_official'/'roberta-squad',
  bert_model='roberta-large',device='cpu' if cpu else 'cuda:0',
  batch_size=8,skip_bert=skip_bert,skip_qa=skip_qa)
 scored_fi,scored_ctrl=mod.score_all(fi,control,args,OUT/'SCORING_CACHE')
 all_scored=pd.concat([scored_fi,scored_ctrl],ignore_index=True,sort=False)
 all_scored.to_csv(OUT/'DATI_METRICHE_CALCOLATE.csv',index=False,encoding='utf-8-sig')
 print('Punteggi qualitativi valutati:',len(all_scored),flush=True)


def plot():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.patches import Patch, Rectangle
 from matplotlib.transforms import blended_transform_factory
 from matplotlib.colors import to_rgb,to_hex
 from matplotlib.ticker import ScalarFormatter
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.labelsize':16,
                      'axes.linewidth':1.1,'hatch.linewidth':.9})
 saved=REPO/'04_Fault_Injection_Analysis'/'First_Campaign'/'Results'/'Jetson_Orin'/'Quality'
 OUT.mkdir(parents=True,exist_ok=True)
 inventory=OUT/'INVENTARIO_CAMPAGNE.csv'
 scored=OUT/'DATI_METRICHE_CALCOLATE.csv'
 if inventory.exists() and scored.exists():
  fpath=scored
 elif inventory.exists() or scored.exists():
  raise RuntimeError('Output locale incompleto: completare scan e scoring')
 else:
  inventory=saved/'INVENTARIO_CAMPAGNE.csv'
  fpath=saved/'DATI_METRICHE_CALCOLATE.csv'
 inv=pd.read_csv(inventory,low_memory=False)
 df=pd.read_csv(fpath,low_memory=False)
 if df.empty: print('Nessun dato numerico');return
 df['delay_seconds']=pd.to_numeric(df['delay_seconds'],errors='coerce')
 inv['delay_seconds']=pd.to_numeric(inv['delay_seconds'],errors='coerce')
 numeric_metrics={k for k in METRICS if k in df.columns and pd.to_numeric(df[k],errors='coerce').notna().any()}
 def tint(c):return to_hex(np.array(to_rgb(c))*.70+np.ones(3)*.30)
 def draw(ds,metric,scope,targets):
  n=len(targets)
  step=.41; block=n*2*step+2.2; width=min(41,max(18,15+n*1.18))
  fig,ax=plt.subplots(figsize=(width,9.35),dpi=130)
  fig.subplots_adjust(left=.066,right=.988,bottom=.12,top=.70)
  # 18 targets and two models per FI delay.
  allv=[]
  for g,(lab,d) in enumerate(DELAYS):
   start=g*block
   for ti,tgt in enumerate(targets):
    for mi,model in enumerate(MODELS):
     x=start+(2*ti+mi)*step
     if d==0 and ti>0:continue
     if d==0: x=start+(mi)*step+step*(n-1)
     sub=df[(df.dataset==ds)&(df.model==model)&(df.delay_seconds==d)]
     if d>0:sub=sub[sub.target==tgt]
     v=pd.to_numeric(sub[metric],errors='coerce').dropna().to_numpy(dtype=float)
     v=v[np.isfinite(v)]
     if v.size:
      col=COLOR[tgt] if d else '#36536F'
      color=tint(col)
      hatch='' if mi==0 else '///'
      if v.size==1:ax.plot([x],v,'o',color=col,markersize=5,zorder=6)
      else:
       bp=ax.boxplot([v],positions=[x],widths=step*.75,
                     patch_artist=True,showfliers=False,manage_ticks=False,
                     boxprops=dict(facecolor=color,edgecolor=col,linewidth=1.3),
                     medianprops=dict(color='#151C28',linewidth=1.7),
                     whiskerprops=dict(color=col,linewidth=1.15),
                     capprops=dict(color=col,linewidth=1.15),
                     flierprops=dict(marker='.',markersize=3,markerfacecolor=col,markeredgecolor=col))
       bp['boxes'][0].set_hatch(hatch)
      # Exclude outliers from axis scaling only.
      _q1,_q3=np.quantile(v,[.25,.75])
      _iqr=_q3-_q1
      _visible=v[(v>=_q1-1.5*_iqr)&(v<=_q3+1.5*_iqr)]
      allv.extend((_visible if _visible.size else v).tolist())
   if g < len(DELAYS)-1:ax.axvline((g+1)*block-1.05,color='#BAC5D4',linestyle=(0,(5,5)),linewidth=1.2)
  ax.set_xlim(-1,(len(DELAYS)-1)*block+n*2*step+1)
  tickpos=[g*block+(n-.5)*step for g in range(len(DELAYS))]
  ax.set_xticks(tickpos,[lab for lab,_ in DELAYS],fontsize=15)
  ax.set_ylabel(METRICS[metric],fontsize=18,fontweight='bold')
  ax.grid(axis='y',alpha=.20)
  if allv:
   z=np.array(allv)
   lo,hi=z.min(),z.max()
   if metric in ('ttft_s','total_latency_s') and lo>0 and hi/lo>=4:
    ax.set_yscale('log');ax.set_ylim(lo*.8,hi*1.25)
    ax.yaxis.set_major_formatter(ScalarFormatter())
   else:
    delta=max((hi-lo)*.20,.025 if metric not in TIMES else .1)
    bottom=lo-delta;top=hi+delta
    if metric in ('rouge1','rouge2','rougeL','rougeLsum','bertscore_f1','bertscore_precision',
                  'bertscore_recall','disambig_f1','disambig_em','exact_match','token_f1'):
     bottom=max(0,bottom);top=min(1.04,max(top,bottom+.02))
    ax.set_ylim(bottom,top)
  else:ax.set_ylim(0,1)
  # Reserve space for kernel panic markers.
  if allv:
      _z = np.asarray(allv, dtype=float)
      _z = _z[np.isfinite(_z)]
      if _z.size:
          _a, _b = float(_z.min()), float(_z.max())
          if ax.get_yscale() == 'log' and _a > 0:
              _r = max(np.log(_b / _a), .05)
              ax.set_ylim(_a * np.exp(-.06 * _r), _b * np.exp(.22 * _r))
          else:
              _r = max(_b - _a, abs(_b) * .008, .012 if metric in ('rouge1','rouge2','rougeL','rougeLsum','bertscore_f1','bertscore_precision','bertscore_recall','disambig_f1','disambig_em','exact_match','token_f1') else .05)
              _bottom = _a - .06 * _r
              if metric in ('rouge1','rouge2','rougeL','rougeLsum','bertscore_f1','bertscore_precision','bertscore_recall','disambig_f1','disambig_em','exact_match','token_f1') and _a >= 0:
                  _bottom = max(0, _bottom)
              ax.set_ylim(_bottom, _b + .22 * _r)
  trans=blended_transform_factory(ax.transData,ax.transAxes)
  
  # One marker per target and delay if both models have confirmed panics.
  marker_count=0
  for g,(lab,d) in enumerate(DELAYS):
   if d not in (25.,65.):
    continue
   start=g*block
   for ti,tgt in enumerate(targets):
    positives=[]
    for mi,model in enumerate(MODELS):
     rows=inv[(inv.dataset==ds)&(inv.model==model)&
              (inv.delay_seconds==d)&(inv.target==tgt)]
     if rows.empty:
      continue
     if str(rows.iloc[0].kp_confermato).strip().lower() in ('true','1','yes'):
      positives.append(mi)
    if not positives:
     continue
    col=COLOR[tgt]
    mids = [start+(2*ti+.5)*step] if len(positives)==2 else [start+(2*ti+mi)*step for mi in positives]
    for mid in mids:
     w=step*(1.82 if len(positives)==2 else .88)
     ax.add_patch(Rectangle((mid-w/2,.935),w,.045,
                  facecolor='none',edgecolor=col,linestyle=(0,(4,2)),
                  linewidth=1.5,transform=trans,clip_on=False,zorder=9))
     ax.text(mid,.9575,'KP',fontsize=9.2,ha='center',va='center',
             weight='bold',color=col,transform=trans,clip_on=False,zorder=10)
     marker_count+=1
  fig.text(.5,.990,'NVIDIA JETSON AGX ORIN',fontsize=21,weight='bold',ha='center',va='top',color='#172D49')
  fig.text(.5,.944,'ASQA' if ds=='asqa' else 'SQuAD 2.0',fontsize=17,weight='bold',ha='center',va='top',color='#172D49')
  leg=[Patch(facecolor=tint(COLOR[t]),edgecolor=COLOR[t],label=SHORT[t]) for t in targets]
  fig.legend(handles=leg,ncol=min(6,n),loc='upper center',bbox_to_anchor=(.5,(.904 if scope != 'completo' else .914)),
             fontsize=(11.3 if scope != 'completo' else 10.2),frameon=False,columnspacing=.95,handlelength=1.6,labelspacing=1.05)
  model_leg=[Patch(facecolor='#DFE7EE',edgecolor='#53687A',label='Qwen 2.5 7B'),
             Patch(facecolor='#DFE7EE',edgecolor='#53687A',hatch='///',label='Mistral 7B'),
             Patch(facecolor='none', edgecolor='#586D7D', linestyle='--', linewidth=1.5, label='KP')]
  fig.legend(handles=model_leg,loc='upper center',ncol=3,bbox_to_anchor=(.5,(.752 if scope != 'completo' else .769)),
             fontsize=(12.7 if scope != 'completo' else 12),frameon=False,columnspacing=2)
  p=OUT/'GRAFICI_PER_DATASET_NO_BASELINE'/scope/ds/f'{metric}.png'
  p.parent.mkdir(parents=True,exist_ok=True)
  temp_path=p.with_name('__temp_'+p.name)
  try:
   fig.savefig(temp_path,dpi=180,facecolor='white')
   temp_path.replace(p)
  finally:
   plt.close(fig)
  return p,marker_count
 count=0
 for ds in QIDS:
  for metric in COMMON+SPECIFIC[ds]:
   if metric not in numeric_metrics:continue
   for scope,targets in [('completo',TARGETS),*PHASES.items()]:
    path,nmark=draw(ds,metric,scope,targets)
    count+=1
    print('GRAFICO',path.relative_to(OUT),'KP',nmark,flush=True)
 print('GRAFICI GENERATI',count,'- metriche assenti non inventate.')
 # Metric coverage by dataset and model.
 coverage=[]
 for ds in QIDS:
  for model in MODELS:
   d=df[(df.dataset==ds)&(df.model==model)]
   for met in METRICS:
    for delay in [0,.5,3,25,65]:
     sub=d[d.delay_seconds==delay]
     count=int(pd.to_numeric(sub[met],errors='coerce').notna().sum()) if met in sub else 0
     coverage.append(dict(dataset=ds,model=model,metrica=met,ritardo=delay,n=count))
 pd.DataFrame(coverage).to_csv(OUT/'COPERTURA_METRICHE_NO_BASELINE.csv',index=False,encoding='utf-8-sig')
 if 'script_lingua' in df:
  mask=(df.script_lingua!='LATINO_O_ALTRO')
  df[mask].to_csv(OUT/'RISPOSTE_SCRIPT_NON_LATINO_NO_BASELINE.csv',index=False,encoding='utf-8-sig')


def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--scan',action='store_true',help='Inventario dei run, estrazione CSV e lettura pstore')
 ap.add_argument('--score',action='store_true',help='Calcola ROUGE/BERTScore/QA con pipeline baseline')
 ap.add_argument('--plot',action='store_true',help='Disegna grafici dai CSV prodotti')
 ap.add_argument('--all',action='store_true',help='Scan + scoring + plot')
 ap.add_argument('--cuda',action='store_true')
 ap.add_argument('--skip-bert',action='store_true')
 ap.add_argument('--skip-qa',action='store_true')
 a=ap.parse_args()
 if not any([a.scan,a.score,a.plot,a.all]):a.all=True
 if a.all or a.scan:collect()
 if a.all or a.score:
  try:
   scoring(cpu=not a.cuda,skip_bert=a.skip_bert,skip_qa=a.skip_qa)
  except Exception as exc:
   OUT.mkdir(parents=True,exist_ok=True)
   (OUT/'ERRORE_SCORING.txt').write_text(repr(exc)+'\n',encoding='utf-8')
   if not a.all:raise
   print('SCORING NON COMPLETATO:',repr(exc),file=sys.stderr)
   print('Continuo con i grafici delle sole metriche gia disponibili. Controlla ERRORE_SCORING.txt.',file=sys.stderr)
 if a.all or a.plot:plot()

if __name__=='__main__':main()
