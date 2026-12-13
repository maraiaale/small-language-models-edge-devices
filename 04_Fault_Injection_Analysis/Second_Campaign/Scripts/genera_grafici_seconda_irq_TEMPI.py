#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate second-campaign IRQ quality and timing boxplots.

Read precomputed metrics without modifying experimental data.
Keep f/g/p/q1 configurations separate from delay values.
Do not infer kernel panics from missing measurements.
Hide graphical outliers without changing boxplot statistics.
"""
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb, to_hex
from matplotlib.patches import Patch

COLORS = {
    'rknpu_irq_core0': '#D81B60',
    'rknpu_irq_core1': '#2563EB',
    'rknpu_irq_core2': '#00C853',
}
TARGETS = list(COLORS)
MODELS = ['Qwen 2.5 7B', 'Mistral 7B']
DATASETS = ['asqa', 'squad']
METRICS = {
    'rouge1': 'ROUGE-1',
    'rouge2': 'ROUGE-2',
    'rougeL': 'ROUGE-L',
    'bertscore_precision': 'BERTScore Precision',
    'bertscore_recall': 'BERTScore Recall',
    'bertscore_f1': 'BERTScore F1',
    'ttft_s': 'TTFT [s]',
    'total_latency_s': 'Total latency [s]',
    'tgs_tokens_s': 'TGS [tokens/s]',
    'generated_tokens': 'Generated tokens',
    'rougeLsum': 'ROUGE-Lsum',
    'disambig_f1': 'Disambig-F1',
    'disambig_em': 'Disambig-EM',
    'exact_match': 'Exact Match',
    'token_f1': 'Token-F1',
}
COMMON = ['rouge1','rouge2','rougeL','bertscore_precision','bertscore_recall',
          'bertscore_f1','ttft_s','total_latency_s','tgs_tokens_s','generated_tokens']
SPECIFIC = {'asqa': ['rougeLsum','disambig_f1','disambig_em'],
            'squad': ['exact_match','token_f1']}
QUALITY = set(COMMON[:6] + SPECIFIC['asqa'] + SPECIFIC['squad'])

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11,
    'axes.labelsize': 15, 'axes.linewidth': 1.0, 'hatch.linewidth': .8,
})


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent.parent,
                   help='Percorso a seconda_fi_irq_orange')
    p.add_argument('--dpi', type=int, default=185)
    p.add_argument('--only', choices=['all','completo','irq','modello','famiglia'],default='all')
    return p.parse_args()


def tint(c):
    rgb = np.asarray(to_rgb(c))
    return to_hex(rgb*.19 + .81)


TIME_BY_DATASET = {
    'asqa': {'q1':0, 'f3p6':3.6, 'f7':7, 'f9':9, 'f14':14, 'f20':20},
    'squad': {'q1':0, 'g0p5':0.5, 'g1':1, 'g1p5':1.5,
              'f2p2':2.2, 'f4':4, 'f5p5':5.5, 'f6':6,
              'f8':8, 'p9':9, 'f11':11},
}


def time_value(dataset, config):
    try:
        return TIME_BY_DATASET[dataset][str(config).lower()]
    except KeyError:
        raise ValueError('Configurazione non riconosciuta: %s / %s' % (dataset, config))


def time_label(dataset, config):
    return '%g s' % time_value(dataset, config)

def natural_cfg_key(s):
    # Sort numeric suffixes without assigning physical meaning.
    s = str(s).lower()
    m = re.fullmatch(r'([fgp])(\d+)(?:p(\d+))?',s)
    if m:
        group, integer, fraction = m.groups()
        return ('fgp'.index(group), int(integer), int(fraction or 0), s)
    return (3, 0, 0, s)


def config_family(s):
    s = str(s).lower()
    if s.startswith('f'): return 'f'
    if s.startswith('g'): return 'g'
    return 'p_q1'


def display_cfg_label(s):
    s = str(s).strip().lower()
    if s == 'q1':
        return 'q1'
    m = re.fullmatch(r'[fgp](\d+)(?:p(\d+))?', s)
    if not m:
        return s
    intera, frac = m.groups()
    return f"{intera}.{frac} s" if frac else f"{intera} s"


def prepared_data(root):
    src = root/'Results'/'Metrics'/'METRICHE_DETTAGLIO_SECONDA_CAMPAGNA.csv'
    if not src.is_file():
        raise SystemExit('Mancano le metriche della seconda campagna:\n'
             f'  {src}\nEsegui prima calcola_metriche_seconda_irq.py --root "{root}" --score')
    df = pd.read_csv(src,encoding='utf-8-sig',low_memory=False)
    needed = ['model','dataset','target','configurazione','execution_number']
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise SystemExit(f'CSV delle metriche privo delle colonne: {missing}')
    if df.empty: raise SystemExit('Il CSV delle metriche e vuoto.')
    df['dataset'] = df.dataset.astype(str).str.strip().str.lower().replace({'squad2':'squad'})
    df['model'] = df.model.astype(str).str.strip()
    df['target'] = df.target.astype(str).str.strip().str.lower()
    df['configurazione'] = df.configurazione.astype(str).str.strip().str.lower()
    df['execution_number'] = pd.to_numeric(df.execution_number, errors='coerce')
    df = df[df.dataset.isin(DATASETS) & df.model.isin(MODELS) & df.target.isin(TARGETS)]
    df = df[df['configurazione'].str.match(r'^(f\d+(?:p\d+)?|g\d+(?:p\d+)?|p\d+|q1)$')]
    df = df[df.execution_number.between(1,10)]
    if df.empty:raise SystemExit('Nessuna ripetizione compatibile nello scoring: verifica i campi model/dataset/target/configurazione')
    keycols = ['model','dataset','target','configurazione','execution_number']
    duplicates = df.duplicated(keycols,keep=False)
    if duplicates.any():
        example = df.loc[duplicates,keycols].head(6).to_string(index=False)
        raise SystemExit('Ripetizioni duplicate: interrompo per non duplicare osservazioni:\n'+example)
    for k in METRICS:
        df[k] = pd.to_numeric(df[k],errors='coerce') if k in df else np.nan
    return df,src


def valid_values(df, model, target, cfg, met):
    sub = df.loc[(df['model']==model)&(df['target']==target)&
                 (df['configurazione']==cfg),met]
    vals = sub.to_numpy(dtype=float)
    return vals[np.isfinite(vals)]


def tukey_limits(values):
    """Return Tukey whisker limits using 1.5 times the IQR."""
    v = np.sort(np.asarray(values,dtype=float))
    if not len(v):return None
    if len(v)<4:return float(v.min()),float(v.max())
    q1,q3 = np.percentile(v,[25,75]); iqr=q3-q1
    left=v[v>=q1-1.5*iqr-1e-12]
    right=v[v<=q3+1.5*iqr+1e-12]
    return (float(left.min()) if len(left) else float(q1),
            float(right.max()) if len(right) else float(q3))


def choose_ylim(ax, ranges, metric):
    if not ranges:ax.set_ylim(0,1);return
    low = min(a for a,b in ranges)
    high = max(b for a,b in ranges)
    if not (math.isfinite(low) and math.isfinite(high)):
        ax.set_ylim(0,1);return
    spread = high-low
    if metric in QUALITY:
        pad = max(.035,spread*.10)
        low=max(0.0,low-pad);high=min(1.02,high+pad)
        if high-low < .09:
            middle=(high+low)/2;low=max(0,middle-.055);high=min(1.02,middle+.055)
        if high<=low:high=low+.10
    else:
        pad = max(spread*.11,abs(high)*.035,0.015)
        low = low-pad;high=high+pad
        if high<=low:high=low+max(abs(low)*.12,.1)
        if metric in ('ttft_s','tgs_tokens_s','total_latency_s','generated_tokens'):
            low=max(0,low)
    ax.set_ylim(low,high)


def plot_one(frame,metric,ds,targets,models,configs,out,section_name,dpi):
    n_slots = len(targets)*len(models)
    slot = .29 if n_slots>2 else .38
    inner = slot*n_slots
    gap = max(.43,slot*1.6)
    block = inner+gap
    figsize_x = min(23.5, max(16.0, len(configs)*(2.1 if n_slots>=5 else 1.85)))
    fig,ax=plt.subplots(figsize=(figsize_x,9.5),dpi=140)
    fig.subplots_adjust(left=.095,right=.990,bottom=.18,top=.695)
    bounds=[];n_values=0
    for ic,cfg in enumerate(configs):
        left=ic*block
        for it,target in enumerate(targets):
            for im,model in enumerate(models):
                x=left+(it*len(models)+im+.5)*slot
                vals=valid_values(frame,model,target,cfg,metric)
                if not len(vals):continue
                n_values+=len(vals)
                c=COLORS[target]
                if len(vals)==1:
                    ax.plot([x],vals,marker='o',ms=4,color=c,zorder=5)
                else:
                    bp=ax.boxplot([vals],positions=[x],widths=slot*.78,
                        patch_artist=True,showfliers=False,whis=1.5,
                        manage_ticks=False,
                        boxprops=dict(facecolor=tint(c),edgecolor=c,linewidth=1.4),
                        whiskerprops=dict(color=c,linewidth=1.1),
                        capprops=dict(color=c,linewidth=1.1),
                        medianprops=dict(color='#1D2330',linewidth=1.7))
                    if model.startswith('Mistral'):
                        bp['boxes'][0].set_hatch('///')
                lims=tukey_limits(vals)
                if lims:bounds.append(lims)
    # Mark the prefill/decode boundary.
    prefill_end = 3.6 if ds == 'asqa' else 2.2
    for i in range(len(configs)-1):
        if time_value(ds,configs[i]) <= prefill_end < time_value(ds,configs[i+1]):
            ax.axvline((i+1)*block-gap/2,color='#65748B',ls=(0,(5,4)),lw=1.6,zorder=1)
            break
    ax.set_xlim(-.15,len(configs)*block-gap+.15)
    ax.set_xticks([(i*block+inner/2) for i in range(len(configs))])
    ax.set_xticklabels([time_label(ds,c) for c in configs],fontsize=16,weight='medium')
    ax.set_xlabel('')
    ax.set_ylabel(METRICS[metric],fontsize=21,fontweight='bold',labelpad=12)
    ax.tick_params(axis='y',labelsize=15.5)
    choose_ylim(ax,bounds,metric)
    ax.grid(axis='y',alpha=.21)
    ax.set_axisbelow(True)
    ax.tick_params(axis='x',pad=23,labelsize=16)
    dslabel='ASQA' if ds=='asqa' else 'SQuAD 2.0'
    fig.text(.5,.948,'ORANGE PI 5 PLUS',ha='center',va='top',
             fontsize=19,weight='bold',color='#182B47')
    fig.text(.5,.892,f'{dslabel}  |  {METRICS[metric]}',
             ha='center',va='top',fontsize=14,weight='bold',color='#182B47')
    target_handles=[Patch(facecolor=tint(COLORS[t]),edgecolor=COLORS[t],label=t.replace('rknpu_irq_core','IRQ core ')) for t in targets]
    model_handles=[Patch(facecolor='#E8E8E8',edgecolor='#555555',label='Qwen 2.5 7B'),
                   Patch(facecolor='#E8E8E8',edgecolor='#555555',hatch='///',label='Mistral 7B')]
    if len(targets):
        fig.legend(handles=target_handles,loc='upper center',bbox_to_anchor=(.5,.848),ncol=len(targets),
                   fontsize=14,frameon=False,handlelength=1.8,columnspacing=2.2)
    if len(models)==1:
        model_handles=model_handles[:1] if models[0].startswith('Qwen') else model_handles[1:]
    fig.legend(handles=model_handles,loc='upper center',bbox_to_anchor=(.5,.783),ncol=len(models),
               fontsize=14,frameon=False,handlelength=1.7)
    out.parent.mkdir(parents=True,exist_ok=True)
    temp=out.with_name('__tmp_'+out.name)
    try:
        fig.savefig(temp,dpi=dpi,facecolor='white')
        temp.replace(out)
    finally:
        plt.close(fig)
    return n_values


def main():
    a=args_parser()
    root=a.root.resolve()
    df,src=prepared_data(root)
    output=Path(__file__).resolve().parents[3]/'Generated_Results'/'Second_Campaign'/'Quality_and_Timing'
    output.mkdir(parents=True,exist_ok=True)
    results=[];nplots=0;skips=[]
    for ds in DATASETS:
        base=df[df.dataset==ds].copy()
        if base.empty:continue
        cfgs=sorted(base.configurazione.unique().tolist(),key=lambda c: time_value(ds,c))
        groups=[]
        if a.only in ('all','completo'):
            groups.append(('completo',TARGETS,MODELS,cfgs,'Tutti gli IRQ'))
        if a.only in ('all','irq'):
            for t in TARGETS:
                sub=base[base.target==t]
                cs=sorted(sub.configurazione.unique().tolist(),key=lambda c: time_value(ds,c))
                if cs:groups.append((f'per_irq/{t}',[t],MODELS,cs,t.replace('rknpu_','')))
        if a.only in ('all','modello'):
            for model in MODELS:
                sub=base[base.model==model]
                cs=sorted(sub.configurazione.unique().tolist(),key=lambda c: time_value(ds,c))
                if cs:groups.append((f'per_modello/{"qwen" if model.startswith("Qwen") else "mistral"}',TARGETS,[model],cs,model))
        if a.only in ('all','famiglia'):
            for fam,label in [('f','Configurazioni f'),('g','Configurazioni g'),('p_q1','Configurazioni p e q1')]:
                cs=[c for c in cfgs if config_family(c)==fam]
                if cs:groups.append((f'per_famiglia/{fam}',TARGETS,MODELS,cs,label))
        for metric in COMMON+SPECIFIC[ds]:
            if base[metric].notna().sum()==0:
                skips.append((ds,metric,'nessuna metrica numerica disponibile'))
                continue
            for scope,targets,models,configs,title in groups:
                mask=base.target.isin(targets)&base.model.isin(models)&base.configurazione.isin(configs)
                if base.loc[mask,metric].notna().sum()==0:continue
                n=plot_one(base,metric,ds,targets,models,configs,
                           output/scope/ds/f'{metric}.png',title,a.dpi)
                results.append(dict(dataset=ds,scope=scope,metrica=metric,n_valori=n,
                                    n_configurazioni=len(configs),n_target=len(targets),n_modelli=len(models)))
                nplots+=1
    if not results:
        raise SystemExit('Non sono stati creati grafici; verifica la copertura delle metriche nel CSV.')
    pd.DataFrame(results).to_csv(output/'INVENTARIO_GRAFICI.csv',index=False,encoding='utf-8-sig')
    coverage=[]
    for (ds,model,target,cfg),g in df.groupby(['dataset','model','target','configurazione']):
        entry=dict(dataset=ds,model=model,target=target,configurazione=cfg,
                   n_ripetizioni=int(g.execution_number.nunique()))
        entry.update({m:int(g[m].notna().sum()) for m in METRICS})
        coverage.append(entry)
    pd.DataFrame(coverage).to_csv(output/'COPERTURA_METRICHE_E_RIPETIZIONI.csv',index=False,encoding='utf-8-sig')
    if skips:
        pd.DataFrame(skips,columns=['dataset','metrica','motivo']).to_csv(output/'METRICHE_NON_DISPONIBILI.csv',index=False,encoding='utf-8-sig')
    (output/'LEGGIMI_GRAFICI.txt').write_text(
        'Seconda campagna IRQ Orange Pi. Input: '+str(src)+'\n'
        'Assi X: configurazioni sperimentali originali f/g/p/q1, NON ritardi.\n'
        'Colori come prima campagna: IRQ core0/core1/core2. Qwen pieno, Mistral a trama.\n'
        'Outlier nascosti solo nella grafica (showfliers=False); i valori originali sono conservati.\n'
        'L asse Y usa estremi dei baffi di Tukey per evitare che i soli outlier comprimano i boxplot.\n'
        'Non viene rappresentato KP: servono prove esplicite dai log per ciascuna condizione.\n'
        'Qwen: la cartella di provenienza indica 25s. Mistral: durata da verificare nei log.\n'
        'Dataset/modelli/configurazioni non presenti NON vengono inventati.\n'
        f'Figure create: {nplots}\n',encoding='utf-8')
    print('FIGURE:',nplots)
    print('CARTELLA:',output)
    print('INVENTARIO:',output/'INVENTARIO_GRAFICI.csv')
    print('COPERTURA:',output/'COPERTURA_METRICHE_E_RIPETIZIONI.csv')
    if skips:print('METRICHE TOTALMENTE ASSENTI:',skips)


if __name__=='__main__':
    main()
