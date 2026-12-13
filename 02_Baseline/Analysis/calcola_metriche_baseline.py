#!/usr/bin/env python3
"""Offline ASQA and SQuAD evaluation for Orange Pi and Jetson Orin.

ASQA ROUGE-Lsum follows Google ASQA preprocessing.
QA-F1 uses the official checkpoint through Hugging Face,
rather than an exact reproduction of run_squad.py.

DR = sqrt(mean(ROUGE-Lsum) * mean(QA-F1)) per repetition.
Original CSV files are read-only. Scoring can be resumed.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import string
import sys
import time
import warnings
import numpy as np
import pandas as pd

METRICS = ['rouge1','rouge2','rougeL','rougeLsum','bertscore_precision','bertscore_recall','bertscore_f1']
EXCLUDE = ('falcon3', '-old')


def parse_args():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base',type=Path,default=Path(__file__).resolve().parents[2],help='Repository root')
    ap.add_argument('--dataset',choices=['asqa','squad','both'],default='asqa')
    ap.add_argument('--platform',choices=['orin','orange','both'],default='orin')
    ap.add_argument('--out',type=Path,default=None)
    ap.add_argument('--qa-model',type=str,default=None,help='Cartella roberta-squad ufficiale ASQA')
    ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--bert-model',default='roberta-large')
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--limit',type=int,default=0,help='Limita a N righe PER CSV (pilot); 0=tutte')
    ap.add_argument('--only-model',default='',help='Sottostringa del nome cartella modello')
    ap.add_argument('--only-temp',default='',help='0.3 / 0.5 / 0.7')
    ap.add_argument('--skip-qa',action='store_true',help='Non calcolare Disambig-F1/DR ASQA')
    ap.add_argument('--skip-bert',action='store_true',help='Non calcolare BERTScore')
    return ap.parse_args()


def norm(s):
    s=str(s).lower()
    s=''.join(c for c in s if c not in string.punctuation)
    s=re.sub(r'\b(a|an|the)\b',' ',s)
    return ' '.join(s.split())


def f1(pred,gold):
    p,g=norm(pred).split(),norm(gold).split()
    if not p or not g:return float(p==g)
    n=sum((Counter(p)&Counter(g)).values())
    if not n:return 0.
    return 2*n/(len(p)+len(g))


def em(pred,gold): return float(norm(pred)==norm(gold))


def parse_refs(row):
    refs=json.loads(row['references_json'])
    if not isinstance(refs,list) or not refs or not all(isinstance(r,str) for r in refs):
        raise ValueError('references_json malformato per '+str(row.get('execution_id')))
    return refs


def discover(args):
    platforms=['orin','orange'] if args.platform=='both' else [args.platform]
    datasets=['asqa','squad'] if args.dataset=='both' else [args.dataset]
    for plat in platforms:
        root=args.base/'02_Baseline'/('Jetson_Orin' if plat=='orin' else 'OrangePi')
        for dataset in datasets:
            directory=root/('baseline_asqa' if dataset=='asqa' else 'baseline_squad')/'results'
            if not directory.is_dir():
                print('ATTENZIONE: cartella assente:',directory,flush=True)
                continue
            for model_dir in sorted(x for x in directory.iterdir() if x.is_dir()):
                name=model_dir.name.lower()
                if any(x in name for x in EXCLUDE) or (args.only_model and args.only_model.lower() not in name):
                    continue
                for fp in sorted(model_dir.glob('*.csv')):
                    if not fp.name.lower().startswith(('asqa_','squad2_')) or '_temp_' not in fp.name:
                        continue
                    temp=re.search(r'_temp_(0[.]\d+)\.csv$',fp.name)
                    if not temp: continue
                    if args.only_temp and temp.group(1)!=args.only_temp:continue
                    yield plat,dataset,model_dir.name,temp.group(1),fp


def lexical(df,dataset,scorer):
    import nltk
    scores=[]
    for _,row in df.iterrows():
        pred='' if pd.isna(row['candidate']) else str(row['candidate'])
        refs=parse_refs(row)
        paired=[]
        pred_s='\n'.join(nltk.sent_tokenize(pred.lower())) if dataset=='asqa' else None
        for ref in refs:
            reg=scorer.score(ref.lower(),pred.lower())
            val={k:reg[k].fmeasure for k in ('rouge1','rouge2','rougeL')}
            if dataset=='asqa':
                ref_s='\n'.join(nltk.sent_tokenize(ref.lower()))
                val['rougeLsum']=scorer.score(ref_s,pred_s)['rougeLsum'].fmeasure
            paired.append(val)
        chosen=max(range(len(paired)),key=lambda i:paired[i].get('rougeLsum',paired[i]['rougeL']))
        metrics={k:max(a[k] for a in paired) for k in ('rouge1','rouge2','rougeL')}
        metrics['rougeLsum']=paired[chosen]['rougeLsum'] if dataset=='asqa' else np.nan
        metrics['best_ref_rougeLsum_1based']=chosen+1 if dataset=='asqa' else ''
        scores.append(metrics)
    return pd.DataFrame(scores)


def bert_for_rows(df,bert_scorer,batch_size):
    pred=[]; refs=[]; owners=[]
    for idx,row in enumerate(df.itertuples(index=False)):
        p='' if pd.isna(row.candidate) else str(row.candidate)
        for ref in json.loads(row.references_json):
            pred.append(p);refs.append(ref);owners.append(idx)
    P,R,F=bert_scorer.score(pred,refs,batch_size=batch_size,verbose=False)
    best=[None]*len(df)
    for j,i in enumerate(owners):
        cand=(float(P[j]),float(R[j]),float(F[j]))
        if best[i] is None or cand[2]>best[i][2]:best[i]=cand
    return pd.DataFrame(best,columns=['bertscore_precision','bertscore_recall','bertscore_f1'])


def qa_for_rows(df,qa,device):
    out=[]
    for j,(_,row) in enumerate(df.iterrows(),1):
        pairs=json.loads(row['qa_pairs_json'])
        pred='' if pd.isna(row['candidate']) else str(row['candidate'])
        if not pairs:
            raise ValueError('qa_pairs_json vuoto: '+str(row.get('execution_id')))
        fs=[];ems=[];extracted=[]
        for pair in pairs:
            res=qa(question=pair['question'],context=pred,handle_impossible_answer=True)
            answer=str(res.get('answer',''))
            refs=pair['short_answers']
            fs.append(max((f1(answer,r) for r in refs),default=0.))
            ems.append(max((em(answer,r) for r in refs),default=0.))
            extracted.append({'question':pair['question'],'prediction':answer,'gold':refs,'confidence':float(res.get('score',0.))})
        out.append({'disambig_f1':float(np.mean(fs)),'disambig_em':float(np.mean(ems)),
                    'qa_predictions_json':json.dumps(extracted,ensure_ascii=False)})
        if j%10==0 or j==len(df):print(f'  QA {j}/{len(df)}',flush=True)
    return pd.DataFrame(out)


def squad_for_rows(df):
    out=[]
    for _,row in df.iterrows():
        pred='' if pd.isna(row['candidate']) else str(row['candidate'])
        refs=parse_refs(row)
        out.append({'exact_match':max(em(pred,r) for r in refs),
                    'token_f1':max(f1(pred,r) for r in refs)})
    return pd.DataFrame(out)


def merge_cols(df,calculated):
    for col in calculated.columns:
        df[col]=calculated[col].to_numpy()
    return df


def summaries(df, dataset):
    metric_cols=['rouge1','rouge2','rougeL','bertscore_precision','bertscore_recall','bertscore_f1']
    metric_cols+=(['rougeLsum','disambig_f1','disambig_em'] if dataset=='asqa' else ['exact_match','token_f1'])
    metric_cols=[m for m in metric_cols if m in df and df[m].notna().any()]
    # Macro-average question metrics before computing DR.
    rep=df.groupby('execution_number',dropna=False)[metric_cols].mean().reset_index()
    rep['n_questions']=df.groupby('execution_number',dropna=False).size().values
    if dataset=='asqa' and {'rougeLsum','disambig_f1'}<=set(rep.columns):
        rep['dr_score']=np.sqrt(rep['rougeLsum']*rep['disambig_f1'])
    overall={m:float(df[m].mean()) for m in metric_cols}
    overall['n_generations']=len(df)
    overall['n_questions']=int(df['question_id'].nunique())
    overall['n_repetitions']=int(df['execution_number'].nunique())
    if dataset=='asqa' and 'disambig_f1' in overall:
        overall['dr_score']=math.sqrt(overall['rougeLsum']*overall['disambig_f1'])
        overall['mean_dr_per_repetition']=float(rep['dr_score'].mean())
    return rep,pd.DataFrame([overall])


def process_file(meta,args,scorer,qa,bert_scorer):
    plat,dataset,model,temp,path=meta
    dst=(args.out or (args.base/'Generated_Results'/'Baseline'/'Metrics'))/plat/dataset/model/('temp_'+temp)
    name='metriche_dettaglio.csv' if args.limit==0 else 'PILOT_metriche_dettaglio.csv'
    output=dst/name
    if output.is_file():
        print('GIA PRESENTE, salto:',output,flush=True)
        return
    print('\nVALUTO',plat,dataset,model,'T='+temp,path,flush=True)
    df=pd.read_csv(path,dtype={'question_id':str,'execution_id':str},low_memory=False)
    required={'question_id','execution_number','candidate','references_json','execution_id'}
    if dataset=='asqa':required.add('qa_pairs_json')
    miss=required-set(df.columns)
    if miss:raise ValueError(f'{path}: colonne mancanti {sorted(miss)}')
    if args.limit:df=df.head(args.limit).copy()
    if not len(df):raise ValueError('CSV vuoto '+str(path))
    df['execution_number']=pd.to_numeric(df['execution_number'],errors='raise').astype(int)
    if df['execution_id'].isna().any() or df['execution_id'].duplicated().any():
        raise ValueError('execution_id mancanti/duplicati '+str(path))
    if df.duplicated(['execution_number','question_id']).any():
        raise ValueError('Stessa domanda duplicata nella stessa ripetizione '+str(path))
    if dataset=='asqa':
        sizes=df.groupby('execution_number')['question_id'].nunique()
        if sizes.nunique()>1:
            warnings.warn('Numero di domande variabile tra ripetizioni: confronti aggregati da interpretare con cautela')
    df=merge_cols(df,lexical(df,dataset,scorer))
    if not args.skip_bert:
        chunks=[]
        for start in range(0,len(df),max(1,args.batch_size)):
            chunk=df.iloc[start:start+args.batch_size]
            chunks.append(bert_for_rows(chunk,bert_scorer,args.batch_size))
            if (start//args.batch_size)%5==0:print(f'  BERTScore {min(start+len(chunk),len(df))}/{len(df)}',flush=True)
        df=merge_cols(df,pd.concat(chunks,ignore_index=True))
    if dataset=='asqa' and not args.skip_qa:
        if qa is None:raise ValueError('Per QA serve --qa-model oppure --skip-qa')
        df=merge_cols(df,qa_for_rows(df,qa,args.device))
        df['dr_individuale_diagnostico']=np.sqrt(df['rougeLsum']*df['disambig_f1'])
    elif dataset=='squad':df=merge_cols(df,squad_for_rows(df))
    rep,overall=summaries(df,dataset)
    dst.mkdir(parents=True,exist_ok=True)
    df.to_csv(output,index=False,encoding='utf-8-sig')
    rep.to_csv(dst/('riepilogo_ripetizioni.csv' if args.limit==0 else 'PILOT_riepilogo_ripetizioni.csv'),index=False,encoding='utf-8-sig')
    overall.to_csv(dst/('riepilogo_complessivo.csv' if args.limit==0 else 'PILOT_riepilogo_complessivo.csv'),index=False,encoding='utf-8-sig')
    print('SALVATO',output,'RIGHE',len(df),flush=True)
    print('MEDIE:',overall.to_dict('records')[0],flush=True)


def main():
    args=parse_args()
    if args.batch_size<1 or args.limit<0:raise ValueError('batch-size>=1; limit>=0')
    metas=list(discover(args))
    print('File CSV individuati:',len(metas),flush=True)
    for m in metas:print(' ',m[:4],flush=True)
    if not metas:raise SystemExit('Nessun CSV trovato: verificare --base, dataset e nomi cartelle')
    import nltk
    try:nltk.sent_tokenize('Hello world. Another sentence.')
    except LookupError:raise SystemExit('Esegui prima: python -m nltk.downloader punkt punkt_tab')
    from rouge_score import rouge_scorer
    scorer=rouge_scorer.RougeScorer(['rouge1','rouge2','rougeL','rougeLsum'],use_stemmer=True)
    qa=None
    if any(m[1]=='asqa' for m in metas) and not args.skip_qa:
        if not args.qa_model:raise SystemExit('Specificare --qa-model percorso checkpoint ufficiale oppure --skip-qa')
        from transformers import pipeline
        dev=int(args.device.split(':')[1]) if args.device.startswith('cuda:') else -1
        qa=pipeline('question-answering',model=args.qa_model,tokenizer=args.qa_model,device=dev,
                    model_kwargs={'weights_only':True})
        print('QA checkpoint:',args.qa_model,flush=True)
    bert_scorer=None
    if not args.skip_bert:
        from bert_score import BERTScorer
        bert_scorer=BERTScorer(model_type=args.bert_model,device=args.device,lang="en",rescale_with_baseline=False)
        print("BERTScore model:",args.bert_model,flush=True)
    for j,meta in enumerate(metas,1):
        print(f'\nFILE {j}/{len(metas)}',flush=True)
        process_file(meta,args,scorer,qa,bert_scorer)
    print('\nCOMPLETATO. CSV originali non modificati.',flush=True)

if __name__=='__main__':main()
