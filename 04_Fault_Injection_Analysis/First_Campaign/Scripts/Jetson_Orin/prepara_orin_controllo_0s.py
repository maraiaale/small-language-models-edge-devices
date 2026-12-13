#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate Orin 0 s controls and copy existing processed tables."""
from pathlib import Path
import argparse
import shutil
import sys
import pandas as pd

ROOT=Path(__file__).resolve().parents[4]
OLD=ROOT/'04_Fault_Injection_Analysis'/'First_Campaign'/'Results'/'Jetson_Orin'/'Quality'
NEW=ROOT/'Generated_Results'/'First_Campaign'/'Jetson_Orin_Control_0s'
FILES=('RISPOSTE_GREZZE.csv','INVENTARIO_CAMPAGNE.csv','DATI_METRICHE_CALCOLATE.csv')
METRICS={'asqa':('rouge1','rougeL','bertscore_f1','disambig_f1'),
         'squad':('rouge1','rougeL','bertscore_f1','token_f1')}
MODELS=('Qwen 2.5 7B','Mistral 7B')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--check-only',action='store_true')
    args=ap.parse_args()
    NEW.mkdir(parents=True,exist_ok=True)
    if not args.check_only:
        for name in FILES:
            src=OLD/name;dst=NEW/name
            if src.is_file() and not dst.is_file():
                shutil.copy2(src,dst)
                print('Riutilizzato CSV esistente:',name,flush=True)
    if not (NEW/'RISPOSTE_GREZZE.csv').is_file() or not (NEW/'INVENTARIO_CAMPAGNE.csv').is_file():
        print('NEED_SCAN - mancano inventario o risposte estratte.',flush=True)
        return 5
    if not (NEW/'DATI_METRICHE_CALCOLATE.csv').is_file():
        print('NEED_SCORE - mancano le metriche NLP.',flush=True)
        return 6
    try:
        df=pd.read_csv(NEW/'DATI_METRICHE_CALCOLATE.csv',low_memory=False)
        if not {'dataset','model','delay_seconds','source_type'}.issubset(df.columns):
            raise ValueError('Colonne controllo mancanti')
        d=df.loc[(df.source_type.astype(str).str.lower()=='control') &
                 (pd.to_numeric(df.delay_seconds,errors='coerce')==0)]
        ready=True
        for ds,cols in METRICS.items():
            for model in MODELS:
                part=d[(d.dataset==ds)&(d.model==model)]
                n=len(part)
                missing=[met for met in cols if met not in part or pd.to_numeric(part[met],errors='coerce').notna().sum()!=n]
                print(f'CONTROLLO Orin {ds}/{model}: {n}/10 risposte; metriche mancanti={missing}',flush=True)
                if n!=10 or missing:ready=False
        if not ready:
            print('NEED_SCORE - i controlli 0s non sono completi. Verificare anche cartelle 0s/none_q1.',flush=True)
            return 6
        print('READY - punteggi 0s gia calcolati e verificati nelle quattro combinazioni.',flush=True)
        return 0
    except Exception as exc:
        print('NEED_SCORE - errore nella verifica:',exc,flush=True)
        return 6

if __name__=='__main__':sys.exit(main())
