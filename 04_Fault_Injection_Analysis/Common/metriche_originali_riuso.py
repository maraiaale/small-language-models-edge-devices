#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate single-question FI responses using the baseline scoring pipeline.

Read prepared FI, control and verified reference tables.
Preserve original data. Injection status and timing amplification
are evaluated separately.

Full NLP scoring requires the ASQA QA checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]
WORK = BASE / "04_Fault_Injection_Analysis" / "First_Campaign" / "Results" / "OrangePi" / "Scoring" / "analisi_fault_q1"
PIPELINE = BASE / "02_Baseline" / "Analysis" / "calcola_metriche_baseline.py"
QA_MODEL = BASE / "02_Baseline" / "Analysis" / "asqa_official" / "roberta-squad"

QUESTIONS = {"asqa": "7204208827008494698", "squad": "571ce9bddd7acb1400e4c1a2"}
COMMON = ("rouge1", "rouge2", "rougeL", "bertscore_precision", "bertscore_recall", "bertscore_f1")
ASQA = ("rougeLsum", "disambig_f1", "disambig_em")
SQUAD = ("exact_match", "token_f1")
TIME_METRICS = ("ttft_s", "tgs_tokens_s", "total_latency_s", "generated_tokens")


def cli():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--work", type=Path, default=WORK)
    a.add_argument("--pipeline", type=Path, default=PIPELINE)
    a.add_argument("--qa-model", type=Path, default=QA_MODEL)
    a.add_argument("--device", default="cuda:0", help="cuda:0 come baseline; cpu solo se necessario")
    a.add_argument("--bert-model", default="roberta-large")
    a.add_argument("--batch-size", type=int, default=8)
    a.add_argument("--pilot", type=int, default=0, help="N FI per dataset + N controlli per dataset; 0=tutti")
    a.add_argument("--skip-bert", action="store_true", help="Solo per diagnostica; NON paragonare metriche mancanti")
    a.add_argument("--skip-qa", action="store_true", help="Solo per diagnostica ASQA; salta Disambig-F1/EM")
    return a.parse_args()


def read_csv(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"File assente: {path}. Esegui prima 01_prepara_baseline_fi_q1.py")
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig", low_memory=False)


def atomic_csv(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".scrittura_tmp.csv")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def require(df, names, source):
    miss = set(names) - set(df.columns)
    if miss:
        raise ValueError(f"{source}: colonne obbligatorie mancanti: {sorted(miss)}")


def load_pipeline(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Manca lo script ORIGINALE della baseline: {path}")
    spec = importlib.util.spec_from_file_location("pipeline_baseline_originale", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("lexical", "bert_for_rows", "qa_for_rows", "squad_for_rows"):
        if not hasattr(module, name):
            raise RuntimeError(f"La pipeline indicata non contiene {name}(): {path}")
    return module


def identity_check(df, source):
    require(df, ("dataset", "question_id", "candidate", "references_json", "execution_id"), source)
    if df["execution_id"].duplicated().any():
        raise ValueError(f"{source}: execution_id duplicati")
    for ds, qid in QUESTIONS.items():
        part = df.loc[df["dataset"] == ds]
        if part.empty:
            raise ValueError(f"{source}: nessuna risposta {ds}")
        if not part["question_id"].eq(qid).all():
            raise ValueError(f"{source}: question_id FI non coerente per {ds}")
        if part["candidate"].astype(str).str.strip().eq("").any():
            raise ValueError(f"{source}: candidate vuota in {ds}; da gestire separatamente")
        for j, row in part.iterrows():
            refs = json.loads(row["references_json"])
            if not isinstance(refs, list) or not refs or not all(isinstance(r, str) for r in refs):
                raise ValueError(f"references_json non valido, dataset {ds}, riga {j}")
            if ds == "asqa":
                pairs = json.loads(row["qa_pairs_json"])
                if not isinstance(pairs, list) or not pairs:
                    raise ValueError(f"qa_pairs_json non valido: riga {j}")


def prepare_inputs(work: Path, pilot: int):
    fi = read_csv(work / "fi_input_valutazione.csv")
    raw = read_csv(work / "fi_q1_grezzi.csv")
    ctrls = read_csv(work / "controlli_q1_grezzi.csv")
    baseline = read_csv(work / "metriche" / "baseline_domande_fi_verificata.csv")

    require(fi, ("dataset", "target", "delay_seconds", "source_csv", "candidate", "execution_id",
                 "execution_number", "question_id", "references_json", "qa_pairs_json"), "fi_input_valutazione.csv")
    require(raw, ("dataset", "target", "delay_seconds", "source_csv", "row_in_file"), "fi_q1_grezzi.csv")
    require(ctrls, ("dataset", "control", "candidate", "source_csv", "row_in_file", "question_id_in_csv"), "controlli_q1_grezzi.csv")
    require(baseline, ("dataset", "question_id", "candidate", "references_json"), "metriche/baseline_domande_fi_verificata.csv")

    for ds, qid in QUESTIONS.items():
        b = baseline.loc[baseline["dataset"] == ds]
        if len(b) != 30 or not b["question_id"].eq(qid).all():
            raise ValueError(f"Baseline {ds}: attese 30 righe della domanda {qid}, trovate {len(b)}")

    if not pilot and (len(fi) != 600 or len(raw) != 600 or len(ctrls) != 40 or len(baseline) != 60):
        raise ValueError(f"Conteggi inattesi: FI={len(fi)}, grezzi={len(raw)}, controlli={len(ctrls)}, baseline={len(baseline)}")

    # Join FI records by source file and row index.
    # Execution numbers may differ across campaigns.
    nrep = fi["execution_id"].str.extract(r"_rep(\d+)$", expand=False)
    if nrep.isna().any():
        raise ValueError("Non riesco a ricavare row_in_file dagli execution_id sintetici creati dal primo script")
    fi = fi.assign(row_in_file=nrep)
    meta_cols = {f"original_{m}": m for m in TIME_METRICS}
    require(raw, tuple(meta_cols) + ("original_candidate",), "fi_q1_grezzi.csv")
    merge_cols = ["source_csv", "row_in_file", "original_candidate"] + list(meta_cols)
    raw_join = raw[merge_cols].copy()
    if raw_join.duplicated(["source_csv", "row_in_file"]).any():
        raise ValueError("Duplicati nella chiave source_csv + row_in_file")
    fi = fi.merge(raw_join, on=["source_csv", "row_in_file"], how="left", validate="one_to_one", indicator=True)
    if not fi["_merge"].eq("both").all():
        raise ValueError("Impossibile associare alcune metriche temporali alle righe FI")
    fi.drop(columns="_merge", inplace=True)
    if not fi["candidate"].eq(fi["original_candidate"]).all():
        raise ValueError("Disallineamento tra risposte FI e CSV originali durante il join")
    fi.drop(columns="original_candidate", inplace=True)
    fi.rename(columns=meta_cols, inplace=True)
    fi.insert(0, "source_type", "fi")
    fi["control"] = ""

    # Reuse gold references for the same baseline question.
    refs = {}
    for ds, qid in QUESTIONS.items():
        b = baseline.loc[baseline["dataset"] == ds]
        for field in ("references_json", "qa_pairs_json"):
            if field not in b.columns or not b[field].nunique() == 1:
                if ds == "asqa" or field == "references_json":
                    raise ValueError(f"Riferimenti baseline non univoci: {ds}/{field}")
        refs[ds] = {
            "references_json": b.iloc[0]["references_json"],
            "qa_pairs_json": b.iloc[0].get("qa_pairs_json", "") if ds == "asqa" else "",
        }
    controls = ctrls.copy()
    for ds, qid in QUESTIONS.items():
        mask = controls["dataset"] == ds
        if not controls.loc[mask, "question_id_in_csv"].apply(lambda x: not x or x == qid).all():
            raise ValueError(f"Controlli {ds}: ID domanda diverso dalla baseline")
        for k, val in refs[ds].items():
            controls.loc[mask, k] = val
        controls.loc[mask, "question_id"] = qid
    controls["source_type"] = "control"
    controls["execution_id"] = controls.apply(
        lambda r: f"control_{r['dataset']}_{r['control']}_rep{r['row_in_file']}", axis=1
    )
    controls["execution_number"] = controls["row_in_file"]
    controls["target"] = ""
    controls["delay_seconds"] = "0"
    for m in TIME_METRICS:
        original = f"original_{m}"
        if original not in controls.columns:
            raise ValueError(f"Metrica temporale mancante nei controlli: {original}")
        controls[m] = controls[original]
    if pilot:
        fi = fi.groupby("dataset", sort=False, group_keys=False).head(pilot).copy()
        controls = controls.groupby("dataset", sort=False, group_keys=False).head(pilot).copy()
    identity_check(fi, "FI")
    identity_check(controls, "controlli")
    return fi.reset_index(drop=True), controls.reset_index(drop=True), baseline


def sha256(*values):
    obj = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(obj.encode("utf-8")).hexdigest()


def score_cache(df, score_fields, cache: Path, f_hash, batch_size: int, compute, title):
    """Score missing or changed records and save each batch."""
    cache_data = read_csv(cache) if cache.exists() else pd.DataFrame()
    computed = {}
    if not cache_data.empty and {"execution_id", "input_sha256", *score_fields}.issubset(cache_data.columns):
        for _, row in cache_data.iterrows():
            computed[row["execution_id"]] = row.to_dict()
    waiting = []
    for _, row in df.iterrows():
        ex_id = row["execution_id"]
        fingerprint = f_hash(row)
        existing = computed.get(ex_id)
        optional_missing = set()
        if title.startswith("ROUGE"):
            if row["dataset"] == "asqa":
                optional_missing.update(("exact_match", "token_f1"))
            else:
                optional_missing.update(("rougeLsum", "best_ref_rougeLsum_1based"))
        if existing is None or existing.get("input_sha256") != fingerprint or any(
            existing.get(field, "") == "" for field in score_fields if field not in optional_missing
        ):
            waiting.append((ex_id, fingerprint, row.to_dict()))
    print(f"{title}: cache {len(df)-len(waiting)}/{len(df)}, da valutare {len(waiting)}", flush=True)

    for start in range(0, len(waiting), batch_size):
        part = waiting[start:start+batch_size]
        sub = pd.DataFrame([r for _, _, r in part])
        scores = compute(sub)
        if len(scores) != len(sub):
            raise RuntimeError(f"{title}: computo ha prodotto {len(scores)} valori invece di {len(sub)}")
        for j, (ex_id, fingerprint, _) in enumerate(part):
            item = {"execution_id": ex_id, "input_sha256": fingerprint}
            for field in score_fields:
                val = scores.iloc[j][field]
                item[field] = float(val) if isinstance(val, (np.floating, float, np.integer, int)) else str(val)
            computed[ex_id] = item
        atomic_csv(pd.DataFrame(list(computed.values())), cache)
        print(f"  {title}: valutate {min(start+len(part), len(waiting))}/{len(waiting)} nuove righe", flush=True)

    output = df.copy()
    for field in score_fields:
        output[field] = [computed[r][field] for r in df["execution_id"]]
    return output


def score_all(fi, controls, args, out):
    evaluator = load_pipeline(args.pipeline)
    import nltk
    from rouge_score import rouge_scorer
    try:
        nltk.sent_tokenize("First sentence. Second sentence.")
    except LookupError as e:
        raise SystemExit("Mancano risorse NLTK. Esegui: python -m nltk.downloader punkt punkt_tab") from e
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL", "rougeLsum"], use_stemmer=True)
    full = pd.concat([fi, controls], ignore_index=True, sort=False).fillna("")
    if full["execution_id"].duplicated().any():
        raise ValueError("execution_id non univoci fra FI e controlli")

    # Reuse baseline ROUGE and SQuAD metrics.
    lexical_file = out / "_cache_01_lessicale.csv"
    lexical_fields = ("rouge1", "rouge2", "rougeL", "rougeLsum", "best_ref_rougeLsum_1based",
                      "exact_match", "token_f1")
    def compute_lex(sub):
        output = []
        for ds in ("asqa", "squad"):
            df = sub.loc[sub["dataset"] == ds].reset_index(drop=True)
            if df.empty:
                continue
            result = evaluator.lexical(df, ds, scorer).reset_index(drop=True)
            if ds == "squad":
                result = pd.concat([result, evaluator.squad_for_rows(df).reset_index(drop=True)], axis=1)
            result["execution_id"] = df["execution_id"]
            output.append(result)
        if not output:
            return pd.DataFrame(columns=lexical_fields)
        cat = pd.concat(output, ignore_index=True).set_index("execution_id")
        cat = cat.reindex(sub["execution_id"].to_numpy())
        return cat.reset_index(drop=True).reindex(columns=lexical_fields).fillna("")
    full = score_cache(
        full, lexical_fields, lexical_file,
        lambda r: sha256("lexical-v1", r["dataset"], r["candidate"], r["references_json"]),
        32, compute_lex, "ROUGE / SQuAD EM e F1"
    )
    atomic_csv(full, out / "_stadio_01_qualita_lessicale.csv")

    if not args.skip_bert:
        from bert_score import BERTScorer
        bert_scorer = BERTScorer(model_type=args.bert_model, device=args.device,
                                 lang="en", rescale_with_baseline=False)
        def compute_bert(sub):
            return evaluator.bert_for_rows(sub.reset_index(drop=True), bert_scorer, args.batch_size)
        full = score_cache(
            full, ("bertscore_precision", "bertscore_recall", "bertscore_f1"),
            out / "_cache_02_bertscore.csv",
            lambda r: sha256("BERTScore", args.bert_model, args.device, r["candidate"], r["references_json"]),
            args.batch_size, compute_bert, "BERTScore"
        )
        atomic_csv(full, out / "_stadio_02_qualita_semantica.csv")

    if not args.skip_qa:
        if not args.qa_model.is_dir():
            raise FileNotFoundError(f"Checkpoint QA ASQA non trovato: {args.qa_model}")
        from transformers import pipeline
        dev = int(args.device.split(":")[1]) if args.device.startswith("cuda:") else -1
        qa = pipeline("question-answering", model=str(args.qa_model), tokenizer=str(args.qa_model),
                      device=dev, model_kwargs={"weights_only": True})
        asqa = full.loc[full["dataset"] == "asqa"].copy().reset_index(drop=True)
        def compute_qa(sub):
            return evaluator.qa_for_rows(sub.reset_index(drop=True), qa, args.device)
        asqa = score_cache(
            asqa, ("disambig_f1", "disambig_em", "qa_predictions_json"),
            out / "_cache_03_disambig.csv",
            lambda r: sha256("ASQA-QA", str(args.qa_model), r["candidate"], r["qa_pairs_json"]),
            10, compute_qa, "Disambig ASQA"
        )
        full = full.merge(
            asqa[["execution_id", "disambig_f1", "disambig_em", "qa_predictions_json"]],
            on="execution_id", how="left", validate="one_to_one"
        )
        mask = full["dataset"].eq("asqa")
        if {"rougeLsum", "disambig_f1"}.issubset(full.columns):
            full.loc[mask, "dr_individuale_diagnostico"] = np.sqrt(
                pd.to_numeric(full.loc[mask, "rougeLsum"], errors="coerce") *
                pd.to_numeric(full.loc[mask, "disambig_f1"], errors="coerce")
            )

    full = full.fillna("")
    outfi = full.loc[full["source_type"] == "fi"].copy()
    outctrl = full.loc[full["source_type"] == "control"].copy()
    atomic_csv(outfi, out / "metriche_fi_dettaglio.csv")
    atomic_csv(outctrl, out / "metriche_controlli_dettaglio.csv")
    return outfi, outctrl


def describe(values):
    s = pd.to_numeric(values, errors="coerce").dropna()
    if s.empty:
        return {"n": 0, "mean": "", "median": "", "q25": "", "q75": "", "std": ""}
    return {
        "n": int(len(s)), "mean": float(s.mean()), "median": float(s.median()),
        "q25": float(s.quantile(.25)), "q75": float(s.quantile(.75)),
        "std": float(s.std(ddof=1)) if len(s)>1 else 0.0,
    }


def compare(dataset_groups, baseline, metrics, is_control=False):
    rows = []
    group_cols = ["dataset", "control"] if is_control else ["dataset", "delay_seconds", "target"]
    for keys, group in dataset_groups.groupby(group_cols, sort=False, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        ds = str(keys[0])
        b = baseline.loc[baseline["dataset"] == ds]
        for metric in metrics:
            if metric not in b or metric not in group or (ds == "squad" and metric in ASQA) or (ds == "asqa" and metric in SQUAD):
                continue
            bs = describe(b[metric])
            fs = describe(group[metric])
            if not (bs["n"] and fs["n"]):
                continue
            row = dict(zip(group_cols, keys))
            row.update({"metric": metric, "baseline_n": bs["n"], "baseline_mean": bs["mean"],
                        "baseline_median": bs["median"], "baseline_q25": bs["q25"],
                        "baseline_q75": bs["q75"], "fi_n": fs["n"], "fi_mean": fs["mean"],
                        "fi_median": fs["median"], "fi_q25": fs["q25"], "fi_q75": fs["q75"],
                        "fi_std": fs["std"], "delta_mean_fi_minus_base": fs["mean"]-bs["mean"],
                        "delta_median_fi_minus_base": fs["median"]-bs["median"]})
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    args = cli()
    if args.batch_size < 1 or args.pilot < 0:
        raise ValueError("batch-size>=1; pilot>=0")
    out = BASE / "Generated_Results" / "First_Campaign" / "OrangePi" / "analisi_fault_q1" / ("pilot_metriche" if args.pilot else "metriche")
    out.mkdir(parents=True, exist_ok=True)
    fi, controls, baseline = prepare_inputs(args.work, args.pilot)
    print(f"Input: FI={len(fi)}, controlli={len(controls)}, baseline={len(baseline)}", flush=True)
    print("Pipeline:", args.pipeline, flush=True)
    print("Checkpoint QA:", args.qa_model, flush=True)
    print("Device:", args.device, flush=True)
    print("Output:", out, flush=True)
    scored_fi, scored_controls = score_all(fi, controls, args, out)

    qual_metrics = list(COMMON) + list(ASQA) + list(SQUAD)
    quality = compare(scored_fi, baseline, qual_metrics)
    ctrl_quality = compare(scored_controls, baseline, qual_metrics, is_control=True)
    temporal = compare(scored_fi, baseline, TIME_METRICS)
    ctrl_temporal = compare(scored_controls, baseline, TIME_METRICS, is_control=True)
    for data, filename in ((quality, "confronto_baseline_fi_qualita.csv"),
                           (ctrl_quality, "confronto_baseline_controlli_qualita.csv"),
                           (temporal, "confronto_baseline_fi_tempi.csv"),
                           (ctrl_temporal, "confronto_baseline_controlli_tempi.csv")):
        atomic_csv(data, out / filename)
    atomic_csv(baseline, out / "baseline_domande_fi_verificata.csv")

    report = [
        "METRICHE FI + CONFRONTO BASELINE (STESSA DOMANDA)",
        f"Modalita': {'PILOT' if args.pilot else 'COMPLETO'}",
        f"Generazioni FI analizzate: {len(scored_fi)}",
        f"Generazioni controlli: {len(scored_controls)}",
        f"Generazioni baseline: {len(baseline)}",
        f"Righe confronto qualità: {len(quality)}",
        f"Righe confronto temporale: {len(temporal)}",
        f"Pipeline originale: {args.pipeline}",
        f"SHA256 pipeline: {hashlib.sha256(args.pipeline.read_bytes()).hexdigest()}",
        f"BERTScore: {args.bert_model}; device={args.device}; saltato={args.skip_bert}",
        f"QA checkpoint: {args.qa_model}; saltato={args.skip_qa}",
        "IMPORTANTE: FI 10 rep/cella contro baseline 30 rep/domanda; confronto descrittivo.",
        "I risultati non certificano gli eventi di iniezione: verificare logs separatamente.",
        "Queste sono differenze tra metriche, NON delta normalizzati dei timing fault.",
        "ROUGE/Token-F1 sono lessicali; BERTScore e' semantico, non sintattico.",
        "DR individuale diagnostico non equivale al DR aggregato ufficiale.",
        "Le metriche temporali nei CSV FI provengono dagli originali, non sono ricalcolate.",
    ]
    (out / "REPORT_METRICHE_FI.txt").write_text("\n".join(report)+"\n", encoding="utf-8")
    print("\n".join(report), flush=True)
    print("\nFILE SALVATI IN:", out, flush=True)

if __name__ == "__main__":
    main()
