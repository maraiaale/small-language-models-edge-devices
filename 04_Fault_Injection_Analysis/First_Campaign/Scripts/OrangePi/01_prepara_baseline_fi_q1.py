#!/usr/bin/env python3
"""Prepare single-question baseline and FI comparison inputs.

Validate input schemas before scoring.
Use only the Python standard library.
Original experimental files are read-only.
"""
import csv
import json
import re
import statistics
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parents[4]
FI_HOME = BASE / "04_Fault_Injection_Analysis" / "First_Campaign" / "Results" / "OrangePi" / "Scoring"
FI_ROOT = BASE / "03_Fault_Injection" / "First_Campaign" / "OrangePi" / "Raw_Results" / "qwen2.5-7b-instruct" / "inj_orange"
BASELINE_ROOT = BASE / "02_Baseline" / "Analysis" / "risultati_completi" / "orange"
OUT = BASE / "Generated_Results" / "First_Campaign" / "OrangePi" / "analisi_fault_q1"

QUESTIONS = {"asqa": "7204208827008494698", "squad": "571ce9bddd7acb1400e4c1a2"}
DATASET_FOLDERS = {"asqa": "asqa", "squad": "squad2"}
DELAYS = ("0.5s", "3s", "25s")
TARGETS = (
    "rknpu_irq_core0", "rknpu_irq_core1", "rknpu_irq_core2",
    "rknpu_submit_ioctl", "rknpu_gem_sync_ioctl",
    "drm_open", "rknpu_gem_mmap", "rknpu_gem_create_ioctl",
    "rknpu_gem_map_ioctl", "rknpu_gem_destroy_ioctl",
)
QID_COLUMNS = ("question_id", "questionid", "qid", "id", "example_id")
ANSWER_COLUMNS = ("candidate", "generated_response", "generated_text", "response_text", "response", "output_text", "answer_text", "model_answer")
TIME_COLUMNS = ("ttft_s", "tgs_tokens_s", "total_latency_s", "generated_tokens")


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        sample = fh.read(8192)
        fh.seek(0)
        firstline = sample.splitlines()[0] if sample else ""
        delimiter = ";" if firstline.count(";") > firstline.count(",") else ","
        reader = csv.DictReader(fh, delimiter=delimiter)
        if not reader.fieldnames:
            return [], []
        fields = [str(f or "").strip() for f in reader.fieldnames]
        rows = [dict(zip(fields, (v or "" for v in vals.values()))) for vals in reader]
    return fields, rows


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    if not fields:
        fields = ["nessun_dato"]
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def find_field(columns, aliases):
    norm = {c.strip().lower(): c for c in columns}
    return next((norm[x] for x in aliases if x in norm), "")


def unique_result_csvs(directory):
    results = directory / "results"
    top = sorted(p for p in results.glob("*.csv") if p.is_file())
    if top:
        # Select temperature 0.3.
        if len(top) > 1 and any("_temp_" in p.name for p in top):
            top = [p for p in top if "_temp_0.3" in p.name]
        return top, "results/"
    return sorted(p for p in (results / "rep_csv").glob("*.csv") if p.is_file()), "results/rep_csv/"


def summarize_original(path, prefix, schema_lines, inventory):
    fields, rows = read_csv(path)
    idcol = find_field(fields, QID_COLUMNS)
    candcol = find_field(fields, ANSWER_COLUMNS)
    schema_lines.append(f"\n=== {prefix} ===")
    schema_lines.append(f"FILE: {path}")
    schema_lines.append(f"RIGHE: {len(rows)}")
    schema_lines.append(f"COLONNE: {', '.join(fields) if fields else '[nessuna]'}")
    schema_lines.append(f"COLONNA_ID: {idcol or '[NON TROVATA]'}")
    schema_lines.append(f"COLONNA_RISPOSTA: {candcol or '[NON TROVATA]'}")
    if rows:
        r = rows[0]
        schema_lines.append(f"PRIMO_ID: {r.get(idcol, '') if idcol else '[non disponibile]'}")
        if candcol:
            schema_lines.append(f"LUNGHEZZA_PRIMA_RISPOSTA: {len(r.get(candcol, ''))} caratteri")
    return fields, rows, idcol, candcol


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    schema = ["RICOGNIZIONE BASELINE vs FI _q1", "SOLO LETTURA DEI DATI ORIGINALI", f"Base: {BASE}"]
    errors = []
    baseline_rows = []
    baseline_stats = []
    baseline_reference = {}
    metric_input = []
    fi_rows = []
    control_rows = []
    inventory = []
    schema_seen = set()

    for ds, qid in QUESTIONS.items():
        # Use scored baseline data for the selected question only.
        base_candidates = sorted((BASELINE_ROOT / ds).glob("qwen2.5-7b*/temp_0.3/metriche_dettaglio.csv"))
        if len(base_candidates) != 1:
            errors.append(f"BASELINE {ds}: trovati {len(base_candidates)} CSV: {base_candidates}")
        else:
            bp = base_candidates[0]
            cols, rows, idcol, candcol = summarize_original(bp, f"BASELINE {ds}", schema, inventory)
            if not idcol:
                errors.append(f"BASELINE {ds}: manca un ID domanda riconosciuto nel CSV")
            else:
                selected = [r for r in rows if str(r.get(idcol, "")).strip() == qid]
                if not selected:
                    errors.append(f"CRITICO: domanda FI {qid} NON PRESENTE nella baseline Orange {ds} T=0.3. Serve controllo dedicato!")
                else:
                    baseline_reference[ds] = selected[0]
                    for r in selected:
                        baseline_rows.append({"dataset": ds, "fi_question_id": qid, "source_csv": str(bp), **r})
                    for col in ("references_json", "qa_pairs_json"):
                        if col == "references_json" or ds == "asqa":
                            observed = {str(r.get(col, "")) for r in selected}
                            if len(observed) != 1 or not next(iter(observed), ""):
                                errors.append(f"BASELINE {ds}: {col} mancante o non coerente fra le ripetizioni")
                    schema.append(f"MATCH BASELINE {ds}: {len(selected)} generazioni per domanda {qid}")
                    if len(selected) != 30:
                        errors.append(f"BASELINE {ds}: match {len(selected)} righe, attese 30")
                    for metric in TIME_COLUMNS:
                        if metric not in cols:
                            continue
                        values = []
                        for r in selected:
                            try:
                                values.append(float(str(r.get(metric, "")).replace(",", ".")))
                            except ValueError:
                                pass
                        if values:
                            baseline_stats.append({
                                "dataset": ds, "question_id": qid, "metric": metric,
                                "n": len(values), "mean": statistics.mean(values),
                                "median": statistics.median(values),
                                "minimum": min(values), "maximum": max(values),
                                "baseline_file": str(bp),
                            })

        for delay in DELAYS:
            for target in TARGETS:
                folder = FI_ROOT / DATASET_FOLDERS[ds] / delay / (target + "_q1") / "t0.3_10rep"
                paths, chosen_location = unique_result_csvs(folder)
                result = {
                    "dataset": ds, "question_id_attesa": qid,
                    "delay": delay, "delay_seconds": float(delay[:-1]), "target": target,
                    "campaign": str(folder), "csv_count": len(paths),
                    "file_location": chosen_location, "n_rows": 0,
                    "answer_field": "", "id_field": "", "question_id_verificato": "NO",
                    "n_answers_nonempty": 0, "status": "",
                }
                if not paths:
                    result["status"] = "CSV_NON_TROVATO"
                    errors.append(f"MANCA FI: {ds}/{delay}/{target}_q1")
                else:
                    qids = []
                    for pp in paths:
                        try:
                            cols, rows, idcol, candcol = summarize_original(
                                pp, f"FI {ds}/{delay}/{target}", schema, inventory
                            ) if (ds, delay, target) in {("asqa", "0.5s", "rknpu_irq_core0"),
                                                   ("asqa", "25s", "drm_open"),
                                                   ("squad", "25s", "rknpu_irq_core1")} else (*read_csv(pp), None, None)
                            if idcol is None:
                                idcol = find_field(cols, QID_COLUMNS)
                                candcol = find_field(cols, ANSWER_COLUMNS)
                            result["n_rows"] += len(rows)
                            result["id_field"] = idcol or result["id_field"]
                            result["answer_field"] = candcol or result["answer_field"]
                            for idx, row in enumerate(rows, 1):
                                rid = str(row.get(idcol, "")).strip() if idcol else ""
                                if rid: qids.append(rid)
                                answer = str(row.get(candcol, "")) if candcol else ""
                                if answer.strip():
                                    result["n_answers_nonempty"] += 1
                                # Prepare inputs for baseline scoring.
                                # Flag missing FI question IDs as unverified.
                                if (answer.strip() and ds in baseline_reference and
                                        (not rid or rid == qid) and
                                        baseline_reference[ds].get("references_json", "") and
                                        (ds != "asqa" or baseline_reference[ds].get("qa_pairs_json", ""))):
                                    ref = baseline_reference[ds]
                                    rep = str(row.get("execution_number", "")).strip() or str(idx)
                                    metric_input.append({
                                        "dataset": ds, "question_id": qid,
                                        "question_id_verificato": "SI" if rid else "NO_ID_NEL_FI",
                                        "execution_number": rep,
                                        "execution_id": f"fi_{ds}_{delay}_{target}_rep{idx}",
                                        "candidate": answer,
                                        "references_json": ref["references_json"],
                                        "qa_pairs_json": ref.get("qa_pairs_json", "") if ds == "asqa" else "",
                                        "target": target, "delay_seconds": float(delay[:-1]),
                                        "source_csv": str(pp),
                                    })
                                fi_rows.append({
                                    "dataset": ds, "question_id_attesa": qid,
                                    "delay_seconds": float(delay[:-1]),
                                    "target": target, "row_in_file": idx,
                                    "question_id_in_csv": rid, "answer_column": candcol,
                                    "candidate": answer, "source_csv": str(pp),
                                    **{f"original_{k}": v for k, v in row.items()},
                                })
                        except Exception as exc:
                            errors.append(f"ERRORE LETTURA {pp}: {exc}")
                    if qids:
                        result["question_id_verificato"] = "SI" if all(q == qid for q in qids) else "NO_MATCH"
                    if qids and any(q != qid for q in qids):
                        errors.append(f"FI {ds}/{delay}/{target}: ID discordanti: {sorted(set(qids))}")
                    if result["n_rows"] != 10:
                        errors.append(f"FI {ds}/{delay}/{target}: {result['n_rows']} righe, attese 10")
                    if not result["answer_field"]:
                        errors.append(f"FI {ds}/{delay}/{target}: campo risposta non riconosciuto")
                    result["status"] = ("OK" if result["n_rows"] == 10 and result["answer_field"] and result["question_id_verificato"] != "NO_MATCH" else "DA_VERIFICARE")
                inventory.append(result)

        for label in ("none_q1", "none_q1post"):
            folder = FI_ROOT / DATASET_FOLDERS[ds] / "0s" / label / "t0.3_10rep"
            paths, _ = unique_result_csvs(folder)
            for pp in paths:
                cols, rows = read_csv(pp)
                candcol = find_field(cols, ANSWER_COLUMNS)
                idcol = find_field(cols, QID_COLUMNS)
                for idx, row in enumerate(rows, 1):
                    control_rows.append({
                        "dataset": ds, "control": label, "question_id_attesa": qid,
                        "question_id_in_csv": row.get(idcol, "") if idcol else "",
                        "candidate": row.get(candcol, "") if candcol else "",
                        "source_csv": str(pp), "row_in_file": idx,
                        **{f"original_{k}": v for k, v in row.items()},
                    })
            schema.append(f"CONTROLLO {ds}/{label}: {sum(x['control']==label and x['dataset']==ds for x in control_rows)} righe")

    for name in ("riepilogo_q1.csv", "riepilogo_load_q1.csv"):
        pp = FI_HOME / name
        if pp.exists():
            cols, rows = read_csv(pp)
            schema.append(f"\n=== {name} ===\nColonne: {', '.join(cols)}\nRighe: {len(rows)}")
            for row in rows[:2]:
                schema.append("ESEMPIO: " + json.dumps(row, ensure_ascii=False)[:1400])
        else:
            errors.append(f"Riepilogo non trovato: {pp}")

    write_csv(OUT / "baseline_domande_fi.csv", baseline_rows)
    write_csv(OUT / "baseline_statistiche_temporali.csv", baseline_stats)
    write_csv(OUT / "fi_q1_grezzi.csv", fi_rows)
    write_csv(OUT / "fi_input_valutazione.csv", metric_input)
    write_csv(OUT / "controlli_q1_grezzi.csv", control_rows)
    write_csv(OUT / "inventario_campagne_q1.csv", inventory)

    n_ok = sum(x['status'] == 'OK' for x in inventory)
    report = [
        "PRIMA VERIFICA: baseline e risposte FI, SENZA CALCOLARE METRICHE O DELTA",
        f"Campagne _q1 trovate con stato OK: {n_ok}/60",
        f"Righe FI grezze: {len(fi_rows)} (attese 600)",
        f"Risposte FI preparate per valutazione: {len(metric_input)} (massimo 600)",
        f"Di cui ID FI non verificato: {sum(r['question_id_verificato'] != 'SI' for r in metric_input)}",
        f"Righe baseline estratte: {len(baseline_rows)} (attese 60)",
        f"Righe controlli FI: {len(control_rows)}",
        "",
        "NOTA: stato OK non certifica che il kernel abbia davvero iniettato il fault.",
        "La verifica degli eventi di iniezione verra' fatta sui log.",
        "Le metriche qualitative vanno calcolate con la stessa pipeline baseline,",
        "fi_input_valutazione.csv contiene references_json e qa_pairs_json ereditati",
        "dalla DOMANDA IDENTICA della baseline. Validare eventuali ID FI assenti.",
        "",
        "ANOMALIE:",
        *(errors or ["Nessuna anomalia di struttura rilevata."]),
        "\nSCHEMA E CAMPIONI:", *schema,
    ]
    (OUT / "DIAGNOSTICA_DA_INVIARE.txt").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report[:15]))
    print("\nFILE GENERATI IN:", OUT)
    print("Invia DIAGNOSTICA_DA_INVIARE.txt per determinare le colonne reali delle risposte FI.")


if __name__ == "__main__":
    main()
