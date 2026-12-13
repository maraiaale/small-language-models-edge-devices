"""Classify first-campaign failure modes per repetition.

Precedence:
    crash > detected > not activated > SDC > timing > masked

Crash: recorded crash or interrupted repetition.
Detected: failed generation or missing TTFT, tokens or delta.
Not activated: no injection, or partial activation with delta < 0.5.
SDC: successful generation with both quality metrics below
     the corresponding control minima, or explicit corruption.
Timing: acceptable quality and delta >= 0.5.
Masked: acceptable quality and delta < 0.5.

Primary quality metrics: Token-F1 for SQuAD and Disambig-F1
for ASQA, combined with BERTScore-F1.

Secondary labels include token-limit truncation and length
deviation beyond 20%. They do not determine the failure mode.

Estimate false positives on non-injected and loading-target runs.
Export classification tables and SDC examples.
"""
from __future__ import annotations
import argparse, collections, re
from pathlib import Path
import numpy as np
import pandas as pd

IRQ = {"rknpu_irq_core0", "rknpu_irq_core1", "rknpu_irq_core2",
       "gk20a_intr_isr_stall", "gk20a_intr_isr_nonstall", "host1x_intr_handle_interrupt"}
LIMITE = {"squad2": 64, "asqa": 768}
SUFFISSI = ("_q1", "_stall1b")


def chiave_da_percorso(p: str):
    parti = re.split(r"[\\/]", str(p))
    mod = next((x for x in parti if re.match(r"(qwen|mistral)", x, re.I)), None)
    ds = next((x for x in parti if x in ("asqa", "squad2")), None)
    rit = next((x for x in parti if re.fullmatch(r"[\d.]+s", x)), None)
    camp = None
    if rit:
        i = parti.index(rit)
        camp = parti[i + 1] if i + 1 < len(parti) else None
    return mod, ds, (float(rit[:-1]) if rit else np.nan), camp


def scoring_files(cart: Path):
    """Return original scoring tables in experimental processing order."""
    files = [
        "OrangePi/Scoring/analisi_fault_q1/metriche/metriche_fi_dettaglio.csv",
        "OrangePi/Scoring/analisi_fault_q1/metriche/metriche_controlli_dettaglio.csv",
        "OrangePi/Scoring/orange_result_fi_primachiamata/SCORING_MISTRAL/metriche_fi_dettaglio.csv",
        "OrangePi/Scoring/orange_result_fi_primachiamata/SCORING_MISTRAL/metriche_controlli_dettaglio.csv",
        "OrangePi/Scoring/orange_result_fi_primachiamata/metriche_65s/metriche_fi_65s_dettaglio.csv",
        "Jetson_Orin/Scoring/metriche_fi_dettaglio.csv",
        "Jetson_Orin/Scoring/metriche_controlli_dettaglio.csv",
    ]
    paths = [cart / f for f in files]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    return paths


def carica_metriche(cart: Path):
    fi, ctl = [], []
    for f in scoring_files(cart):
        d = pd.read_csv(f, encoding="utf-8-sig", low_memory=False)
        if "source_csv" not in d or d.empty:
            continue
        k = d["source_csv"].map(chiave_da_percorso)
        d["modello"] = [x[0] for x in k]; d["dataset"] = [x[1] for x in k]
        d["ritardo_s"] = [x[2] for x in k]; d["campagna"] = [x[3] for x in k]
        d["rep"] = d["rep"] if "rep" in d else d["row_in_file"]
        d["board"] = np.where(d["source_csv"].str.contains("inj_orin"), "orin", "orange")
        d["file_metriche"] = f.name
        keep = ["board", "modello", "dataset", "ritardo_s", "campagna", "rep", "candidate", "generated_tokens",
                "token_f1", "exact_match", "disambig_f1", "bertscore_f1", "rougeL", "file_metriche"]
        d = d[[c for c in keep if c in d]]
        (ctl if "controlli" in f.name else fi).append(d)
    fi, ctl = pd.concat(fi, ignore_index=True), pd.concat(ctl, ignore_index=True)
    fi = fi.drop_duplicates(["board", "modello", "dataset", "ritardo_s", "campagna", "rep"])
    ctl = ctl[ctl["campagna"] == "none_q1"].drop_duplicates(["board", "modello", "dataset", "rep"])
    return fi, ctl


def non_latino(s):
    """Detect non-Latin letters in English responses."""
    return any(ch.isalpha() and not re.match(r"[A-Za-z\u00C0-\u024F]", ch) for ch in str(s))


def degenerata(s):
    w = str(s).split()
    if len(w) < 30:
        return False
    tri = [" ".join(w[i:i + 3]) for i in range(len(w) - 2)]
    return pd.Series(tri).value_counts().iloc[0] / len(tri) > 0.15


LIM_TOK = {"squad2": 64, "asqa": 768}


def frase_ripetuta(s, n_tok, ds, n=3, min_parole=6):
    """Detect repeated sentences in responses reaching the token limit."""
    if ds not in LIM_TOK or not (n_tok >= LIM_TOK[ds] - 1):
        return False
    fr = [re.sub(r"[^a-z0-9 ]", "", f.lower()).split() for f in re.split(r"[.!?\n]+", str(s))]
    fr = [" ".join(f) for f in fr if len(f) >= min_parole]
    return bool(fr) and collections.Counter(fr).most_common(1)[0][1] >= n


def codice(s):
    """Detect code fragments absent from control and loading-target responses."""
    s = str(s)
    return ("```" in s) or ("\\begin" in s) or bool(re.search(r"(^|\n)\s*(def |const |#include|if \{)", s))


def classifica(board, dpr, fi, ctl):
    d = dpr[dpr.esito != "non eseguita"].copy()
    d["gruppo"] = np.where(d.target.isin(IRQ), "IRQ", np.where(d.fase == "caricamento", "caricamento", "inferenza (no IRQ)"))
    d = d.merge(fi[fi.board == board].drop(columns=["board", "generated_tokens"]),
                on=["modello", "dataset", "ritardo_s", "campagna", "rep"], how="left")
    c = ctl[ctl.board == board]
    d["primaria"] = np.where(d.dataset == "squad2", d.token_f1, d.disambig_f1)
    c = c.assign(primaria=np.where(c.dataset == "squad2", c.token_f1, c.disambig_f1))
    rif = c.groupby(["modello", "dataset"]).agg(p_min=("primaria", "min"), p_max=("primaria", "max"),
                                                b_min=("bertscore_f1", "min"), b_max=("bertscore_f1", "max"),
                                                tok_min=("generated_tokens", "min"), tok_max=("generated_tokens", "max"),
                                                tok_med=("generated_tokens", "median"), n_ctl=("rep", "size"))
    d = d.join(rif, on=["modello", "dataset"])

    ok = d.esito == "ok"
    manca = ok & (d.ttft_s.isna() | d.generated_tokens.isna() | d.delta.isna())
    crash = d.esito.str.startswith("crash") | (d.esito == "interrotta")
    det = (~ok & ~crash) | manca
    nonatt = ok & ~manca & ((d.iniezioni_log_campagna == 0) | ((d.iniezioni_log_campagna < d.n_rep_campagna) & (d.delta < 0.5)))
    att = ok & ~manca & ~nonatt
    qual_nota = d.primaria.notna() & d.bertscore_f1.notna()
    sotto = qual_nota & (d.primaria < d.p_min - 1e-9) & (d.bertscore_f1 < d.b_min - 1e-9)
    sopra = qual_nota & ~sotto & ((d.primaria > d.p_max + 1e-9) | (d.bertscore_f1 > d.b_max + 1e-9))
    d["qualita_mancante"] = ok & ~qual_nota
    d["sotto_controllo"], d["sopra_controllo"] = sotto, sopra
    # Explicit corruption classified as SDC.
    d["tag_non_latino"] = d.candidate.map(non_latino)
    d["tag_vuota"] = d.generated_tokens <= 2
    d["tag_degenerata"] = d.candidate.map(degenerata) | pd.Series(
        [frase_ripetuta(c, t, ds) for c, t, ds in zip(d.candidate, d.generated_tokens, d.dataset)], index=d.index)
    d["tag_codice"] = d.candidate.map(codice)
    evidente = d.tag_non_latino | d.tag_vuota | d.tag_degenerata | d.tag_codice
    sdc = att & (sotto | evidente)
    d["cat"] = np.select([crash, det, nonatt, sdc, att & (d.delta >= 0.5), att & (d.delta < 0.5)],
                         ["crash", "detected", "non_att", "SDC", "timing", "masked"], "?")
    # Secondary labels.
    lim = d.dataset.map(LIMITE)
    d["tag_troncata"] = d.generated_tokens >= lim - 1
    d["tag_lunghezza"] = (d.generated_tokens < d.tok_min - 0.2 * d.tok_med) | (d.generated_tokens > d.tok_max + 0.2 * d.tok_med)
    d["board"] = board
    return d, rif


def tabella(d, nome):
    out = []
    for (g, r), x in d.groupby(["gruppo", "ritardo_s"]):
        a = x[x.cat.isin(["SDC", "timing", "masked"])].delta
        q = a.quantile([.25, .5, .75]) if len(a) else pd.Series([np.nan] * 3, index=[.25, .5, .75])
        k = x.cat.value_counts()
        out.append(dict(board=nome, gruppo=g, ritardo_s=r, n=len(x), n_attivate_ok=len(a),
                        delta_med=q[.5], delta_q25=q[.25], delta_q75=q[.75],
                        **{z: int(k.get(z, 0)) for z in ["masked", "timing", "SDC", "detected", "crash", "non_att"]},
                        qualita_mancante=int(x.qualita_mancante.sum()),
                        sopra_controllo=int((x.sopra_controllo & x.cat.isin(["timing", "masked"])).sum())))
    t = pd.DataFrame(out)
    t["o"] = t.gruppo.map({"caricamento": 0, "inferenza (no IRQ)": 1, "IRQ": 2})
    return t.sort_values(["o", "ritardo_s"]).drop(columns="o")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("orange", type=Path); ap.add_argument("orin", type=Path); ap.add_argument("metriche", type=Path)
    ap.add_argument("--out", type=Path, default=Path("fm_qualita"))
    a = ap.parse_args(); a.out.mkdir(exist_ok=True)
    fi, ctl = carica_metriche(a.metriche)
    tabs, tutte, rifs = [], [], []
    for board, cart, nome in (("orange", a.orange, "Orange Pi 5 Plus"), ("orin", a.orin, "Jetson AGX Orin")):
        dpr = pd.read_csv(cart / "delta_per_ripetizione.csv", encoding="utf-8-sig")
        d, rif = classifica(board, dpr, fi, ctl)
        tabs.append(tabella(d, nome)); tutte.append(d); rifs.append(rif.assign(board=board))
    t = pd.concat(tabs); d = pd.concat(tutte, ignore_index=True)
    t.round(3).to_csv(a.out / "tabella_failure_mode.csv", index=False)
    d.to_csv(a.out / "ripetizioni_classificate.csv", index=False)
    pd.concat(rifs).round(3).to_csv(a.out / "intervalli_controllo.csv")
    # Estimate false positives on successful non-injected runs.
    ev = d.cat.isin(["SDC", "timing", "masked"])
    d["insieme_nullo"] = np.where(d.cat == "non_att", "non attivate", np.where(ev & (d.gruppo == "caricamento"), "caricamento (ok)", ""))
    crit = d.sotto_controllo | d.tag_non_latino | d.tag_vuota | d.tag_degenerata | d.tag_codice
    fp = d[d.insieme_nullo != ""].assign(crit=crit).groupby(["board", "insieme_nullo"]).agg(n=("rep", "size"), positivi=("crit", "sum"))
    fp.to_csv(a.out / "controllo_falsi_positivi.csv")
    tag = [c for c in d.columns if c.startswith("tag_")]
    d[d.cat == "SDC"][["board", "modello", "dataset", "target", "ritardo_s", "rep", "generated_tokens", "primaria",
                       "p_min", "bertscore_f1", "b_min"] + tag + ["candidate"]].to_csv(a.out / "esempi_sdc.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.round(2).to_string(index=False))
    print("\nRipetizioni ok senza metriche di qualita':", int(d.qualita_mancante.sum()))
    print("\nFalsi positivi (non attivate sotto il controllo):\n", fp)
    print(f"\nOutput in {a.out.resolve()}")


if __name__ == "__main__":
    main()
