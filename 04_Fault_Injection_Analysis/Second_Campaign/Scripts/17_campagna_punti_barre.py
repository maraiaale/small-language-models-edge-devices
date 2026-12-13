"""Analyze the second Orange Pi NPU IRQ campaign.

The injected delay is 25 s, armed at different request offsets.
Point 0 reuses first-campaign _q1 runs at 25 s.

Injection is identified from IRQ counter increments.
Classify the measured phase as prefill when TTFT increases
by more than 12.5 s relative to the median control, otherwise decode.

SDC requires a successful injected repetition with both
quality metrics below control minima, or explicit corruption.
Use Token-F1 for SQuAD, Disambig-F1 for ASQA and BERTScore-F1.
Corruption indicators include non-Latin letters, at most
two tokens and excessive repetition.

SDC subcategories are descriptive.
Runner logs identify interrupted attempts and crash types.
Crashes after completed cells are counted separately.

Export repetition tables, SDC summaries and figures.
"""
from __future__ import annotations
import argparse, collections, csv, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

csv.field_size_limit(10**9)
MOD = {"mistral": "Mistral-7B", "qwen": "Qwen2.5-7B"}
COLM = {"mistral": "#257de0", "qwen": "#f47230"}           # slot 1 e 2 della palette validata
DSN = {"squad2": "SQuAD 2.0", "asqa": "ASQA"}
# Colors for prefill, decode and completed requests.
C_PRE_F, C_DEC_F, C_FIN_F = "#e6e3f4", "#dff0e6", "#f2f2f2"      # fondi: lilla e verde molto spenti
COLB = {"mistral": "#c8b3de", "qwen": "#89e5d4"}
EDGB = {"mistral": "#7a66a3", "qwen": "#3f9e84"}


# Log parsing
def leggi(p):
    try:
        return Path(p).read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return ""


def modello_da(p):
    s = str(p).lower()
    return "mistral" if "mistral" in s else ("qwen" if "qwen" in s else None)


def ripetizioni(root: Path) -> pd.DataFrame:
    righe = []
    for c in root.rglob("t0.3_10rep"):
        camp = c.parent.name
        ds = next((p for p in c.parts if p in ("asqa", "squad2")), None)
        mod = modello_da(c)
        m = re.match(r"rknpu_irq_(core\d)_(.+)$", camp)
        if not (mod and ds) or (not m and camp not in ("none_q1", "none_q1post")):
            continue
        core, tag = (m.group(1), m.group(2)) if m else ("controllo", camp)
        mm = re.search(r"finestra ([\d.]+)-([\d.]+) s", leggi(c / "README.txt"))
        punto = 0.0 if tag == "q1" else (float(mm.group(1)) if mm and core != "controllo" else None)
        ev = {}
        for l in leggi(c / "logs" / "eventi.log").splitlines():
            f = l.split()
            if len(f) >= 4 and f[0] not in ("SESSION_START", "SESSION_END"):
                r = ev.setdefault(int(f[3]), {})
                r.setdefault(f[0], float(f[1]))
                if f[0] == "REP_END":
                    r["esito"] = f[4] if len(f) > 4 else "ok"
                if f[0] == "REP_CRASH":
                    r["esito"] = "crash"
        for rep in range(1, 11):
            def cnt(n):
                t = re.search(r"IRQ delays injected:\s+(\d+)", leggi(c / "logs" / "stats_per_rep" / f"t0.3_rep{rep}_{n}.txt"))
                return int(t.group(1)) if t else None
            a, b = cnt("warm") if cnt("warm") is not None else cnt("begin"), cnt("end")
            fs = sorted((c / "results" / "rep_csv").glob(f"*_rep{rep}.csv"))
            r = {}
            if fs:
                with open(fs[0], encoding="utf-8-sig", newline="") as fh:
                    rr = list(csv.DictReader(fh)); r = rr[0] if rr else {}
            e = ev.get(rep, {})
            num = lambda k: float(r[k]) if r.get(k) not in (None, "") else np.nan
            righe.append(dict(modello=mod, dataset=ds, target=core, campagna=camp, tag=tag, punto=punto, rep=rep,
                              esito=e.get("esito", "assente"), armata="FI_ARMED" in e,
                              iniettate=(b - a) if (a is not None and b is not None and core != "controllo") else 0,
                              ttft_s=num("ttft_s"), total_latency_s=num("total_latency_s"),
                              generated_tokens=num("generated_tokens"), candidate=r.get("candidate", "")))
    return pd.DataFrame(righe)


def crash_runner(root: Path) -> pd.DataFrame:
    att = []
    for f in root.rglob("night.log"):
        mod = modello_da(f); cur = None; tutti = []
        for l in leggi(f).splitlines():
            msg = l[20:]
            m = re.match(r"AVVIO (\S+) (\S+)(?: \S+)? pq=([\d.]+).*?tag=(\S+) reps=(\d+) \(tentativo (\d+)\)", msg)
            if m:
                if cur and cur["esito"] is None:
                    cur["esito"] = "riavvio non comandato della board"
                a, b, pq, tag, reps, tent = m.groups()
                tgt, ds = (a, b) if a.startswith("irq") else (None, a)
                cur = dict(modello=mod, target=tgt, dataset=ds, tag=tag, punto=float(pq), tentativo=int(tent),
                           esito=None, ok_prima=None)
                tutti.append(cur); continue
            if msg.startswith("=== avvio"):
                if cur and cur["esito"] is None:
                    cur["esito"] = "riavvio non comandato della board"
                continue
            m = re.match(r"FINE (\S+) rc=(\d+) rep_ok=(\d+)", msg)
            if m and cur and cur["esito"] is None:
                cur["esito"] = "completata" if int(m.group(3)) >= 10 else f"interrotta (rc={m.group(2)})"; continue
            if re.match(r"NPU bloccata (durante|dopo) ", msg) and cur:
                cur["esito"] = "NPU bloccata (iommu domain time out), riavvio dal runner"; continue
            if re.match(r"(timeout cella|tempo massimo superato per) ", msg) and cur and cur["esito"] is None:
                cur["esito"] = "timeout della cella"; continue
            m = re.match(r"rinominata cella parziale (\S+) \(ok=(\d+)\)", msg)
            if m:
                prev = [a for a in tutti if (a["target"] or "") + a["dataset"] + a["tag"] == m.group(1)]
                if prev:
                    prev[-1]["ok_prima"] = int(m.group(2))
        att += tutti
    d = pd.DataFrame(att)
    if d.empty:
        return d
    d = d[d.tag.str.match(r"_(f|g|p)\d") & d.target.notna()].reset_index(drop=True)
    d["chiave"] = d.target + d.dataset + d.tag
    ultimo = d.groupby(["modello", "chiave"]).tentativo.transform("max") == d.tentativo
    cr = d.esito != "completata"
    d["quando"] = np.where(cr & d.ok_prima.notna(), "durante una ripetizione",
                           np.where(cr & ultimo, "dopo la fine della cella", np.where(cr, "ignoto", "")))
    d["rip_crash"] = np.where(cr & d.ok_prima.notna(), d.ok_prima.fillna(-1) + 1, np.nan)
    d["core"] = d.target.str.replace("irq", "core")
    return d[cr]


# Metrics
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


def metriche(cart: Path):
    fi, ctl = [], []
    for f in scoring_files(cart):
        d = pd.read_csv(f, encoding="utf-8-sig", low_memory=False)
        if "source_csv" not in d or d.empty:
            continue
        d = d[~d.source_csv.astype(str).str.contains("orin", case=False)]   # solo Orange Pi
        if d.empty:
            continue
        p = d.source_csv.astype(str)
        parti = p.str.split(r"[\\/]")
        d["modello"] = p.map(modello_da)
        d["dataset"] = parti.map(lambda x: next((y for y in x if y in ("asqa", "squad2")), None))
        d["campagna"] = parti.map(lambda x: x[x.index("t0.3_10rep") - 1] if "t0.3_10rep" in x else None)
        d["a25"] = p.str.contains(r"[\\/]25s[\\/]") | ~p.str.contains(r"[\\/]\d+(?:\.\d+)?s[\\/]")
        rep_file = p.str.extract(r"_rep(\d+)\.csv$", expand=False).astype(float)   # se lo scoring legge rep_csv
        d["rep"] = rep_file.fillna(d["rep"] if "rep" in d else d["row_in_file"]).astype(int)
        keep = ["modello", "dataset", "campagna", "rep", "a25", "token_f1", "disambig_f1", "bertscore_f1"]
        d = d[[c for c in keep if c in d]]
        (ctl if "controlli" in f.name else fi).append(d)
    fi = pd.concat(fi).query("a25").drop_duplicates(["modello", "dataset", "campagna", "rep"])
    ctl = pd.concat(ctl)
    ctl = ctl[ctl.campagna == "none_q1"].drop_duplicates(["modello", "dataset", "rep"])
    return fi, ctl


def metriche_esterne(f: Path) -> pd.DataFrame:
    """Read external scoring tables with variable column names."""
    d = pd.read_csv(f, encoding="utf-8-sig", low_memory=False)
    low = {c.lower().strip(): c for c in d.columns}
    col = lambda *nomi: next((low[n] for n in nomi if n in low), None)
    testo = d.astype(str)
    # Campaign cell path.
    c_path = next((c for c in d.columns if testo[c].str.contains(r"rknpu_irq_core\d_", regex=True).mean() > 0.05), None)
    out = pd.DataFrame(index=d.index)
    src = testo[c_path] if c_path else pd.Series("", index=d.index)
    out["campagna"] = src.str.extract(r"(rknpu_irq_core\d_[A-Za-z0-9]+)", expand=False)
    c_mod = col("modello", "model")
    out["modello"] = (testo[c_mod] if c_mod else src).str.lower().map(
        lambda v: "mistral" if "mistral" in v else ("qwen" if "qwen" in v else None))
    out["modello"] = out["modello"].fillna(src.map(modello_da))
    c_ds = col("dataset", "benchmark")
    ds = (testo[c_ds] if c_ds else src).str.lower()
    out["dataset"] = np.where(ds.str.contains("asqa"), "asqa", np.where(ds.str.contains("squad"), "squad2", None))
    c_rep = col("rep", "ripetizione", "repetition", "execution_number", "row_in_file")
    rep_path = src.str.extract(r"_rep(\d+)\.csv", expand=False).astype(float)
    out["rep"] = rep_path.fillna(pd.to_numeric(d[c_rep], errors="coerce") if c_rep else np.nan)
    for nome, cand in (("token_f1", ("token_f1", "f1", "token-f1")),
                       ("disambig_f1", ("disambig_f1", "disambig-f1", "disambiguation_f1")),
                       ("bertscore_f1", ("bertscore_f1", "bert_f1", "bertscore"))):
        c = col(*cand)
        out[nome] = pd.to_numeric(d[c], errors="coerce") if c else np.nan
    out["a25"] = ~src.str.contains(r"[\\/]\d+(?:\.\d+)?s[\\/]") | src.str.contains(r"[\\/]25s[\\/]")
    out = out[out.a25]
    ok = out.dropna(subset=["campagna", "modello", "dataset", "rep"])
    ok = ok.assign(rep=ok.rep.astype(int))
    print(f"{f.name}: {len(d)} righe, riconosciute {len(ok)} "
          f"(percorso='{c_path}', modello='{c_mod}', dataset='{c_ds}', rep='{c_rep}')")
    print("   per modello:", ok.groupby("modello").size().to_dict(),
          "| colonne metriche trovate:", {k: col(*v) for k, v in (("token_f1", ("token_f1", "f1", "token-f1")),
          ("disambig_f1", ("disambig_f1", "disambig-f1", "disambiguation_f1")),
          ("bertscore_f1", ("bertscore_f1", "bert_f1", "bertscore")))})
    if len(ok) == 0:
        print("   NESSUNA riga riconosciuta: mandami l'intestazione e due righe del file.")
    return ok


def non_latino(s):
    """Detect non-Latin letters in English responses."""
    return any(ch.isalpha() and not re.match(r"[A-Za-z\u00C0-\u024F]", ch) for ch in str(s))


def degenerata(s):
    w = str(s).split()
    if len(w) < 30:
        return False
    tri = pd.Series([" ".join(w[i:i + 3]) for i in range(len(w) - 2)])
    return tri.value_counts().iloc[0] / len(tri) > 0.15


LIM_TOK = {"squad2": 64, "asqa": 768}


def frase_ripetuta(s, n_tok, ds, n=3, min_parole=6):
    """Detect repeated sentences or lines in responses reaching the token limit."""
    if ds not in LIM_TOK or not (n_tok >= LIM_TOK[ds] - 1):
        return False
    fr = [re.sub(r"[^a-z0-9 ]", "", f.lower()).split() for f in re.split(r"[.!?\n]+", str(s))]
    fr = [" ".join(f) for f in fr if len(f) >= min_parole]
    return bool(fr) and collections.Counter(fr).most_common(1)[0][1] >= n


def codice(s):
    """Detect code fragments absent from control and loading-target responses."""
    s = str(s)
    return ("```" in s) or ("\\begin" in s) or bool(re.search(r"(^|\n)\s*(def |const |#include|if \{)", s))


def categoria(r):
    s = str(r.candidate)
    if non_latino(s):
        return "lingua"
    if degenerata(s) or frase_ripetuta(s, r.generated_tokens, r.dataset):
        return "loop"
    if r.generated_tokens <= 2 or re.search(r"[\u0600-\u06FF\u0590-\u05FF\u0300-\u036F]", s):
        return "token estraneo"
    if re.search(r"(^|\n)\s*(user|assistant|system)\s*[:\n]|<\|im_|\*\*\*\*|助手", s, re.I):
        return "formato"
    if r.generated_tokens >= 2 * r.tok_max:
        return "prolisso"
    return "qualita' (altro)"


# Main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seconda", type=Path); ap.add_argument("metriche", type=Path)
    ap.add_argument("--out", type=Path, default=Path("campagna_barre"))
    ap.add_argument("--senza-crash", action="store_true",
                    help="non conta i tentativi interrotti (celle *_interrotta*): niente crash in figura e tabella")
    ap.add_argument("--torte", action="store_true", help="aggiunge sdc_torte.png: torte per modello, dataset e fase")
    ap.add_argument("--metriche-seconda", type=Path, nargs="*", default=[],
                    help="CSV di dettaglio delle metriche della seconda campagna, calcolato a parte")
    a = ap.parse_args(); a.out.mkdir(exist_ok=True)

    d = ripetizioni(a.seconda)
    ctl_rep = d[(d.target == "controllo") & (d.tag == "none_q1")]
    base = ctl_rep.groupby(["modello", "dataset"]).agg(ttft_ctl=("ttft_s", "median"), tok_max=("generated_tokens", "max"))
    x = d[d.target != "controllo"].join(base, on=["modello", "dataset"])
    x["iniettata"] = x.iniettate >= 1
    x["fase"] = np.where(~x.iniettata, "non iniettata", np.where(x.ttft_s - x.ttft_ctl > 12.5, "prefill", "decode"))

    fi, ctl = metriche(a.metriche)
    for f in a.metriche_seconda:
        extra = metriche_esterne(f)
        # Check scoring consistency for shared _q1 runs.
        k = ["modello", "dataset", "campagna", "rep"]
        cmp = fi.merge(extra, on=k, suffixes=("_1", "_2"))
        if len(cmp):
            diffs = {m: float((cmp[m + "_1"] - cmp[m + "_2"]).abs().max()) for m in ("token_f1", "disambig_f1", "bertscore_f1")}
            print(f"   coerenza con la prima campagna su {len(cmp)} ripetizioni _q1, differenza massima: "
                  + ", ".join(f"{m}={v:.4f}" for m, v in diffs.items())
                  + ("  -> stesso scoring" if all((v != v) or v < 1e-3 for v in diffs.values()) else "  -> ATTENZIONE: scoring diverso"))
        # Reuse first-campaign metrics for point 0.
        fi = pd.concat([fi, extra]).drop_duplicates(k)
    x = x.merge(fi.drop(columns="a25"), on=["modello", "dataset", "campagna", "rep"], how="left")
    ctl["primaria"] = np.where(ctl.dataset == "squad2", ctl.token_f1, ctl.disambig_f1)
    rif = ctl.groupby(["modello", "dataset"]).agg(p_min=("primaria", "min"), b_min=("bertscore_f1", "min"))
    x = x.join(rif, on=["modello", "dataset"])
    x["primaria"] = np.where(x.dataset == "squad2", x.token_f1, x.disambig_f1)
    x["qualita_nota"] = x.primaria.notna() & x.bertscore_f1.notna()
    sotto = x.qualita_nota & (x.primaria < x.p_min - 1e-9) & (x.bertscore_f1 < x.b_min - 1e-9)
    x["frase_ripetuta"] = [frase_ripetuta(c, t, ds) for c, t, ds in zip(x.candidate, x.generated_tokens, x.dataset)]
    x["codice"] = x.candidate.map(codice)
    evid = x.candidate.map(non_latino) | (x.generated_tokens <= 2) | x.candidate.map(degenerata) | x.frase_ripetuta | x.codice
    x["sdc"] = x.iniettata & (x.esito == "ok") & (sotto | evid)
    def vecchio_nl(t):   # regola precedente: >20% di lettere non latine
        al = [c for c in str(t) if c.isalpha()]
        return bool(al) and sum(1 for c in al if not re.match(r"[A-Za-z\u00C0-\u024F]", c)) / len(al) > 0.2
    vecchia = x.candidate.map(vecchio_nl) | (x.generated_tokens <= 2) | x.candidate.map(degenerata)
    nuovi = x[x.sdc & ~sotto & ~vecchia]
    print(f"SDC aggiunti dalle regole nuove (frase ripetuta, codice, lettera non latina) ({len(nuovi)}):")
    for r in nuovi.itertuples():
        print(f"   {r.modello} {r.dataset} armo {r.punto:g} s {r.campagna} rep {r.rep} ({int(r.generated_tokens)} token)")
    x["categoria"] = ""
    x.loc[x.sdc, "categoria"] = x[x.sdc].apply(categoria, axis=1)
    x.to_csv(a.out / "ripetizioni.csv", index=False)
    mancano = x[x.iniettata & ~x.qualita_nota]
    if len(mancano):
        print(f"ATTENZIONE: {len(mancano)} ripetizioni iniettate senza metriche di qualita' "
              f"(SDC solo da corruzione evidente). Celle: {sorted(mancano.campagna.unique())[:8]}...")

    cr = crash_runner(a.seconda)
    if a.senza_crash:
        cr = cr.iloc[0:0]
    cr.to_csv(a.out / "crash.csv", index=False)
    crd = cr[cr.quando == "durante una ripetizione"]

    g = x.groupby(["dataset", "punto", "modello"])
    s = pd.DataFrame({"iniettate": g.iniettata.sum(), "sdc": g.sdc.sum(),
                      "fase": g.fase.agg(lambda f: "/".join(sorted(set(f) - {"non iniettata"})) or "non iniettata"),
                      "senza_qualita": g.apply(lambda t: int((t.iniettata & ~t.qualita_nota).sum()))}).reset_index()
    cc = crd.groupby(["dataset", "punto", "modello"]).size().rename("crash")
    s = s.join(cc, on=["dataset", "punto", "modello"]).fillna({"crash": 0})
    s["crash"] = s.crash.astype(int)
    s["pct_sdc"] = 100 * s.sdc / s.iniettate.replace(0, np.nan)
    s.to_csv(a.out / "riepilogo_punti.csv", index=False)
    x[x.sdc][["modello", "dataset", "punto", "target", "rep", "fase", "categoria", "generated_tokens", "primaria",
              "bertscore_f1", "candidate"]].to_csv(a.out / "sdc_casi.csv", index=False)

    tot = s.groupby("modello")[["iniettate", "sdc", "crash"]].sum()
    p0 = s[s.punto == 0].sdc.sum(); n0 = s[s.punto == 0].iniettate.sum()
    print(f"Punto 0: {p0}/{n0} SDC (atteso 34/120)")
    pv = s.pivot_table(index=["dataset", "punto"], columns="modello", values=["iniettate", "sdc", "crash"], aggfunc="sum")
    print(pv.to_string())
    print(tot)
    print(x[x.sdc].groupby(["modello", "categoria"]).size())
    tempi = ctl_rep.groupby(["modello", "dataset"]).agg(ttft=("ttft_s", "median"), fine=("total_latency_s", "median"),
                                                       fine_max=("total_latency_s", "max"))
    tempi.round(2).to_csv(a.out / "tempi_controllo.csv")
    figura(s, a.out, provvisoria=len(mancano) > 0, crash=not a.senza_crash)
    print(f"Uscite in {a.out.resolve()}")


def figura(s, out, provvisoria=False, crash=True):
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.8})
    # Punti tolti: quelli dove almeno un modello non e' stato iniettato (n.i.) o eseguito (n.d.)
    # e nessuno dei due ha SDC. Se un modello ha SDC il punto resta.
    tieni = set()
    for (ds, p), g in s.groupby(["dataset", "punto"]):
        mancante = len(g) < 2 or (g.iniettate == 0).any()
        if not mancante or (g.sdc > 0).any():
            tieni.add((ds, p))
    s = s[[(d, p) in tieni for d, p in zip(s.dataset, s.punto)]]
    npunti = [s[s.dataset == d].punto.nunique() for d in ("squad2", "asqa")]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": npunti}, sharey=True)
    ymax = max(10, np.ceil(np.nanmax(s.pct_sdc.fillna(0)) * 1.12 / 10) * 10)
    for ax, ds in zip(axs, ("squad2", "asqa")):
        t = s[s.dataset == ds]
        punti = sorted(t.punto.unique())
        xs = np.arange(len(punti))
        # Separate measured prefill and decode phases.
        fasi = [set(t[t.punto == p].fase) - {"non iniettata"} for p in punti]
        pre = [i for i, f in enumerate(fasi) if f == {"prefill"}]
        dec = [i for i, f in enumerate(fasi) if f == {"decode"}]
        if pre and dec:
            b = (max(pre) + min(dec)) / 2
            ax.axvline(b, color="#6b6b6b", lw=0.7, ls="-", zorder=2)
            box = dict(boxstyle="round,pad=0.3,rounding_size=0.25", fc="white", ec="#9a9a9a", lw=0.6)
            ax.text(b - 0.15, ymax * 0.96, "Prefill", ha="right", va="top", fontsize=7, color="#333333", weight="bold", bbox=box, zorder=5)
            ax.text(len(punti) - 0.5 - 0.15, ymax * 0.96, "Decode", ha="right", va="top", fontsize=7, color="#333333", weight="bold", bbox=box, zorder=5)
        w = 0.38
        for j, m in enumerate(("mistral", "qwen")):
            off = (j - 0.5) * w
            for i, p in enumerate(punti):
                r = t[(t.punto == p) & (t.modello == m)]
                xx = i + off
                if r.empty:
                    continue
                r = r.iloc[0]
                if r.iniettate > 0:
                    if r.pct_sdc > 0:
                        ax.bar(xx, r.pct_sdc, width=w * 0.92, color=COLB[m], edgecolor=EDGB[m], lw=0.7, zorder=3)
                if crash and r.crash:
                    ax.plot(xx, ymax * 0.93, marker="X", ms=5, color="#dc3c3d", mec="white", mew=0.5, zorder=5,
                            clip_on=False)
                    ax.text(xx, ymax * 0.86, str(int(r.crash)), ha="center", va="top", fontsize=5.5,
                            color="#1f1f1f", zorder=5)
        ax.set_xticks(xs); ax.set_xticklabels([f"{p:g}" for p in punti])
        ax.set_xlim(-0.5, len(punti) - 0.5); ax.set_ylim(0, ymax)
        ax.set_title(DSN[ds], fontsize=8, loc="left", pad=3)
        ax.yaxis.grid(True, ls=":", color="#b0b0b0", lw=0.6); ax.set_axisbelow(True)
        ax.tick_params(labelsize=7, length=2.5, pad=2)
    axs[0].set_ylabel("SDC (% of injected runs)", fontsize=7.5)
    h = [Patch(fc=COLB["mistral"], ec=EDGB["mistral"], label=MOD["mistral"]),
         Patch(fc=COLB["qwen"], ec=EDGB["qwen"], label=MOD["qwen"]),

         Line2D([], [], marker="X", ls="", color="#dc3c3d", mec="white", ms=6, label="crashes (count)")][:3 if crash else 2]
    fig.legend(handles=h, loc="upper center", ncol=len(h), frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0.035, 1, 0.93))
    fig.text(0.5, 0.0, "Arming time from request start (s)", ha="center", va="bottom", fontsize=7.5)
    if provvisoria:
        fig.text(0.5, 0.5, "PROVISIONAL: quality metrics missing for points > 0", ha="center", va="center",
                 fontsize=11, color="#dc3c3d", alpha=0.35, rotation=12, zorder=10)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"sdc_punti.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def figura_tempo(s, tempi, out):
    """Plot SDC rates by arming point and elapsed time.
    
    Show median control TTFT and completion time, measured injection
    phases and the estimated prefill-to-decode transition interval.
    """
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.8})
    CPRE, CDEC = "#5a8fd0", "#e8955f"
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.0), gridspec_kw={"height_ratios": [2.3, 1]})
    ymax = max(10, np.ceil(np.nanmax(s.pct_sdc.fillna(0)) * 1.12 / 10) * 10)
    for c, ds in enumerate(("squad2", "asqa")):
        t = s[s.dataset == ds]
        punti = sorted(t.punto.unique()); pos = {p: i for i, p in enumerate(punti)}
        pre = sorted(t[t.fase == "prefill"].punto.unique()); dec = sorted(t[t.fase == "decode"].punto.unique())
        # Upper panel: SDC bars.
        ax = axs[0, c]
        if pre and dec:
            b = (pos[max(pre)] + pos[min(dec)]) / 2
            ax.axvspan(-0.6, b, color="#eaf2fb", zorder=0, lw=0); ax.axvspan(b, len(punti) - 0.4, color="#fdf0e7", zorder=0, lw=0)
            ax.text(b / 2 - 0.3, ymax * 0.97, "prefill", ha="center", va="top", fontsize=6.5, color="#5a7fa8")
            ax.text((b + len(punti) - 0.4) / 2, ymax * 0.97, "decode", ha="center", va="top", fontsize=6.5, color="#b0714a")
        w = 0.38
        for j, m in enumerate(("mistral", "qwen")):
            for _, r in t[t.modello == m].iterrows():
                xx = pos[r.punto] + (j - 0.5) * w
                if r.iniettate == 0:
                    ax.text(xx, ymax * 0.01, "n.i.", ha="center", va="bottom", fontsize=5.3, color="#6b6b6b", rotation=90)
                elif r.pct_sdc > 0:
                    ax.bar(xx, r.pct_sdc, width=w * 0.92, color=COLM[m], edgecolor="white", lw=0.5, zorder=3)
                    ax.text(xx, r.pct_sdc + ymax * 0.015, f"{int(r.sdc)}/{int(r.iniettate)}", ha="center",
                            va="bottom", fontsize=5, rotation=90, zorder=4)
        ax.set_xlim(-0.6, len(punti) - 0.4); ax.set_ylim(0, ymax)
        ax.set_xticks(range(len(punti))); ax.set_xticklabels([f"{p:g}" for p in punti], fontsize=6.5)
        ax.set_title(DSN[ds], fontsize=8.5, loc="left")
        ax.yaxis.grid(True, ls=":", color="#b0b0b0", lw=0.6); ax.set_axisbelow(True)
        ax.tick_params(labelsize=7, length=2.5, pad=2)
        ax.set_xlabel("Arming point (s from request start)", fontsize=7)
        if c == 0: ax.set_ylabel("SDC (% of injected runs)", fontsize=7.5)
        # Lower panel: timeline in seconds.
        ax = axs[1, c]
        tmax = max(tempi.loc[(m, ds)].fine_max for m in ("mistral", "qwen") if (m, ds) in tempi.index)
        if pre and dec:
            ax.axvspan(max(pre), min(dec), ymin=0, ymax=1, facecolor="none", hatch="////", edgecolor="#9a9a9a",
                       lw=0, zorder=0)
            ax.text((max(pre) + min(dec)) / 2, 2.45, f"NPU prefill ends\n{max(pre):g}\u2013{min(dec):g} s",
                    ha="center", va="bottom", fontsize=5.6, color="#555555")
        for j, m in enumerate(("mistral", "qwen")):
            if (m, ds) not in tempi.index: continue
            tt = tempi.loc[(m, ds)]; y = 1.4 - j * 0.8
            ax.barh(y, tt.ttft, left=0, height=0.34, color=CPRE, zorder=2)
            ax.barh(y, tt.fine - tt.ttft, left=tt.ttft, height=0.34, color=CDEC, zorder=2)
            ax.plot([tt.fine, tt.fine_max], [y, y], color=CDEC, lw=1, zorder=2)
            ax.plot([tt.fine_max] * 2, [y - 0.1, y + 0.1], color=CDEC, lw=1, zorder=2)
            ax.text(tt.ttft / 2, y, f"{tt.ttft:.1f}", ha="center", va="center", fontsize=5.5, color="white", zorder=3)
            ax.text((tt.ttft + tt.fine) / 2, y, f"{tt.ttft:.1f}\u2013{tt.fine:.1f}", ha="center", va="center",
                    fontsize=5.5, color="white", zorder=3)
            ax.text(-0.015 * tmax, y, MOD[m].split("-")[0], ha="right", va="center", fontsize=6, color=COLM[m],
                    weight="bold")
        for p in punti:
            ff = t[t.punto == p].fase.dropna()
            col = CPRE if (ff == "prefill").any() else CDEC if (ff == "decode").any() else "#b0b0b0"
            ax.plot(p, 2.15, marker="v", ms=4, color=col, zorder=3, clip_on=False)
        ax.set_xlim(-0.02 * tmax, tmax * 1.03); ax.set_ylim(0.75, 2.4 + (0.9 if pre and dec else 0))
        ax.set_yticks([]); [ax.spines[k].set_visible(False) for k in ("left", "right", "top")]
        ax.tick_params(labelsize=6.5, length=2.5, pad=2)
        ax.set_xlabel("Time from request start (s) \u2014 control runs", fontsize=7)
    h = [Patch(fc=COLM["mistral"], label=MOD["mistral"]), Patch(fc=COLM["qwen"], label=MOD["qwen"]),
         Patch(fc=CPRE, label="prefill (0 \u2192 median TTFT)"), Patch(fc=CDEC, label="decode (TTFT \u2192 median end; whisker = max)"),
         Line2D([], [], marker="v", ls="", color="#555555", ms=4, label="arming points")]
    fig.legend(handles=h, loc="upper center", ncol=5, frameon=False, fontsize=6, bbox_to_anchor=(0.5, 1.0),
               handlelength=1.2, columnspacing=1.0)
    fig.tight_layout(rect=(0.02, 0, 1, 0.95), h_pad=0.6, w_pad=1.2)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"sdc_tempo.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


CAT_ORD = ["prolisso", "lingua", "loop", "token estraneo", "formato", "qualita' (altro)"]
CAT_EN = {"prolisso": "verbose/truncated", "lingua": "language switch", "loop": "repetition loop",
          "token estraneo": "spurious token", "formato": "format break", "qualita' (altro)": "quality drop (other)"}
CAT_COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#9a9a9a"]   # slot 1-5 validati + grigio


def torte(x, out):
    """Plot injected repetitions by execution phase and SDC outcome.
    
    Inner ring: measured phase.
    Outer ring: SDC outcome within each phase.
    """
    v = x[x.iniettata & (x.esito == "ok")]
    C_PRE, C_DEC = "#9cc3ec", "#f5b48c"            # fase (fondo della figura a barre, piu' saturo)
    C_SDC, C_NO = "#c0392b", "#e3e8ee"
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.9))
    for ax, (m, ds) in zip(axs, [("mistral", "squad2"), ("mistral", "asqa"), ("qwen", "squad2"), ("qwen", "asqa")]):
        t = v[(v.modello == m) & (v.dataset == ds)]
        npre, ndec = int((t.fase == "prefill").sum()), int((t.fase == "decode").sum())
        kp = int((t.sdc & (t.fase == "prefill")).sum()); kd = int((t.sdc & (t.fase == "decode")).sum())
        kw = dict(startangle=90, counterclock=False)
        ax.pie([kp, npre - kp, kd, ndec - kd], colors=[C_SDC, C_NO, C_SDC, C_NO], radius=1.0,
               wedgeprops=dict(width=0.26, edgecolor="white", linewidth=1.2), **kw)
        ax.pie([npre, ndec], colors=[C_PRE, C_DEC], radius=0.72,
               wedgeprops=dict(width=0.16, edgecolor="white", linewidth=1.2), **kw)
        n, k = npre + ndec, kp + kd
        ax.text(0, 0.07, f"{100 * k / n:.1f}%" if n else "n.d.", ha="center", va="center", fontsize=10.5,
                weight="bold", color="#1f1f1f")
        ax.text(0, -0.2, f"{k}/{n} SDC", ha="center", va="center", fontsize=6.2, color="#555555")
        ax.set_title(f"{MOD[m]}\n{DSN[ds]}", fontsize=7.5, pad=1)
        pct = lambda a, b: f"{100 * a / b:.0f}%" if b else "--"
        fasi = f"prefill {kp}/{npre} ({pct(kp, npre)})\ndecode {kd}/{ndec} ({pct(kd, ndec)})"
        tipi = t[t.sdc].categoria.value_counts()
        righe = [f"{CAT_EN[c]} {int(tipi[c])}" for c in CAT_ORD if c in tipi]
        ax.text(0, -1.2, fasi, ha="center", va="top", fontsize=6.4, color="#1f1f1f", weight="bold", linespacing=1.2)
        ax.text(0, -1.62, "\n".join(righe) if righe else "no SDC", ha="center", va="top", fontsize=5.6,
                color="#555555", linespacing=1.15)
        ax.set_aspect("equal")
    h = [Patch(fc=C_PRE, label="delay in prefill"), Patch(fc=C_DEC, label="delay in decode"),
         Patch(fc=C_SDC, label="SDC"), Patch(fc=C_NO, label="no SDC (timing degradation)")]
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.03))
    fig.text(0.5, 0.955, "inner ring: phase hit by the delay  ·  outer ring: outcome within that phase",
             ha="center", va="top", fontsize=5.8, color="#6b6b6b")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.02, wspace=0.08)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"sdc_torte.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def torte_tempo(s, x, tempi, out):
    """Map arming points onto the control request timeline.
    
    Angles represent elapsed time. Phase counts use measured TTFT
    changes in injected repetitions, not the nominal arming phase.
    """
    from matplotlib.patches import Wedge
    v = x[x.iniettata & (x.esito == "ok")]
    C_PRE, C_DEC, C_DOPO, C_SDC = "#b7aef0", "#9fd8c4", "#ececec", "#1a73e8"
    pmax = max(10.0, float(np.nanmax(s.pct_sdc.fillna(0))))
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 3.3))
    for ax, (m, ds) in zip(axs, [("mistral", "squad2"), ("mistral", "asqa"), ("qwen", "squad2"), ("qwen", "asqa")]):
        t = s[(s.modello == m) & (s.dataset == ds)].sort_values("punto")
        tt = tempi.loc[(m, ds)]
        T = max(tt.fine, t.punto.max() * 1.06)                 # giro completo in secondi
        ang = lambda sec: 90 - 360 * sec / T
        R0, R1 = 0.62, 0.86                                     # anello delle fasi
        for a0, a1, col in ((0, tt.ttft, C_PRE), (tt.ttft, tt.fine, C_DEC), (tt.fine, T, C_DOPO)):
            if a1 > a0:
                ax.add_patch(Wedge((0, 0), R1, ang(a1), ang(a0), width=R1 - R0, fc=col, ec="white", lw=1.0))
        # punti di armo: tacca sull'anello, scritta con il tempo (e la % di SDC se > 0).
        # Le scritte di ogni lato vengono distanziate in verticale e collegate alla tacca con una lineetta.
        et = []
        for _, r in t.iterrows():
            th = np.deg2rad(ang(r.punto)); c, sn = np.cos(th), np.sin(th)
            ni = r.iniettate == 0; sdc = (not ni) and r.pct_sdc > 0
            lab = f"{r.punto:g} s" + (" n.i." if ni else f"  {r.pct_sdc:.0f}%" if sdc else "")
            col = "#9a9a9a" if ni else C_SDC if sdc else "#555555"
            ax.plot([R1 * c, (R1 + 0.06) * c], [R1 * sn, (R1 + 0.06) * sn], color=col if sdc else "#4a4a4a",
                    lw=1.4 if sdc else 0.7)
            et.append(dict(c=c, sn=sn, lab=lab, col=col, ni=ni, sdc=sdc, lato=1 if c > -1e-9 else -1))
        GAP = 0.19
        for lato in (1, -1):
            e = sorted([q for q in et if q["lato"] == lato], key=lambda q: -q["sn"])
            ys = [1.08 * q["sn"] for q in e]
            for i in range(1, len(ys)):                      # dall'alto verso il basso
                ys[i] = min(ys[i], ys[i - 1] - GAP)
            for i in range(len(ys) - 2, -1, -1):             # e ritorno, per non scendere troppo
                ys[i] = max(ys[i], ys[i + 1] + GAP)
            for q, y in zip(e, ys):
                xr = lato * (np.sqrt(max(1.12 ** 2 - y * y, 0.0)) + 0.10)
                x0, y0 = (R1 + 0.06) * q["c"], (R1 + 0.06) * q["sn"]
                ax.plot([x0, xr - lato * 0.03], [y0, y], color="#b5b5b5", lw=0.4, zorder=1)
                ax.text(xr, y, q["lab"], ha="left" if lato > 0 else "right", va="center",
                        fontsize=5.3 if q["sdc"] else 5, color=q["col"], style="italic" if q["ni"] else "normal",
                        weight="bold" if q["sdc"] else "normal")
        tv = v[(v.modello == m) & (v.dataset == ds)]
        n, k = len(tv), int(tv.sdc.sum())
        ax.text(0, 0.08, f"{100 * k / n:.1f}%" if n else "n.d.", ha="center", va="center", fontsize=9.5,
                weight="bold", color="#1f1f1f")
        ax.text(0, -0.13, f"{k}/{n} SDC", ha="center", va="center", fontsize=5.8, color="#555555")
        npre, ndec = int((tv.fase == "prefill").sum()), int((tv.fase == "decode").sum())
        kp = int((tv.sdc & (tv.fase == "prefill")).sum()); kd = int((tv.sdc & (tv.fase == "decode")).sum())
        pct = lambda a, b: f"{100 * a / b:.0f}%" if b else "--"
        ax.text(0, -1.6, f"prefill 0\u2013{tt.ttft:.1f} s \u00b7 decode {tt.ttft:.1f}\u2013{tt.fine:.1f} s",
                ha="center", va="top", fontsize=5.6, color="#555555")
        ax.text(0, -1.87, f"prefill {kp}/{npre} ({pct(kp, npre)})\ndecode {kd}/{ndec} ({pct(kd, ndec)})",
                ha="center", va="top", fontsize=6.2, weight="bold", color="#1f1f1f", linespacing=1.2)
        ax.set_title(f"{MOD[m]}\n{DSN[ds]}", fontsize=7.5, pad=2)
        ax.set_xlim(-2.0, 2.0); ax.set_ylim(-2.6, 1.55); ax.set_aspect("equal"); ax.axis("off")
    h = [Patch(fc=C_PRE, label="prefill (0 \u2192 TTFT)"), Patch(fc=C_DEC, label="decode (TTFT \u2192 end)"),
         Patch(fc=C_DOPO, label="request already finished"),
         Line2D([], [], color=C_SDC, lw=1.4, label="arming point with SDC (% SDC)"),
         Line2D([], [], color="#555555", lw=0.7, label="arming point, 0% SDC  \u00b7  n.i. = not injected")]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=6, bbox_to_anchor=(0.5, 0.95),
               handlelength=1.3, columnspacing=1.0)
    fig.subplots_adjust(left=0.0, right=1.0, top=0.86, bottom=0.0, wspace=0.0)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"sdc_torte_tempo.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def tabella(s, out, crash=True):
    def cella(r):
        if r is None:
            return f"\\multicolumn{{{nc}}}{{c}}{{n.d.}}"
        if r.iniettate == 0:
            return f"\\multicolumn{{{nc}}}{{c}}{{n.i.}}"
        return f"{int(r.iniettate)} & {int(r.sdc)}" + (f" & {int(r.crash)}" if crash else "")
    nc = 3 if crash else 2
    sub = "Inj. & SDC & Crash" if crash else "Inj. & SDC"
    L = ["\\begin{tabular}{lll" + "c" * (2 * nc) + "}", "\\hline",
         f" & & & \\multicolumn{{{nc}}}{{c}}{{Mistral-7B}} & \\multicolumn{{{nc}}}{{c}}{{Qwen2.5-7B}} \\\\",
         f"Dataset & Point (s) & Phase & {sub} & {sub} \\\\", "\\hline"]
    for ds in ("squad2", "asqa"):
        t = s[s.dataset == ds]
        for k, p in enumerate(sorted(t.punto.unique())):
            rr = {m: (t[(t.punto == p) & (t.modello == m)].iloc[0] if not t[(t.punto == p) & (t.modello == m)].empty
                      else None) for m in ("mistral", "qwen")}
            fasi = {r.fase for r in rr.values() if r is not None} - {"non iniettata"}
            L.append(f"{DSN[ds] if k == 0 else ''} & {p:g} & {'/'.join(sorted(fasi)) or '--'} & "
                     f"{cella(rr['mistral'])} & {cella(rr['qwen'])} \\\\")
        L.append("\\hline")
    L.append("\\end{tabular}")
    (out / "tabella_punti.tex").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
