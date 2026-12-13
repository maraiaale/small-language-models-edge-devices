"""Timing amplification for the second Orange Pi IRQ campaign.

    spt_base = median((T - TTFT) / tokens)
    T_adj = T - tokens * spt_base
    delta = abs(T_adj - T_adj_base) / (N_sys * d)

Use the ten none_q1 controls, N_sys = 1 and d = 25 s.
Match control and FI repetitions by repetition number.

Point 0 reuses first-campaign _q1 runs.
Use --prima to check consistency with first-campaign delta values.

Plot results by arming point, IRQ core and measured phase.
Outliers and interrupted-attempt markers are hidden by default.

Export PDF and PNG figures, repetition data and boxplot statistics.
"""
from __future__ import annotations
import argparse, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import Patch

D_S, N_SYS = 25.0, 1
T10 = plt.get_cmap("tab10").colors
CORE = [("core0", "IRQ completion (core 0)", T10[9]), ("core1", "IRQ completion (core 1)", "#9467bd"),
        ("core2", "IRQ completion (core 2)", "#e8a33d")]          
MODELLO = {"qwen": "Qwen2.5-7B-Instruct", "mistral": "Mistral-7B-Instruct-v0.3"}
DATASET = {"squad2": "SQuAD 2.0", "asqa": "ASQA"}


def carica_17():
    here = Path(__file__).resolve().parent
    for nome in ("17_campagna_punti_barre.py", "17_campagna_punti.py", "17_campagna_punti_torte.py"):
        if (here / nome).exists():
            sp = importlib.util.spec_from_file_location("cp17", here / nome)
            m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
            return m
    raise SystemExit("Metti 17_campagna_punti_barre.py nella stessa cartella di questo script.")


def calcola(root, cp):
    d = cp.ripetizioni(root)
    ctl = d[(d.target == "controllo") & (d.tag == "none_q1")].copy()
    ctl["spt"] = (ctl.total_latency_s - ctl.ttft_s) / ctl.generated_tokens
    agg = ctl.groupby(["modello", "dataset"]).agg(spt_base=("spt", "median"), ttft_ctl=("ttft_s", "median"))
    ctl = ctl.join(agg, on=["modello", "dataset"])
    ctl["base_T_adj_s"] = ctl.total_latency_s - ctl.generated_tokens * ctl.spt_base
    base = ctl[["modello", "dataset", "rep", "total_latency_s", "generated_tokens", "base_T_adj_s"]].rename(
        columns={"total_latency_s": "base_total_latency_s", "generated_tokens": "base_generated_tokens"})
    x = d[d.target != "controllo"].join(agg, on=["modello", "dataset"])
    x = x.merge(base, on=["modello", "dataset", "rep"], how="left")
    x["core"] = x.campagna.str.extract(r"(core\d)")[0]
    x["iniettata"] = x.iniettate >= 1
    x["fase"] = np.where(~x.iniettata, "non iniettata", np.where(x.ttft_s - x.ttft_ctl > D_S / 2, "prefill", "decode"))
    x["T_adj_s"] = x.total_latency_s - x.generated_tokens * x.spt_base
    x["delta_lat"] = (x.total_latency_s - x.base_total_latency_s).abs() / (N_SYS * D_S)
    x["delta"] = (x.T_adj_s - x.base_T_adj_s).abs() / (N_SYS * D_S)
    return x


def confronta_prima(x, cart):
    f = Path(cart) / "delta_per_ripetizione.csv"
    if not f.exists():
        print(f"   (controllo punto 0 saltato: {f} non trovato)"); return
    p = pd.read_csv(f, encoding="utf-8-sig")
    p = p[p.target.str.startswith("rknpu_irq") & (p.ritardo_s == 25) & p.campagna.str.endswith("_q1")]
    p["modello"] = np.where(p.modello.str.startswith("qwen"), "qwen", "mistral")
    p["dataset"] = np.where(p.dataset.str.startswith("squad"), "squad2", "asqa")
    m = x[x.punto == 0].merge(p[["modello", "dataset", "campagna", "rep", "delta"]], on=["modello", "dataset", "campagna", "rep"],
                              suffixes=("", "_prima"))
    diff = (m.delta - m.delta_prima).abs().max()
    print(f"   punto 0 vs prima campagna: {len(m)} ripetizioni confrontate, differenza massima di delta = {diff:.2e}"
          + ("  -> stesso criterio" if diff < 1e-6 else "  -> ATTENZIONE"))


def pannello(ax, t, crash, ymin, ymax, lineare, outlier, riass, etichette=None):
    # solo i punti con almeno un box (i punti mai iniettati, es. Qwen SQuAD 9 e 11 s, non compaiono)
    punti = sorted(t[t.iniettata & (t.esito == "ok")].punto.unique())
    n = len(CORE); w = 0.92 / n
    for k, p in enumerate(punti):
        if k:
            ax.axvline(k - 0.5, color="#9a9a9a", lw=0.8, ls="--", zorder=0)
        crash_c = {}
        for i, (c, lab, col) in enumerate(CORE):
            pos = k + (i - (n - 1) / 2) * w
            v = t[(t.punto == p) & (t.core == c) & t.iniettata & (t.esito == "ok")].delta.dropna().values
            if len(v):
                v = np.clip(v, ymin * 1.01 if not lineare else ymin, None)
                bp = ax.boxplot([v], positions=[pos], widths=w * 0.82, patch_artist=True, manage_ticks=False, whis=1.5,
                                showfliers=outlier, zorder=3, medianprops=dict(color="black", lw=1.1),
                                whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8), boxprops=dict(lw=0.7),
                                flierprops=dict(marker="o", ms=1.8, mfc="none", mec="#8a8a8a", mew=0.4))
                b = bp["boxes"][0]; b.set_facecolor(col); b.set_alpha(0.75); b.set_hatch("////"); b.set_edgecolor("black")
                q = np.quantile(v, [.25, .5, .75])
                riass.append(dict(punto=p, core=c, n=len(v), q25=q[0], mediana=q[1], q75=q[2]))
            if crash is not None and ((crash.punto == p) & (crash.core == c)).any():
                crash_c[c] = (pos, col)
        yk, tr = 0.86, ax.get_xaxis_transform()
        if len(crash_c) >= 2:
            testo = "KP\n(all)" if len(crash_c) == n else f"KP\n({len(crash_c)}/{n})"
            ax.text(k, yk, testo, ha="center", va="center", fontsize=6, fontweight="bold", color="#333333", zorder=5, transform=tr,
                    bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="#333333", ls=(0, (2, 1.5)), lw=0.7))
        else:
            for c, (pos, col) in crash_c.items():
                ax.text(pos, yk, "KP", ha="center", va="center", fontsize=6, fontweight="bold", color=col, zorder=5, transform=tr,
                        bbox=dict(boxstyle="square,pad=0.08", fc="white", ec=col, ls=(0, (2, 1.5)), lw=0.7))
    # Measured prefill/decode boundary.
    pre = [] if etichette else [k for k, p in enumerate(punti) if set(t[(t.punto == p) & t.iniettata].fase) == {"prefill"}]
    dec = [k for k, p in enumerate(punti) if set(t[(t.punto == p) & t.iniettata].fase) == {"decode"}]
    if pre and dec:
        b = (max(pre) + min(dec)) / 2
        ax.axvline(b, color="#4a4a4a", lw=1.0, zorder=1)
        box = dict(boxstyle="round,pad=0.25,rounding_size=0.2", fc="white", ec="#9a9a9a", lw=0.6)
        tr = ax.get_xaxis_transform()          # x nei dati, y in frazione dell'asse
        ax.text(b - 0.08, 0.1, "Prefill", ha="right", va="center", fontsize=6.5, weight="bold", color="#333333", bbox=box,
                zorder=6, transform=tr)
        ax.text(b + 0.08, 0.1, "Decode", ha="left", va="center", fontsize=6.5, weight="bold", color="#333333", bbox=box,
                zorder=6, transform=tr)
    ax.set_yscale("linear" if lineare else "log"); ax.set_ylim(ymin, ymax)
    ax.set_xlim(-0.5, len(punti) - 0.5)
    ax.set_xticks(range(len(punti)))
    ax.set_xticklabels([etichette[p] for p in punti] if etichette else [f"{p:g} s" for p in punti])
    ax.axhline(1.0, color="#555555", lw=0.7, ls=(0, (5, 2)), zorder=2)
    tk = [] if lineare else [v for v in (0.001, 0.01, 0.1, 0.3, 0.5, 1, 2, 5, 10, 20, 50, 100) if ymin <= v <= ymax]
    if tk and len([v for v in tk if v in (0.001, 0.01, 0.1, 1, 10, 100)]) < 3:
        ax.set_yticks(tk); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.grid(True, which="major", ls=":", color="#b0b0b0", lw=0.6)
    if not lineare:
        ax.yaxis.grid(True, which="minor", ls=":", color="#dddddd", lw=0.4)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=7, length=2.5, pad=2)


def legenda(fig, y=0.995, kp=False):
    hI = [Patch(fc=col, ec="black", lw=0.5, alpha=0.75, hatch="////", label=lab) for _, lab, col in CORE]
    hK = [Patch(fc="white", ec="black", ls=(0, (2, 1.5)), lw=0.8, label="KP (interrupted attempt)")]
    r = fig.canvas.get_renderer(); x = fig.subplotpars.left
    gruppi = (("Invoke", hI, 3), ("Crash", hK, 1)) if kp else (("Invoke", hI, 3),)
    for titolo, h, nc in gruppi:
        lg = fig.legend(handles=h, title=titolo, loc="upper left", bbox_to_anchor=(x, y), fontsize=6,
                        title_fontproperties={"weight": "bold", "size": 6.5}, frameon=True, borderaxespad=0,
                        handlelength=1.2, handleheight=0.8, labelspacing=0.1, borderpad=0.3, ncol=nc,
                        columnspacing=0.7, handletextpad=0.35, alignment="left")
        bb = lg.get_window_extent(r).transformed(fig.transFigure.inverted()); x = bb.x1 + 0.008


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seconda", type=Path)
    ap.add_argument("--out", type=Path, default=Path("delta_seconda"))
    ap.add_argument("--kp", action="store_true")
    ap.add_argument("--prima", type=Path, help="cartella con delta_per_ripetizione.csv della prima campagna (Orange)")
    ap.add_argument("--scala", nargs=2, type=float, default=(0.01, 20.0), metavar=("YMIN", "YMAX"))
    ap.add_argument("--lineare", action="store_true")
    ap.add_argument("--scala-fasi", nargs=2, type=float, default=(0.8, 1.2), metavar=("YMIN", "YMAX"),
                    help="asse y (lineare) delle figure delta_prefill / delta_decode (default 0.8 1.2)")
    ap.add_argument("--con-outlier", action="store_true")
    a = ap.parse_args(); a.out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.8})
    cp = carica_17()
    x = calcola(a.seconda, cp)
    if a.prima:
        confronta_prima(x, a.prima)
    crash = None
    if a.kp:
        cr = cp.crash_runner(a.seconda)
        crash = cr[cr.quando == "durante una ripetizione"].copy()
        crash["core"] = crash.core.astype(str).str.replace(r"^(\d)$", r"core\1", regex=True)
    ymin, ymax = a.scala
    x[["modello", "dataset", "punto", "core", "campagna", "rep", "esito", "iniettata", "fase", "ttft_s", "total_latency_s",
       "generated_tokens", "base_total_latency_s", "base_generated_tokens", "spt_base", "T_adj_s", "base_T_adj_s",
       "delta_lat", "delta"]].to_csv(a.out / "delta_per_ripetizione.csv", index=False)

    i = x[x.iniettata & (x.esito == "ok")]
    print(f"Ripetizioni iniettate: {len(i)}  delta mediana {i.delta.median():.3f} "
          f"(IQR {i.delta.quantile(.25):.3f}-{i.delta.quantile(.75):.3f});  "
          f"senza correzione per la lunghezza (delta_lat) {i.delta_lat.median():.3f}")
    print(i.groupby(["modello", "dataset", "fase"]).delta.describe(percentiles=[.25, .5, .75])
          [["count", "25%", "50%", "75%", "max"]].round(3).to_string())
    nonin = x[~x.iniettata & (x.esito == "ok")]
    print(f"Non iniettate: {len(nonin)}  delta mediana {nonin.delta.median():.3f}")

    combo = [(m, ds) for m in ("qwen", "mistral") for ds in ("squad2", "asqa")]
    righe = []
    for m, ds in combo:
        fig, ax = plt.subplots(figsize=(7.0, 2.7))
        riass = []
        cc = None if crash is None else crash[(crash.modello == m) & (crash.dataset == ds)]
        pannello(ax, x[(x.modello == m) & (x.dataset == ds)], cc, ymin, ymax, a.lineare, a.con_outlier, riass)
        ax.set_ylabel(r"Timing amplification $\delta$", fontsize=7)
        ax.set_xlabel("Arming time from request start", fontsize=7, labelpad=1)
        fig.subplots_adjust(left=0.075, right=0.995, bottom=0.17, top=0.78)
        legenda(fig, kp=crash is not None)
        for ext in ("pdf", "png"):
            fig.savefig(a.out / f"delta_seconda_{m}_{ds}.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        righe += [dict(r, modello=m, dataset=ds) for r in riass]
    fig, axs = plt.subplots(len(combo), 1, figsize=(7.0, 1.9 * len(combo) + 1.0))
    for k, (ax, (m, ds)) in enumerate(zip(axs, combo)):
        cc = None if crash is None else crash[(crash.modello == m) & (crash.dataset == ds)]
        pannello(ax, x[(x.modello == m) & (x.dataset == ds)], cc, ymin, ymax, a.lineare, a.con_outlier, [])
        ax.set_title(f"({'abcd'[k]}) {MODELLO[m]}, {DATASET[ds]}", fontsize=7, loc="left", pad=1.5)
    axs[-1].set_xlabel("Arming time from request start", fontsize=7, labelpad=1)
    fig.supylabel(r"Timing amplification factor $\delta$", fontsize=7.5, x=0.01)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.06, top=0.93, hspace=0.42)
    legenda(fig, kp=crash is not None)
    for ext in ("pdf", "png"):
        fig.savefig(a.out / f"delta_seconda.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    pd.DataFrame(righe).round(4).to_csv(a.out / "valori_boxplot.csv", index=False)

    # ---- due figure separate, Prefill e Decode: un gruppo per ogni istante di armo, scala stretta
    yf0, yf1 = a.scala_fasi
    ult_pre = x[x.iniettata & (x.fase == "prefill")].groupby(["modello", "dataset"]).punto.max()
    if crash is not None:   # il tentativo interrotto non ha TTFT: fase dedotta dal punto di armo (confine misurato)
        cf = crash.join(ult_pre.rename("ult_pre"), on=["modello", "dataset"])
        cf["fase"] = np.where(cf.punto <= cf.ult_pre, "prefill", "decode")
    for fase, nomef in (("prefill", "Prefill"), ("decode", "Decode")):
        xf = x[x.iniettata & (x.esito == "ok") & (x.fase == fase)]
        combo_f = [(m, ds) for m, ds in combo if ((xf.modello == m) & (xf.dataset == ds)).any()]
        fig, axs = plt.subplots(len(combo_f), 1, figsize=(7.0, 1.75 * len(combo_f) + 1.0))
        axs = np.atleast_1d(axs)
        for k, (ax, (m, ds)) in enumerate(zip(axs, combo_f)):
            cc = None if crash is None else cf[(cf.modello == m) & (cf.dataset == ds) & (cf.fase == fase)]
            pannello(ax, xf[(xf.modello == m) & (xf.dataset == ds)], cc, yf0, yf1, True, a.con_outlier, [])
            ax.set_title(f"({'abcd'[k]}) {MODELLO[m]}, {DATASET[ds]}", fontsize=7, loc="left", pad=1.5)
            ax.set_yticks(np.round(np.arange(yf0, yf1 + 1e-9, 0.1), 2))
            # Single panel.
            f1, a1 = plt.subplots(figsize=(7.0, 2.5))
            pannello(a1, xf[(xf.modello == m) & (xf.dataset == ds)], cc, yf0, yf1, True, a.con_outlier, [])
            a1.set_yticks(np.round(np.arange(yf0, yf1 + 1e-9, 0.1), 2))
            a1.set_ylabel(r"Timing amplification $\delta$", fontsize=7)
            a1.set_xlabel(f"Arming time from request start ({nomef.lower()})", fontsize=7, labelpad=1)
            f1.subplots_adjust(left=0.075, right=0.995, bottom=0.18, top=0.77)
            legenda(f1, kp=crash is not None)
            for ext in ("pdf", "png"):
                f1.savefig(a.out / f"delta_{fase}_{m}_{ds}.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.02)
            plt.close(f1)
        axs[-1].set_xlabel(f"Arming time from request start \u2014 delay hitting the {nomef.lower()}", fontsize=7, labelpad=1)
        fig.supylabel(r"Timing amplification factor $\delta$", fontsize=7.5, x=0.01)
        fig.subplots_adjust(left=0.075, right=0.995, bottom=0.07, top=0.91, hspace=0.45)
        legenda(fig, kp=crash is not None)
        for ext in ("pdf", "png"):
            fig.savefig(a.out / f"delta_{fase}.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
    print(f"Figure scritte in {a.out.resolve()}")


if __name__ == "__main__":
    main()
