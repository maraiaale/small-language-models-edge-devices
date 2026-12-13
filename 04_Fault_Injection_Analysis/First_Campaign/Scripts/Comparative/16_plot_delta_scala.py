"""Plot timing amplification by target, delay and execution phase.

Severity levels: 0.5, 3, 25 and 65 s.
Use solid boxes for loading and hatched boxes for inference.

Orin loading measurements include drift correction based on
gk20a_prof_gpu_dev_open unless --senza-correzione is specified.

Exclude non-activated repetitions and mark campaign crashes.
Use logarithmic scaling and Tukey boxplots.

Export individual and combined figures in PDF and PNG,
with boxplot statistics in valori_boxplot.csv.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import Patch

SEV = [(0.5, "Low\n(0.5s)"), (3.0, "Mid\n(3s)"), (25.0, "High\n(25s)"), (65.0, "Critical\n(65s)")]
YMIN, YMAX = 1e-4, 1e2
T10 = plt.get_cmap("tab10").colors
T20 = plt.get_cmap("tab20").colors

# CSV name, legend label and execution phase.
TARGET = {
    "orange": [
        ("drm_open", "open", "L"), ("rknpu_gem_mmap", "mmap", "L"), ("rknpu_gem_create_ioctl", "RKNPU_MEM_CREATE", "L"),
        ("rknpu_gem_map_ioctl", "RKNPU_MEM_MAP", "L"), ("rknpu_gem_destroy_ioctl", "RKNPU_MEM_DESTROY", "L"),
        ("rknpu_submit_ioctl", "RKNPU_SUBMIT", "I"), ("rknpu_gem_sync_ioctl", "RKNPU_MEM_SYNC", "I"),
        ("rknpu_irq_core0", "IRQ completion (core 0)", "I"), ("rknpu_irq_core1", "IRQ completion (core 1)", "I"),
        ("rknpu_irq_core2", "IRQ completion (core 2)", "I"),
    ],
    "orin": [
        ("dev_file_open", "dev_file_open", "L"), ("nvmap_open", "nvmap_open", "L"), ("tegra_drm_open", "tegra_drm_open", "L"),
        ("gk20a_ctrl_dev_open", "gk20a_ctrl_dev_open", "L"), ("gk20a_power_open", "gk20a_power_open", "L"),
        ("gk20a_prof_gpu_dev_open", "gk20a_prof_gpu_dev_open", "L"), ("nvmap_ioctl", "nvmap_ioctl", "L"),
        ("dev_file_ioctl", "dev_file_ioctl", "L"), ("gk20a_ctrl_dev_ioctl", "gk20a_ctrl_dev_ioctl", "L"),
        ("gk20a_as_dev_ioctl", "gk20a_as_dev_ioctl", "L"), ("gk20a_channel_ioctl", "gk20a_channel_ioctl", "L"),
        ("nvgpu_ioctl_tsg_dev_ioctl", "nvgpu_ioctl_tsg_dev_ioctl", "L"), ("nvmap_dmabuf_mmap", "nvmap_dmabuf_mmap", "L"),
        ("gk20a_ctrl_dev_mmap", "gk20a_ctrl_dev_mmap", "L"),
        ("tegra_drm_ioctl_syncpoint_wait", "syncpoint_wait", "I"), ("gk20a_intr_isr_stall", "nvgpu stall IRQ", "I"),
        ("host1x_intr_handle_interrupt", "host1x IRQ", "I"),
    ],
}
TITOLO = {"orange": "Orange Pi 5 Plus equipped with the RK3588 NPU", "orin": "Jetson AGX Orin (Ampere GPU)"}
MODELLO = {"qwen": "Qwen2.5-7B-Instruct", "mistral": "Mistral-7B-Instruct-v0.3"}
DATASET = {"squad2": "SQuAD 2.0", "asqa": "ASQA"}
RIF_DERIVA = "gk20a_prof_gpu_dev_open"


def colori(board):
    tg = TARGET[board]
    nL = sum(1 for t in tg if t[2] == "L")
    if board == "orange":  # stessi colori del paper: tab10 per i 5 di setup, rosa/oliva/azzurro per invoke
        base = [T10[0], T10[1], T10[2], T10[4], T10[5], T10[6], T10[8], T10[9], "#5fb8d6", "#9fd8ea"]
    else:
        base = list(T20[:nL]) + [T10[6], T10[8], T10[9]]
    return {t[0]: base[i] for i, t in enumerate(tg)}


def prepara(dpr, board, correzione):
    d = dpr[(dpr.target != "controllo") & (dpr.esito != "non eseguita")].copy()
    d["crash"] = d.esito.str.startswith("crash") | (d.esito == "interrotta")
    ok = d.esito == "ok"
    d["non_att"] = ok & ((d.iniezioni_log_campagna == 0) |
                         ((d.iniezioni_log_campagna < d.n_rep_campagna) & (d.delta < 0.5)))
    d["valore"] = d.delta
    if board == "orin" and correzione:
        car = d.fase == "caricamento"
        rif = (d[car & (d.target == RIF_DERIVA) & ok]
               .groupby(["modello", "dataset", "ritardo_s"]).dT_load_s.median().rename("deriva"))
        d = d.join(rif, on=["modello", "dataset", "ritardo_s"])
        m = car & d.deriva.notna()
        d.loc[m, "valore"] = (d.loc[m, "dT_load_s"] - d.loc[m, "deriva"]).abs() / d.loc[m, "ritardo_s"]
    return d


def pannello(ax, board, x, col, riass, ymin=YMIN, ymax=YMAX, geo=None, lineare=False, outlier=False):
    tg = TARGET[board]
    n = len(tg)
    geo = geo or [(k, 1.0) for k in range(len(SEV))]
    w = 0.92 / n
    for k, (r, _) in enumerate(SEV):
        cx, gw = geo[k]
        if k:
            ax.axvline(cx - gw / 2, color="#9a9a9a", lw=0.8, ls="--", zorder=0)
        crash_lab, crash_pos = {}, {}
        for i, (t, lab, fase) in enumerate(tg):
            p = cx + (i - (n - 1) / 2) * w
            c = x[(x.target == t) & (x.ritardo_s == r)]
            if c.empty:
                continue
            v = c[(c.esito == "ok") & ~c.non_att].valore.dropna().clip(lower=1e-6).values
            if len(v) and not (ymin <= np.median(v) <= ymax):  # mediana fuori scala: freccia al bordo col valore
                med = np.median(v)
                sopra = med > ymax
                yy = (ymax - 0.04 * (ymax - ymin) if sopra else ymin + 0.04 * (ymax - ymin)) if lineare else \
                     (ymax / 1.12 if sopra else ymin * 1.12)
                ax.plot(p, yy, marker="^" if sopra else "v", ms=5.5, color=col[t], mec="black", mew=0.5,
                        zorder=6, clip_on=False)
                ax.text(p, (yy - 0.05 * (ymax - ymin) if sopra else yy + 0.05 * (ymax - ymin)) if lineare else
                        (yy / 1.35 if sopra else yy * 1.35), f"{med:.2g}", ha="center",
                        va="top" if sopra else "bottom", fontsize=5.2, color="#333333", rotation=90, zorder=6)
                q = np.quantile(v, [.25, .5, .75])
                riass.append(dict(target=t, ritardo_s=r, n=len(v), q25=q[0], mediana=q[1], q75=q[2]))
            elif len(v):
                bp = ax.boxplot([v], positions=[p], widths=w * 0.82, patch_artist=True, manage_ticks=False,
                                whis=1.5, showfliers=outlier, zorder=3,
                                medianprops=dict(color="black", lw=1.1),
                                whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8),
                                flierprops=dict(marker="o", ms=1.8, mfc="none", mec="#8a8a8a", mew=0.4),
                                boxprops=dict(lw=0.7))
                b = bp["boxes"][0]
                b.set_facecolor(col[t]); b.set_alpha(0.75)
                if fase == "I":
                    b.set_hatch("////"); b.set_edgecolor("black")
                q = np.quantile(v, [.25, .5, .75])
                riass.append(dict(target=t, ritardo_s=r, n=len(v), q25=q[0], mediana=q[1], q75=q[2]))
            if c.crash.any():
                e = set(c[c.crash].esito)
                crash_lab[t] = "KP"
                crash_pos[t] = p
        presenti = [t for t, _, _ in tg if not x[(x.target == t) & (x.ritardo_s == r)].empty]
        tutti = presenti and all(t in crash_lab for t in presenti)
        if len(crash_lab) >= 2:  # piu' target in crash: una sola etichetta per la severita'
            testo = "KP  (all targets)" if tutti else f"KP  ({len(crash_lab)}/{len(presenti)} targets)"
            if gw < 0.9:
                testo = "KP\n(all)" if tutti else f"KP\n({len(crash_lab)}/{len(presenti)})"
            ax.text(cx, ymax - 0.12 * (ymax - ymin) if lineare else ymax / 1.6, testo, ha="center", va="center", fontsize=7,
                    fontweight="bold", color="#333333", zorder=5,
                    bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="#333333", ls=(0, (2, 1.5)), lw=0.8))
        else:
            for t, lab_c in crash_lab.items():
                ax.text(crash_pos[t], ymax - 0.12 * (ymax - ymin) if lineare else ymax / 1.6, lab_c, ha="center", va="center", fontsize=6.5, fontweight="bold",
                        color=col[t], zorder=5,
                        bbox=dict(boxstyle="square,pad=0.08", fc="white", ec=col[t], ls=(0, (2, 1.5)), lw=0.7))
    ax.set_yscale("linear" if lineare else "log"); ax.set_ylim(ymin, ymax)
    ax.set_xlim(geo[0][0] - geo[0][1] / 2, geo[-1][0] + geo[-1][1] / 2)
    ax.set_xticks([g[0] for g in geo]); ax.set_xticklabels([s[1] for s in SEV])
    ax.axhline(1.0, color="#555555", lw=0.7, ls=(0, (5, 2)), zorder=2)
    if lineare:
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6))
    tk = [] if lineare else [v for v in (0.001, 0.01, 0.1, 0.3, 0.5, 1, 2, 5, 10, 20, 50, 100) if ymin <= v <= ymax]
    if tk and len([v for v in tk if v in (0.001, 0.01, 0.1, 1, 10, 100)]) < 3:   # scala stretta: tick intermedi
        ax.set_yticks(tk); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.grid(True, which="major", ls=":", color="#b0b0b0", lw=0.6)
    if not lineare:
        ax.yaxis.grid(True, which="minor", ls=":", color="#dddddd", lw=0.4)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=7, length=2.5, pad=2)


def legenda(fig, board, col, y=0.995):
    """Draw loading, inference and crash legend groups."""
    tg = TARGET[board]
    hL = [Patch(fc=col[t], ec="black", lw=0.5, alpha=0.75, label=l) for t, l, f in tg if f == "L"]
    hI = [Patch(fc=col[t], ec="black", lw=0.5, alpha=0.75, hatch="////", label=l) for t, l, f in tg if f == "I"]
    hK = [Patch(fc="white", ec="black", ls=(0, (2, 1.5)), lw=0.8, label="KP (kernel panic)")]
    r = fig.canvas.get_renderer()
    ncolL = 5 if len(hL) > 8 else 3
    x = fig.subplotpars.left
    for titolo, h, nc in (("Setup / Loading", hL, ncolL), ("Invoke", hI, 1 if len(hI) <= 3 else 2), ("Crash", hK, 1)):
        lg = fig.legend(handles=h, title=titolo, loc="upper left", bbox_to_anchor=(x, y), fontsize=6,
                        title_fontproperties={"weight": "bold", "size": 6.5}, frameon=True, borderaxespad=0,
                        handlelength=1.2, handleheight=0.8, labelspacing=0.1, borderpad=0.3, ncol=nc,
                        columnspacing=0.7, handletextpad=0.35, alignment="left")
        bb = lg.get_window_extent(r).transformed(fig.transFigure.inverted())
        x = bb.x1 + 0.008


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("orange", type=Path); ap.add_argument("orin", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figure_delta_paper"))
    ap.add_argument("--senza-correzione", action="store_true")
    ap.add_argument("--con-outlier", action="store_true", help="disegna anche gli outlier (pallini); default: nascosti")
    ap.add_argument("--lineare", action="store_true", help="asse y lineare invece che logaritmico (permette 0)")
    ap.add_argument("--scala", nargs=2, type=float, metavar=("YMIN", "YMAX"),
                    help="stessa scala y per tutti i pannelli e le due board (es. --scala 0.3 15); i box con mediana "
                         "fuori scala diventano una freccia al bordo con il valore; senza: scala adattata ai dati")
    ap.add_argument("--forza-kp", nargs="*", default=["orange:qwen:asqa:rknpu_gem_sync_ioctl:65"],
                    help="board:modello:dataset:target:ritardo da contare come KP (default: Qwen ASQA gem_sync 65 s, "
                         "sopravvissuta nella stall1b ma in kernel panic nella campagna _rep10, log seriale)")
    a = ap.parse_args(); a.out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.8})
    righe = []
    for board, cart in (("orange", a.orange), ("orin", a.orin)):
        d = prepara(pd.read_csv(cart / "delta_per_ripetizione.csv", encoding="utf-8-sig"), board, not a.senza_correzione)
        for voce in a.forza_kp:
            b_, m_, ds_, t_, r_ = voce.split(":")
            if b_ != board:
                continue
            sel = (d.modello.str.startswith(m_)) & (d.dataset.str.startswith(ds_)) & (d.target == t_) & (d.ritardo_s == float(r_))
            d.loc[sel, ["crash", "esito"]] = [True, "crash:forzato"]
            print(f"KP forzato: {voce} ({int(sel.sum())} ripetizioni)")
        col = colori(board)
        modelli = sorted(d.modello.unique(), key=lambda m: 0 if m.startswith("qwen") else 1)
        combo = [(m, ds) for m in modelli for ds in ("squad2", "asqa")]
        v = d[(d.esito == "ok") & ~d.non_att].valore
        lo, hi = v[v > 0].quantile(0.01), v.max()
        ymin = float(np.clip(10 ** np.floor(np.log10(lo)), YMIN, 1e-1))   # valori piu' bassi schiacciati sul bordo
        ymax = float(min(YMAX, 10 ** (np.log10(hi) + 0.45)))               # spazio per l'etichetta KP
        if a.scala:
            ymin, ymax = a.scala
        largh = 7.0
        conbox = [((d.ritardo_s == r) & (d.esito == "ok") & ~d.non_att).any() for r, _ in SEV]
        geo, x0 = [], 0.0
        for cb in conbox:
            gw = 1.0 if cb else 0.32
            geo.append((x0 + gw / 2, gw)); x0 += gw
        xleg = 0.80 if board == "orange" else 0.70
        # Individual panels.
        for m, ds in combo:
            fig, ax = plt.subplots(figsize=(largh, 2.9 if board == "orin" else 2.7))
            riass = []
            pannello(ax, board, d[(d.modello == m) & (d.dataset == ds)], col, riass, ymin, ymax, geo, a.lineare, a.con_outlier)
            ax.set_ylabel(r"Timing amplification $\delta$", fontsize=7)
            ax.set_xlabel("Fault severity", fontsize=7, labelpad=1)
            fig.subplots_adjust(left=0.075, right=0.995, bottom=0.17, top=0.70 if board == "orin" else 0.74)
            legenda(fig, board, col)
            nome = f"delta_{board}_{'qwen' if m.startswith('qwen') else 'mistral'}_{ds}"
            for ext in ("pdf", "png"):
                fig.savefig(a.out / f"{nome}.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.02)
            plt.close(fig)
            righe += [dict(r, board=board, modello=m, dataset=ds) for r in riass]
        # Combined four-panel figure.
        fig, axs = plt.subplots(len(combo), 1, figsize=(largh, 1.9 * len(combo) + 1.0), sharex=True)
        for k, (ax, (m, ds)) in enumerate(zip(axs, combo)):
            pannello(ax, board, d[(d.modello == m) & (d.dataset == ds)], col, [], ymin, ymax, geo, a.lineare, a.con_outlier)
            ax.set_title(f"({'abcd'[k]}) {MODELLO['qwen' if m.startswith('qwen') else 'mistral']}, {DATASET[ds]}",
                         fontsize=7, loc="left", pad=1.5)
        axs[-1].set_xlabel("Fault severity", fontsize=7, labelpad=1)
        fig.supylabel(r"Timing amplification factor $\delta$", fontsize=7.5, x=0.01)
        fig.subplots_adjust(left=0.075, right=0.995, bottom=0.06, top=0.90 if board == "orin" else 0.915, hspace=0.2)
        legenda(fig, board, col)
        for ext in ("pdf", "png"):
            fig.savefig(a.out / f"delta_{board}.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
    pd.DataFrame(righe).round(4).to_csv(a.out / "valori_boxplot.csv", index=False)
    print(f"Figure scritte in {a.out.resolve()}")


if __name__ == "__main__":
    main()
