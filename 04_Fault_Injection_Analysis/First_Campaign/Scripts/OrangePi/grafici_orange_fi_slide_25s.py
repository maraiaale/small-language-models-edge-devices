# PATCH_SPAZI_25S_V2
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import ast
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb, to_hex
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

TARGETS = [
    "drm_open", "rknpu_gem_mmap", "rknpu_gem_create_ioctl",
    "rknpu_gem_map_ioctl", "rknpu_irq_core0", "rknpu_irq_core1",
    "rknpu_irq_core2", "rknpu_submit_ioctl", "rknpu_gem_sync_ioctl",
    "rknpu_gem_destroy_ioctl",
]
MODELS = ["Qwen 2.5 7B", "Mistral 7B"]

LABELS = {
    "drm_open": "DRM open",
    "rknpu_gem_mmap": "GEM mmap",
    "rknpu_gem_create_ioctl": "GEM create",
    "rknpu_gem_map_ioctl": "GEM map",
    "rknpu_irq_core0": "IRQ core 0",
    "rknpu_irq_core1": "IRQ core 1",
    "rknpu_irq_core2": "IRQ core 2",
    "rknpu_submit_ioctl": "Submit",
    "rknpu_gem_sync_ioctl": "GEM sync",
    "rknpu_gem_destroy_ioctl": "GEM destroy",
}

FALLBACK_COLORS = [
    "#2469A6", "#208D91", "#5079C4", "#538E53", "#9B63B2",
    "#D27D3B", "#BA5068", "#00C853", "#667487", "#B0568D",
]

METRICS = {
    "rouge1": "ROUGE-1",
    "rouge2": "ROUGE-2",
    "rougeL": "ROUGE-L",
    "rougeLsum": "ROUGE-Lsum",
    "bertscore_precision": "BERTScore Precision",
    "bertscore_recall": "BERTScore Recall",
    "bertscore_f1": "BERTScore F1",
    "ttft_s": "TTFT [s]",
    "total_latency_s": "Total latency [s]",
    "tgs_tokens_s": "TGS [tokens/s]",
    "generated_tokens": "Generated tokens",
    "disambig_f1": "Disambig-F1",
    "disambig_em": "Disambig-EM",
    "exact_match": "Exact Match",
    "token_f1": "Token-F1",
}

COMMON = [
    "rouge1", "rouge2", "rougeL",
    "bertscore_precision", "bertscore_recall", "bertscore_f1",
    "ttft_s", "total_latency_s", "tgs_tokens_s", "generated_tokens",
]
EXTRAS = {
    "asqa": ["rougeLsum", "disambig_f1", "disambig_em"],
    "squad": ["exact_match", "token_f1"],
}
QUALITY = set(METRICS).difference({"ttft_s", "total_latency_s", "tgs_tokens_s", "generated_tokens"})
DELAYS = [25.0]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 14.0,
    "axes.labelsize": 20.0,
    "axes.linewidth": 1.0,
    "xtick.labelsize": 15.5,
    "ytick.labelsize": 15.0,
    "hatch.linewidth": 1.0,
})

def lighten(color):
    rgb = np.asarray(to_rgb(color), dtype=float)
    return to_hex(0.42 * rgb + 0.58)

def extract_palette(script_path):
    colors = dict(zip(TARGETS, FALLBACK_COLORS))
    if script_path is None or not script_path.is_file():
        return colors
    try:
        tree = ast.parse(script_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return colors
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "COLORS":
                try:
                    values = ast.literal_eval(node.value)
                    if len(values) == len(TARGETS):
                        colors.update(zip(TARGETS, values))
                except Exception:
                    pass
            if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id == "COLOR":
                try:
                    key = ast.literal_eval(target.slice)
                    value = ast.literal_eval(node.value)
                    if key in colors:
                        colors[key] = value
                except Exception:
                    pass
    return colors

def dataset_normalize(x):
    s = str(x).strip().lower()
    return {"squad2": "squad", "squad 2.0": "squad", "squad": "squad", "asqa": "asqa"}.get(s, s)

def read_data(path):
    data = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    required = {"dataset", "model", "target", "delay"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Colonne assenti in {path.name}: {sorted(missing)}")
    data["dataset"] = data["dataset"].map(dataset_normalize)
    data["model"] = data["model"].astype(str).str.strip()
    data["target"] = data["target"].astype(str).str.strip()
    data["delay"] = pd.to_numeric(data["delay"], errors="coerce")
    data = data.loc[
        data["dataset"].isin(("asqa", "squad")) &
        data["model"].isin(MODELS) &
        data["target"].isin(TARGETS) &
        data["delay"].isin(DELAYS)
    ].copy()
    if data.empty:
        raise ValueError("Nessuna misura FI trovata per 3 s e 25 s.")
    for metric in METRICS:
        if metric in data.columns:
            data[metric] = pd.to_numeric(data[metric], errors="coerce")
        else:
            data[metric] = np.nan
    return data

def values_for(data, ds, d, model, target, metric):
    s = data.loc[
        (data.dataset == ds) &
        (data.delay == d) &
        (data.model == model) &
        (data.target == target),
        metric
    ]
    vals = s.to_numpy(dtype=float)
    return vals[np.isfinite(vals)]

def tukey_visible_bounds(vals):
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return None
    if len(vals) < 4:
        return float(vals.min()), float(vals.max())
    q1, q3 = np.percentile(vals, [25, 75])
    iqr = q3 - q1
    visible = vals[(vals >= q1 - 1.5*iqr - 1e-12) & (vals <= q3 + 1.5*iqr + 1e-12)]
    if not len(visible):
        visible = vals
    return float(visible.min()), float(visible.max())

def choose_ylim(all_bounds, metric):
    if not all_bounds:
        return (0.0, 1.0), False
    low = min(b[0] for b in all_bounds)
    high = max(b[1] for b in all_bounds)

    use_log = (metric in ("ttft_s", "total_latency_s", "tgs_tokens_s") and low > 0 and high / low > 35)

    if use_log:
        return (max(low * 0.78, 1e-6), high * 1.24), True

    spread = max(high - low, abs(high) * 0.03, 1e-5)
    y0 = low - spread * 0.12
    y1 = high + spread * 0.16

    if metric in QUALITY:
        y0 = max(0.0, y0)
        y1 = min(1.02, max(y1, y0 + 0.025))
    elif metric == "generated_tokens":
        y0 = max(0.0, y0)

    if y1 <= y0:
        y1 = y0 + 0.03
    return (y0, y1), False

def draw_panel(ax, data, colors, ds, d, metric):
    bounds = []
    counts = {}
    for ti, target in enumerate(TARGETS):
        for mi, model in enumerate(MODELS):
            vals = values_for(data, ds, d, model, target, metric)
            counts[(ds, d, model, target)] = len(vals)
            if not len(vals):
                continue

            x = ti * 2 + mi
            if len(vals) == 1:
                ax.plot([x], vals, marker="o", ms=4.2, color=colors[target], zorder=4)
            else:
                bp = ax.boxplot(
                    [vals],
                    positions=[x],
                    widths=(0.46 if d == 3.0 else 0.70),
                    patch_artist=True,
                    whis=1.5,
                    showfliers=False,
                    manage_ticks=False,
                    boxprops=dict(facecolor=lighten(colors[target]), edgecolor=colors[target], linewidth=1.35),
                    whiskerprops=dict(color=colors[target], linewidth=1.1),
                    capprops=dict(color=colors[target], linewidth=1.1),
                    medianprops=dict(color="#182335", linewidth=1.75),
                )
                if mi == 1:
                    bp["boxes"][0].set_hatch("///")

            b = tukey_visible_bounds(vals)
            if b:
                bounds.append(b)

    ax.set_xlim(-0.8, 19.8)
    ax.set_xticks([])
    ax.grid(axis="y", color="#B8C0CA", alpha=0.29, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#9AA7B4")
    ax.spines["bottom"].set_color("#9AA7B4")
    ax.tick_params(axis="y", labelsize=26, pad=12)
    return bounds, counts

def plot_metric(data, colors, metric, output, dpi):
    datasets = ["asqa", "squad"] if metric in COMMON else (["asqa"] if metric in EXTRAS["asqa"] else ["squad"])
    nrows = len(datasets)

    fig = plt.figure(figsize=(19.2, 12.8 if nrows == 2 else 8.6), dpi=120, facecolor="white")
    gs = fig.add_gridspec(
        nrows, 1,
        left=0.105, right=0.988, bottom=0.105, top=0.74 if nrows == 2 else 0.69,
        wspace=0.045, hspace=0.18 if nrows == 2 else 0.10,
    )

    axes = []
    all_bounds = []
    all_counts = {}

    for r, ds in enumerate(datasets):
        row_axes = []
        for c, d in enumerate(DELAYS):
            ax = fig.add_subplot(gs[r, c])
            bounds, counts = draw_panel(ax, data, colors, ds, d, metric)
            all_bounds.extend(bounds)
            all_counts.update(counts)
            row_axes.append(ax)

            ax.set_xlabel("25 s" if d == 25.0 else "3 s",
                          fontsize=33 if d == 25.0 else 28,
                          fontweight="bold", labelpad=15, color="#183251")

        axes.append(row_axes)

    yl, log = choose_ylim(all_bounds, metric)

    for r, ds in enumerate(datasets):
        for c, d in enumerate(DELAYS):
            ax = axes[r][c]
            if log:
                ax.set_yscale("log")
            ax.set_ylim(*yl)
            if c == 0:
                ax.text(
                    0.985, 0.915,
                    "ASQA" if ds == "asqa" else "SQuAD 2.0",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=22,
                    fontweight="bold",
                    color="#182D49",
                    bbox=dict(
                        facecolor="white",
                        edgecolor="none",
                        alpha=0.90,
                        pad=3
                    ),
                    zorder=20
                )
                ax.set_ylabel(
                    METRICS[metric],
                    fontsize=28,
                    fontweight="bold",
                    labelpad=16
                )
            else:
                ax.tick_params(axis="y", which="both", left=False, labelleft=False)
                ax.spines["left"].set_visible(False)

                # SLIDE_DATASET_TOP_RIGHT
                ds_label = "ASQA" if ds == "asqa" else "SQuAD 2.0"

                ax.text(
                    0.985, 0.915,
                    ds_label,
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=20,
                    fontweight="bold",
                    color="#182D49",
                    bbox=dict(
                        facecolor="white",
                        edgecolor="none",
                        alpha=0.90,
                        pad=3
                    ),
                    zorder=20
                )

    fig.text(0.5, 0.972, "ORANGE PI 5 PLUS",
             ha="center", va="top", fontsize=24, fontweight="bold", color="#182D49")
    fig.text(0.5, 0.935, METRICS[metric],
             ha="center", va="top", fontsize=18, fontweight="bold", color="#243C59")

    target_handles = [
        Patch(facecolor=lighten(colors[t]), edgecolor=colors[t], label=LABELS[t], linewidth=1.3)
        for t in TARGETS
    ]
    fig.legend(handles=target_handles, ncol=5, loc="upper center",
               bbox_to_anchor=(0.5, 0.892), fontsize=13.6, frameon=False,
               handlelength=1.8, columnspacing=1.7, labelspacing=1.0)

    model_handles = [
        Patch(facecolor="#E1E9F2", edgecolor="#5A7088", label="Qwen 2.5 7B"),
        Patch(facecolor="#E1E9F2", edgecolor="#5A7088", hatch="///", label="Mistral 7B"),
    ]
    fig.legend(handles=model_handles, ncol=2, loc="upper center",
               bbox_to_anchor=(0.5, 0.800), fontsize=14.2, frameon=False,
               handlelength=2.2, columnspacing=3.0)

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name("__temp_" + output.name)
    try:
        fig.savefig(tmp, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.04)
        tmp.replace(output)
    finally:
        plt.close(fig)

    return all_counts

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--metric", type=str, default=None)
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    base = root / "orange_result_fi_primachiamata"

    candidates = [base / "DATI_PLOT.csv", base / "DATI_PLOT_NO_BASELINE.csv"]
    csv_path = next((x for x in candidates if x.is_file()), None)
    if csv_path is None:
        raise SystemExit("CSV non trovato in orange_result_fi_primachiamata")

    data = read_data(csv_path)

    color_sources = [
        root / "grafici_orange_result_fi_primachiamata_NO_BASELINE.py",
        root / "grafici_orange_result_fi_primachiamata.py",
    ]
    color_path = next((p for p in color_sources if p.is_file()), None)
    colors = extract_palette(color_path)

    out = base / "FI slide foto 25s"
    rows = []

    all_metrics = COMMON + EXTRAS["asqa"] + EXTRAS["squad"]

    for metric in all_metrics:
        if args.metric and metric != args.metric:
            continue

        if metric in COMMON:
            target_path = out / "combined" / f"{metric}.png"
        elif metric in EXTRAS["asqa"]:
            target_path = out / "asqa_only" / f"{metric}.png"
        else:
            target_path = out / "squad_only" / f"{metric}.png"

        counts = plot_metric(data, colors, metric, target_path, args.dpi)

        for (ds, delay, model, target), n in counts.items():
            rows.append({
                "metric": metric,
                "dataset": ds,
                "delay_s": delay,
                "model": model,
                "target": target,
                "n_valori": n
            })

        print("CREATO", target_path, flush=True)

    if rows:
        pd.DataFrame(rows).to_csv(out / "COPERTURA_FI_SLIDE_SUBPLOT.csv",
                                  index=False, encoding="utf-8-sig")

    print("\nCOMPLETATO:", out)

if __name__ == "__main__":
    main()
