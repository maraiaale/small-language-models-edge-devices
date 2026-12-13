# Baseline metric boxplots.
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.gridspec import GridSpec


# Configuration

ROOT = Path(__file__).resolve().parent / "risultati_completi"
OUT = Path(__file__).resolve().parents[2] / "Generated_Results" / "Baseline" / "Figures"

BOARD_LABELS = {
    "orin": "ORIN",
    "orange": "ORANGE PI 5 PLUS",
}

DATASET_LABELS = {
    "asqa": "ASQA",
    "squad": "SQuAD 2.0",
}

TEMP_ORDER = [0.3, 0.5, 0.7]
BOARD_ORDER = ["orin", "orange"]
DATASET_ORDER = ["asqa", "squad"]

# Palette 
#TEMP_STYLE = {
 #   0.3: {"edge": "#2868AC", "face": "#BFD8F2"},  # Blu
 # 0.5: {"edge": "#D17816", "face": "#FFD5A6"},  # Arancione
  #  0.7: {"edge": "#278448", "face": "#BCE5C5"},  # Verde
#}

TEMP_STYLE = {
    0.3: {"edge": "#2E6DB4", "face": "#CFE0F2"},  # blu
    0.5: {"edge": "#D6811E", "face": "#F6D7A8"},  # arancione
    0.7: {"edge": "#2E8B57", "face": "#CFE9D8"},  # verde
}
DATASET_HATCH = {
    "asqa": "///",
    "squad": "",
}

BOARD_HATCH = {
    "orin": "",
    "orange": "///",
}

MODEL_DISPLAY = {
    "llama2-7b-chat-q8_0": "Llama2 7B",
    "llama2-7b-chat": "Llama2 7B",
    "mistral-7b-instruct-v0.3-q8_0": "Mistral 7B",
    "mistral-7b-instruct": "Mistral 7B",
    "qwen2.5-3b-q8_0": "Qwen 3B",
    "qwen2.5-3b": "Qwen 3B",
    "qwen2.5-7b-q8_0": "Qwen 7B",
    "qwen2.5-7b": "Qwen 7B",
    "qwen2.5-14b-q8_0": "Qwen 14B",
    "qwen2.5-14b": "Qwen 14B",
}

BOARD_MODELS = {
    "orin": [
        "llama2-7b-chat-q8_0",
        "mistral-7b-instruct-v0.3-q8_0",
        "qwen2.5-3b-q8_0",
        "qwen2.5-7b-q8_0",
        "qwen2.5-14b-q8_0",
    ],
    "orange": [
        "llama2-7b-chat",
        "mistral-7b-instruct",
        "qwen2.5-3b",
        "qwen2.5-7b",
    ],
}

QWEN_FAMILY = {
    "orin": ["qwen2.5-3b-q8_0", "qwen2.5-7b-q8_0", "qwen2.5-14b-q8_0"],
    "orange": ["qwen2.5-3b", "qwen2.5-7b"],
}

COMMON_METRICS = {
    "rouge1": "ROUGE-1",
    "rouge2": "ROUGE-2",
    "rougeL": "ROUGE-L",
    "bertscore_f1": "BERTScore F1",
    "generated_tokens": "Generated tokens",
    "ttft_s": "TTFT [s]",
    "tgs_tokens_s": "TGS [tokens/s]",
    "total_latency_s": "Total latency [s]",
    "rss_peak_mb": "Peak RSS [MB]",
    "cpu_avg_percent": "Average CPU [%]",
    "temp_avg_c": "Average temperature [Â°C]",
    "temp_peak_c": "Peak temperature [Â°C]",
}

ASQA_ONLY_METRICS = {
    "rougeLsum": "ROUGE-Lsum",
    "disambig_f1": "Disambig-F1",
    "disambig_em": "Disambig-EM",
}

SQUAD_ONLY_METRICS = {
    "exact_match": "Exact Match",
    "token_f1": "Token-F1",
}

BAR_METRICS = {"exact_match", "disambig_em"}
BROKEN_AXIS_METRICS = {"tgs_tokens_s", "rss_peak_mb"}
UNIT_BOUNDED_METRICS = {
    "rouge1", "rouge2", "rougeL", "rougeLsum", "bertscore_f1",
    "disambig_f1", "disambig_em", "exact_match", "token_f1"
}

plt.rcParams.update({
    "font.size": 15,
    "axes.labelsize": 18,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 12,
    "legend.title_fontsize": 13,
    "axes.linewidth": 1.15,
    "hatch.linewidth": 1.2,
})


# Utilities

def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def temp_from_folder(name: str):
    m = re.search(r"temp_(\d\.\d)", name)
    return float(m.group(1)) if m else None


def display_model(raw: str):
    return MODEL_DISPLAY.get(raw, raw)


def save_plot(fig, path: Path):
    ensure_dir(path.parent)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"SALVATO {path}")


def make_temp_legend_handles():
    return [
        Patch(
            facecolor=TEMP_STYLE[t]["face"],
            edgecolor=TEMP_STYLE[t]["edge"],
            linewidth=1.8,
            label=f"T = {t}",
        )
        for t in TEMP_ORDER
    ]


def make_dataset_legend_handles(subset):
    return [
        Patch(
            facecolor="white",
            edgecolor="black",
            hatch=DATASET_HATCH[d],
            linewidth=1.2,
            label=DATASET_LABELS[d],
        )
        for d in subset
    ]


def make_board_legend_handles(subset):
    return [
        Patch(
            facecolor="white",
            edgecolor="black",
            hatch=BOARD_HATCH[b],
            linewidth=1.2,
            label=BOARD_LABELS[b],
        )
        for b in subset
    ]


def figure_geometry(n_models, broken=False):
    width = 6.8 + 1.65 * n_models
    height = 7.2 if not broken else 8.6
    return width, height


def create_figure_with_info_axis(n_models, broken=False):
    width, height = figure_geometry(n_models, broken=broken)
    fig = plt.figure(figsize=(width, height), dpi=220)

    if not broken:
        ax = fig.add_subplot(111)
        fig.subplots_adjust(
            left=0.09, right=0.98,
            bottom=0.12, top=0.82
        )
        return fig, [ax], fig

    gs = GridSpec(
        2, 1,
        height_ratios=[1.0, 1.8],
        hspace=0.06,
        figure=fig
    )

    ax_top = fig.add_subplot(gs[0, 0])
    ax_bottom = fig.add_subplot(gs[1, 0], sharex=ax_top)

    fig.subplots_adjust(
        left=0.09, right=0.98,
        bottom=0.10, top=0.82
    )
    return fig, [ax_top, ax_bottom], fig


def populate_info_axis(fig, label_text, hatch_mode, subgroup_values):
    fig.text(
        0.50, 0.975, label_text,
        ha="center", va="top",
        fontsize=16, fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.22",
            facecolor="white",
            edgecolor="black"
        )
    )

    temp_handles = make_temp_legend_handles()

    if hatch_mode == "dataset":
        hatch_handles = make_dataset_legend_handles(subgroup_values)
        hatch_title = "Dataset"
    else:
        hatch_handles = make_board_legend_handles(subgroup_values)
        hatch_title = "Board"

    fig.legend(
        handles=temp_handles,
        title="Temperature",
        loc="upper center",
        bbox_to_anchor=(0.27, 0.905),
        ncol=3,
        frameon=False,
        fontsize=12,
        title_fontsize=12,
        handlelength=1.4,
        columnspacing=0.8,
        borderaxespad=0.0
    )

    fig.legend(
        handles=hatch_handles,
        title=hatch_title,
        loc="upper center",
        bbox_to_anchor=(0.75, 0.905),
        ncol=len(hatch_handles),
        frameon=False,
        fontsize=12,
        title_fontsize=12,
        handlelength=1.4,
        columnspacing=0.8,
        borderaxespad=0.0
    )


def build_positions(n_models, subgroup_count):
    model_spacing = 2.65 if subgroup_count == 2 else 2.05
    centers = np.arange(n_models) * model_spacing + 1.0

    if subgroup_count == 1:
        temp_offsets = {0.3: -0.55, 0.5: 0.0, 0.7: 0.55}
        subgroup_offsets = {0: 0.0}
        box_width = 0.26
        bar_width = 0.27
    else:
        temp_offsets = {0.3: -0.75, 0.5: 0.0, 0.7: 0.75}
        subgroup_offsets = {0: -0.18, 1: 0.18}
        box_width = 0.16
        bar_width = 0.18

    return centers, temp_offsets, subgroup_offsets, box_width, bar_width


def add_common_axis_style(ax):
    ax.grid(axis="y", alpha=0.24)
    ax.set_axisbelow(True)


def bounded_box_ylim(values, metric):
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return None

    lo = float(np.min(vals))
    hi = float(np.max(vals))

    if metric in UNIT_BOUNDED_METRICS:
        span = hi - lo if hi > lo else 1.0
        margin = max(0.03, 0.07 * span)

        y0 = lo - margin
        y1 = hi + margin

        # piccolo margine extra per far vedere bene whiskers/caps
        if lo <= 0.0:
            y0 = -0.03
        if hi >= 1.0:
            y1 = 1.03

        return y0, y1

    margin = 0.08 * (hi - lo if hi > lo else max(abs(hi), 1.0))
    return lo - margin, hi + margin

def bounded_bar_ylim(means, errors, metric):
    if len(means) == 0:
        return None
    top = max(m + e for m, e in zip(means, errors))
    if metric in UNIT_BOUNDED_METRICS:
        if top <= 0.35:
            return 0.0, 0.36
        if top <= 0.55:
            return 0.0, 0.58
        if top <= 0.80:
            return 0.0, min(0.86, top * 1.12)
        return 0.0, 1.02
    return 0.0, top * 1.15


def detect_axis_break(values, metric):
    if metric not in BROKEN_AXIS_METRICS:
        return None

    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) < 8:
        return None

    vals = np.sort(vals)
    vmin, vmax = float(vals[0]), float(vals[-1])
    vrange = vmax - vmin
    if vrange <= 0:
        return None

    # Caso molto utile per RSS: cluster bassi e alti ben separati
    if metric == "rss_peak_mb":
        low = vals[vals < 400]
        high = vals[vals > 600]
        if len(low) >= 3 and len(high) >= 3:
            low_min, low_max = float(low.min()), float(low.max())
            high_min, high_max = float(high.min()), float(high.max())

            low_pad = max(6.0, 0.08 * (low_max - low_min if low_max > low_min else 20.0))
            high_pad = max(6.0, 0.08 * (high_max - high_min if high_max > high_min else 20.0))

            return {
                "bottom": (low_min - low_pad, low_max + low_pad),
                "top": (high_min - high_pad, high_max + high_pad),
            }

    # Caso TGS: spesso ci sono due cluster molto separati
    if metric == "tgs_tokens_s":
        gaps = vals[1:] - vals[:-1]
        idx = int(np.argmax(gaps))
        max_gap = float(gaps[idx])

        if max_gap > 0.20 * vrange:
            low = vals[:idx + 1]
            high = vals[idx + 1:]

            if len(low) >= 3 and len(high) >= 3:
                low_min, low_max = float(low.min()), float(low.max())
                high_min, high_max = float(high.min()), float(high.max())

                low_pad = max(0.15, 0.10 * (low_max - low_min if low_max > low_min else 1.0))
                high_pad = max(0.15, 0.10 * (high_max - high_min if high_max > high_min else 1.0))

                return {
                    "bottom": (low_min - low_pad, low_max + low_pad),
                    "top": (high_min - high_pad, high_max + high_pad),
                }

    # fallback generico
    gaps = vals[1:] - vals[:-1]
    idx = int(np.argmax(gaps))
    max_gap = float(gaps[idx])
    low_max = float(vals[idx])
    high_min = float(vals[idx + 1])

    left_count = idx + 1
    right_count = len(vals) - left_count
    if left_count < 3 or right_count < 3:
        return None

    if max_gap < 0.18 * vrange:
        return None

    pad = min(0.12 * max_gap, 0.06 * vrange)
    bottom_max = low_max + pad
    top_min = high_min - pad
    if bottom_max >= top_min:
        return None

    return {
        "bottom": (vmin - 0.06 * vrange, bottom_max),
        "top": (top_min, vmax + 0.06 * vrange),
    }

def draw_axis_break_marks(ax_top, ax_bottom):
    d = 0.012
    kwargs = dict(transform=ax_top.transAxes, color='k', clip_on=False, linewidth=1.2)
    ax_top.plot((-d, +d), (-d, +d), **kwargs)
    ax_top.plot((1 - d, 1 + d), (-d, +d), **kwargs)

    kwargs.update(transform=ax_bottom.transAxes)
    ax_bottom.plot((-d, +d), (1 - d, 1 + d), **kwargs)
    ax_bottom.plot((1 - d, 1 + d), (1 - d, 1 + d), **kwargs)


def apply_nonbroken_axis_style(ax, metric, ylabel, values):
    ax.set_ylabel(ylabel, fontweight="bold")
    add_common_axis_style(ax)

    ylim = None
    if metric in BAR_METRICS:
        pass
    elif metric in UNIT_BOUNDED_METRICS:
        ylim = bounded_box_ylim(values, metric)

    if ylim is not None:
        ax.set_ylim(*ylim)


def apply_broken_axes_style(ax_top, ax_bottom, ylabel, break_info):
    ax_top.set_ylim(*break_info["top"])
    ax_bottom.set_ylim(*break_info["bottom"])
    add_common_axis_style(ax_top)
    add_common_axis_style(ax_bottom)
    ax_top.spines['bottom'].set_visible(False)
    ax_bottom.spines['top'].set_visible(False)
    ax_top.tick_params(labeltop=False, bottom=False)
    ax_bottom.xaxis.tick_bottom()
    ax_bottom.set_ylabel(ylabel, fontweight="bold")
    # Etichetta Y centrata visivamente fra entrambi gli intervalli.
    ax_bottom.yaxis.set_label_coords(-0.085, 1.13)
    draw_axis_break_marks(ax_top, ax_bottom)


# Data loading

def load_all_detail_csv(root: Path):
    frames = []
    for csv_path in root.rglob("metriche_dettaglio.csv"):
        parts = csv_path.parts
        try:
            idx = parts.index("risultati_completi")
            board = parts[idx + 1]
            dataset = parts[idx + 2]
            model = parts[idx + 3]
            temp_folder = parts[idx + 4]
        except Exception:
            print(f"SKIP path non riconosciuto: {csv_path}")
            continue

        temp = temp_from_folder(temp_folder)
        if temp is None:
            continue

        df = pd.read_csv(csv_path)
        df["plot_board"] = board
        df["plot_dataset"] = dataset
        df["plot_model_raw"] = model
        df["plot_model"] = display_model(model)
        df["plot_temp"] = temp
        frames.append(df)
        print(f"CARICATO {csv_path} -> {len(df)} righe")

    if not frames:
        raise RuntimeError("Nessun metriche_dettaglio.csv trovato")
    return pd.concat(frames, ignore_index=True)


# Plotting


def add_model_separators(axes, centers):
    """Draw dashed separators between models."""
    for x_sep in (centers[:-1] + centers[1:]) / 2.0:
        for ax in axes:
            ax.axvline(
                x=x_sep,
                color="#999999",
                linestyle=(0, (4, 4)),
                linewidth=0.9,
                alpha=0.70,
                zorder=0
            )

def grouped_boxplot(df, metric, ylabel, x_model_order, hatch_mode, out_path, label_text, subgroup_values):
    if metric not in df.columns:
        return
    data = df.copy()
    data[metric] = pd.to_numeric(data[metric], errors="coerce")
    data = data[data[metric].notna()]
    if data.empty:
        return

    break_info = detect_axis_break(data[metric].values, metric)
    fig, axes, ax_info = create_figure_with_info_axis(len(x_model_order), broken=break_info is not None)
    centers, temp_offsets, subgroup_offsets, box_width, _ = build_positions(len(x_model_order), len(subgroup_values))

    drawn = 0
    all_vals = []
    for i, model in enumerate(x_model_order):
        for temp in TEMP_ORDER:
            for s_idx, subgroup in enumerate(subgroup_values):
                if hatch_mode == "dataset":
                    sub = data[(data["plot_model_raw"] == model) & (data["plot_temp"] == temp) & (data["plot_dataset"] == subgroup)]
                    hatch = DATASET_HATCH[subgroup]
                else:
                    sub = data[(data["plot_model_raw"] == model) & (data["plot_temp"] == temp) & (data["plot_board"] == subgroup)]
                    hatch = BOARD_HATCH[subgroup]

                vals = sub[metric].dropna().values
                if len(vals) == 0:
                    continue

                all_vals.extend(vals.tolist())
                edge = TEMP_STYLE[temp]["edge"]
                face = TEMP_STYLE[temp]["face"]
                pos = centers[i] + temp_offsets[temp] + subgroup_offsets[s_idx]

                for ax in axes:
                    bp = ax.boxplot(
                        [vals],
                        positions=[pos],
                        widths=box_width,
                        patch_artist=True,
                        showfliers=False,
                        whis=(0, 100),
                        medianprops=dict(color="black", linewidth=2.1, zorder=6),
                        whiskerprops=dict(color=edge, linewidth=1.1, zorder=5),
                        capprops=dict(color=edge, linewidth=1.1, zorder=5),
                        boxprops=dict(facecolor=face, edgecolor=edge, linewidth=1.1, zorder=3),
                    )
                    for patch in bp["boxes"]:
                        patch.set_facecolor(face)
                        patch.set_edgecolor(edge)
                        patch.set_hatch(hatch)
                        patch.set_linewidth(1.1)
                drawn += 1

    if drawn == 0:
        plt.close(fig)
        return

    if break_info is None:
        ax = axes[0]
        ax.set_xticks(centers)
        ax.set_xticklabels([display_model(m) for m in x_model_order])
        apply_nonbroken_axis_style(ax, metric, ylabel, all_vals)
    else:
        ax_top, ax_bottom = axes
        ax_bottom.set_xticks(centers)
        ax_bottom.set_xticklabels([display_model(m) for m in x_model_order])
        ax_top.set_xticks(centers)
        ax_top.tick_params(axis="x", labelbottom=False)
        apply_broken_axes_style(ax_top, ax_bottom, ylabel, break_info)

    add_model_separators(axes, centers)
    populate_info_axis(ax_info, label_text, hatch_mode, subgroup_values)
    save_plot(fig, out_path)


def grouped_barplot(df, metric, ylabel, x_model_order, hatch_mode, out_path, label_text, subgroup_values):
    if metric not in df.columns:
        return
    data = df.copy()
    data[metric] = pd.to_numeric(data[metric], errors="coerce")
    data = data[data[metric].notna()]
    if data.empty:
        return

    fig, axes, ax_info = create_figure_with_info_axis(len(x_model_order), broken=False)
    ax = axes[0]
    centers, temp_offsets, subgroup_offsets, _, bar_width = build_positions(len(x_model_order), len(subgroup_values))

    drawn = 0
    mean_vals = []
    err_vals = []
    for i, model in enumerate(x_model_order):
        for temp in TEMP_ORDER:
            for s_idx, subgroup in enumerate(subgroup_values):
                if hatch_mode == "dataset":
                    sub = data[(data["plot_model_raw"] == model) & (data["plot_temp"] == temp) & (data["plot_dataset"] == subgroup)]
                    hatch = DATASET_HATCH[subgroup]
                else:
                    sub = data[(data["plot_model_raw"] == model) & (data["plot_temp"] == temp) & (data["plot_board"] == subgroup)]
                    hatch = BOARD_HATCH[subgroup]

                vals = sub[metric].dropna().values
                if len(vals) == 0:
                    continue

                mean = float(np.mean(vals))
                sem = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
                edge = TEMP_STYLE[temp]["edge"]
                face = TEMP_STYLE[temp]["face"]
                pos = centers[i] + temp_offsets[temp] + subgroup_offsets[s_idx]

                ax.bar(
                    pos, mean, width=bar_width,
                    color=face, edgecolor=edge, linewidth=1.1, hatch=hatch, zorder=3
                )
                if sem > 0:
                    yerr_low = min(sem, mean)
                    yerr_high = min(sem, 1.0 - mean) if metric in UNIT_BOUNDED_METRICS else sem
                    ax.errorbar(
                        pos, mean, yerr=[[yerr_low], [yerr_high]], fmt="none",
                        ecolor=edge, elinewidth=1.1, capsize=4, zorder=4
                    )
                mean_vals.append(mean)
                err_vals.append(sem)
                drawn += 1

    if drawn == 0:
        plt.close(fig)
        return

    ax.set_xticks(centers)
    ax.set_xticklabels([display_model(m) for m in x_model_order])
    ax.set_ylabel(ylabel, fontweight="bold")
    ylim = bounded_bar_ylim(mean_vals, err_vals, metric)
    if ylim is not None:
        ax.set_ylim(*ylim)
    add_common_axis_style(ax)
    add_model_separators(axes, centers)
    populate_info_axis(ax_info, label_text, hatch_mode, subgroup_values)
    save_plot(fig, out_path)


def plot_metric(df, metric, ylabel, x_model_order, hatch_mode, out_path, label_text, subgroup_values):
    if metric in BAR_METRICS:
        grouped_barplot(df, metric, ylabel, x_model_order, hatch_mode, out_path, label_text, subgroup_values)
    else:
        grouped_boxplot(df, metric, ylabel, x_model_order, hatch_mode, out_path, label_text, subgroup_values)


# Figure generation

def metric_df(df, metric):
    if metric not in df.columns:
        return pd.DataFrame()
    out = df.copy()
    out[metric] = pd.to_numeric(out[metric], errors="coerce")
    out = out[out[metric].notna()]
    return out


def generate_board_specific(df):
    base_out = OUT / "board_specific"
    for board in BOARD_ORDER:
        board_df = df[df["plot_board"] == board].copy()
        if board_df.empty:
            continue
        models = BOARD_MODELS[board]
        label_text = BOARD_LABELS[board]

        for metric, ylabel in COMMON_METRICS.items():
            mdf = metric_df(board_df, metric)
            if mdf.empty:
                continue
            out_path = base_out / board / "confronto_dataset" / f"plot_{metric}.png"
            plot_metric(mdf, metric, ylabel, models, "dataset", out_path, label_text, DATASET_ORDER)

        asqa_df = board_df[board_df["plot_dataset"] == "asqa"].copy()
        for metric, ylabel in ASQA_ONLY_METRICS.items():
            mdf = metric_df(asqa_df, metric)
            if mdf.empty:
                continue
            out_path = base_out / board / "solo_asqa" / f"plot_{metric}.png"
            plot_metric(mdf, metric, ylabel, models, "dataset", out_path, label_text, ["asqa"])

        squad_df = board_df[board_df["plot_dataset"] == "squad"].copy()
        for metric, ylabel in SQUAD_ONLY_METRICS.items():
            mdf = metric_df(squad_df, metric)
            if mdf.empty:
                continue
            out_path = base_out / board / "solo_squad" / f"plot_{metric}.png"
            plot_metric(mdf, metric, ylabel, models, "dataset", out_path, label_text, ["squad"])


def generate_qwen_family(df):
    base_out = OUT / "qwen_family"
    for board in BOARD_ORDER:
        board_df = df[df["plot_board"] == board].copy()
        if board_df.empty:
            continue
        models = QWEN_FAMILY[board]
        label_text = BOARD_LABELS[board]
        board_df = board_df[board_df["plot_model_raw"].isin(models)].copy()

        for metric, ylabel in COMMON_METRICS.items():
            mdf = metric_df(board_df, metric)
            if mdf.empty:
                continue
            out_path = base_out / board / "confronto_dataset" / f"plot_{metric}.png"
            plot_metric(mdf, metric, ylabel, models, "dataset", out_path, label_text, DATASET_ORDER)

        asqa_df = board_df[board_df["plot_dataset"] == "asqa"].copy()
        for metric, ylabel in ASQA_ONLY_METRICS.items():
            mdf = metric_df(asqa_df, metric)
            if mdf.empty:
                continue
            out_path = base_out / board / "solo_asqa" / f"plot_{metric}.png"
            plot_metric(mdf, metric, ylabel, models, "dataset", out_path, label_text, ["asqa"])

        squad_df = board_df[board_df["plot_dataset"] == "squad"].copy()
        for metric, ylabel in SQUAD_ONLY_METRICS.items():
            mdf = metric_df(squad_df, metric)
            if mdf.empty:
                continue
            out_path = base_out / board / "solo_squad" / f"plot_{metric}.png"
            plot_metric(mdf, metric, ylabel, models, "dataset", out_path, label_text, ["squad"])


def generate_family_7b(df):
    base_out = OUT / "family_7b"
    x_order = ["Llama2 7B", "Mistral 7B", "Qwen 7B"]
    sub = df[df["plot_model"].isin(x_order)].copy()
    sub["plot_model_raw"] = sub["plot_model"]

    asqa_df = sub[sub["plot_dataset"] == "asqa"].copy()
    for metric, ylabel in {**COMMON_METRICS, **ASQA_ONLY_METRICS}.items():
        mdf = metric_df(asqa_df, metric)
        if mdf.empty:
            continue
        out_path = base_out / "asqa" / f"plot_{metric}.png"
        plot_metric(mdf, metric, ylabel, x_order, "board", out_path, DATASET_LABELS["asqa"], BOARD_ORDER)

    squad_df = sub[sub["plot_dataset"] == "squad"].copy()
    for metric, ylabel in {**COMMON_METRICS, **SQUAD_ONLY_METRICS}.items():
        mdf = metric_df(squad_df, metric)
        if mdf.empty:
            continue
        out_path = base_out / "squad" / f"plot_{metric}.png"
        plot_metric(mdf, metric, ylabel, x_order, "board", out_path, DATASET_LABELS["squad"], BOARD_ORDER)


# Main

def main():
    print("=" * 80)
    print("CARICAMENTO DATI")
    print("=" * 80)
    df = load_all_detail_csv(ROOT)
    ensure_dir(OUT)

    print("\n" + "=" * 80)
    print("BOARD-SPECIFIC")
    print("=" * 80)
    generate_board_specific(df)

    print("\n" + "=" * 80)
    print("QWEN FAMILY")
    print("=" * 80)
    generate_qwen_family(df)

    print("\n" + "=" * 80)
    print("FAMILY 7B")
    print("=" * 80)
    generate_family_7b(df)

    print("\nCOMPLETATO.")
    print(f"Output salvato in: {OUT}")

if __name__ == "__main__":
    main()


