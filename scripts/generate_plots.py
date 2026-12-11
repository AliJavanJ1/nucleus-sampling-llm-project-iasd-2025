"""Generate publication-quality figures from experiment CSVs into `assets/`."""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
ASSETS_DIR = ROOT / "assets"

# Refined, colorblind-friendly editorial palette
MODEL_STYLES = {
    "Qwen3-0.6B-Base": {
        "color": "#2563EB",
        "fill": "#DBEAFE",
        "marker": "o",
        "label": "Qwen3-0.6B-Base (2025)",
    },
    "gpt2-large": {
        "color": "#EA580C",
        "fill": "#FFEDD5",
        "marker": "s",
        "label": "GPT-2 Large (2019)",
    },
}

FAMILY_STYLES = {
    "temperature": {"color": "#7C3AED", "marker": "o", "label": "Temperature (t)"},
    "top_k": {"color": "#0891B2", "marker": "s", "label": "Top-k (k)"},
    "top_p": {"color": "#D97706", "marker": "D", "label": "Nucleus / Top-p (p)"},
}

INK = "#0F172A"
MUTED = "#475569"
GRID = "#E2E8F0"
PANEL_BG = "#F8FAFC"
SPINE = "#CBD5E1"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "figure.facecolor": "white",
            "axes.facecolor": PANEL_BG,
            "axes.edgecolor": SPINE,
            "axes.linewidth": 0.9,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
            "savefig.facecolor": "white",
            "savefig.dpi": 220,
        }
    )


def style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="both", alpha=0.85, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9.5, length=4, color=SPINE)


def load_results() -> tuple[pd.DataFrame, pd.DataFrame]:
    main_files = sorted(RESULTS_DIR.glob("results_main__*.csv"))
    beam_files = sorted(RESULTS_DIR.glob("results_beam__*.csv"))
    if not main_files or not beam_files:
        raise FileNotFoundError(f"Expected CSV files in {RESULTS_DIR}")

    df_main = pd.concat([pd.read_csv(f) for f in main_files], ignore_index=True)
    df_beam = pd.concat([pd.read_csv(f) for f in beam_files], ignore_index=True)

    for col in ("x", "ppl", "repeat_rate", "self_bleu"):
        df_main[col] = pd.to_numeric(df_main[col], errors="coerce")
    for col in ("beams", "avg_new_tokens", "avg_distinct_trigrams", "stop_early_rate"):
        df_beam[col] = pd.to_numeric(df_beam[col], errors="coerce")

    df_main["model"] = df_main["model_id"].str.split("/").str[-1]
    df_beam["model"] = df_beam["model_id"].str.split("/").str[-1]
    return df_main, df_beam


def add_header(fig: plt.Figure, title: str, subtitle: str, y_title: float = 0.985) -> None:
    fig.text(0.5, y_title, title, ha="center", va="top", fontsize=15, fontweight="bold", color=INK)
    fig.text(0.5, y_title - 0.052, subtitle, ha="center", va="top", fontsize=10, color=MUTED)


def add_model_legend(fig: plt.Figure, y: float = 0.875) -> None:
    handles = [
        plt.Line2D(
            [0],
            [0],
            color=st["color"],
            marker=st["marker"],
            markersize=7.5,
            markeredgecolor="white",
            markeredgewidth=1.4,
            linewidth=2.5,
            label=st["label"],
        )
        for st in MODEL_STYLES.values()
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=2,
        fontsize=10,
        framealpha=0.95,
        columnspacing=2.2,
        handlelength=2.4,
        borderpad=0.5,
    )


def plot_perplexity_curves(df_main: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 5.2))
    fig.subplots_adjust(top=0.74, bottom=0.14, left=0.06, right=0.98, wspace=0.25)

    add_header(
        fig,
        "Perplexity Calibration Across Decoding Strategies",
        "Continuation perplexity on OpenWebText prompts (N = 8, max_new_tokens = 100, seed = 44)  ·  Lower PPL = higher model confidence",
    )
    add_model_legend(fig, y=0.875)

    panels = [
        ("temperature", "Temperature (t)", "t (log-scale y-axis)"),
        ("top_k", "Top-k Sampling", "k (log scale)"),
        ("top_p", "Nucleus / Top-p Sampling", "p (probability mass)"),
    ]

    for ax, (family, title, xlabel) in zip(axes, panels):
        style_axis(ax)
        sub_f = df_main[df_main["family"] == family]

        for model, st in MODEL_STYLES.items():
            sub = sub_f[sub_f["model"] == model].sort_values("x")
            ax.plot(
                sub["x"],
                sub["ppl"],
                color=st["color"],
                marker=st["marker"],
                markersize=7.5,
                markeredgecolor="white",
                markeredgewidth=1.5,
                linewidth=2.5,
                zorder=4,
            )

        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel(xlabel, fontsize=10, labelpad=7)

        if family == "temperature":
            ax.set_ylabel("Continuation Perplexity (PPL)", fontsize=10, labelpad=7)
            ax.set_yscale("log")
            ax.set_ylim(2.0, 1200)
            ax.set_yticks([2, 5, 10, 20, 50, 100, 500])
            ax.get_yaxis().set_major_formatter(mticker.ScalarFormatter())
            ax.yaxis.set_minor_formatter(mticker.NullFormatter())
            ax.set_xticks([0.5, 0.7, 0.9, 1.0, 1.2])
            ax.set_xlim(0.45, 1.26)

            ax.axvline(1.0, color="#94A3B8", linestyle="--", linewidth=1.1, zorder=2)
            ax.axvspan(1.04, 1.26, color="#FEE2E2", alpha=0.55, zorder=1)
            ax.annotate(
                "Coherence collapse (t = 1.2)\nQwen3: 613 · GPT-2: 511",
                xy=(1.19, 550),
                xytext=(0.50, 240),
                fontsize=8.8,
                fontweight="normal",
                color="#991B1B",
                bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#FCA5A5", alpha=0.95),
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2, connectionstyle="arc3,rad=-0.12"),
                zorder=5,
            )

        elif family == "top_k":
            ax.set_xscale("log")
            ax.set_xticks([1, 10, 40, 160, 640])
            ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
            ax.xaxis.set_minor_formatter(mticker.NullFormatter())
            ax.set_xlim(0.75, 950)
            ax.set_ylim(0.5, 21.5)
            # Annotate right endpoints cleanly
            ax.annotate("18.6", (640, 18.63), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.8, fontweight="bold", color=MODEL_STYLES["Qwen3-0.6B-Base"]["color"])
            ax.annotate("13.3", (640, 13.29), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8.8, fontweight="bold", color=MODEL_STYLES["gpt2-large"]["color"])

        elif family == "top_p":
            ax.set_xticks([0.85, 0.90, 0.95, 0.99])
            ax.set_xlim(0.84, 1.002)
            ax.set_ylim(6.5, 26.5)
            ax.annotate("23.8", (0.99, 23.76), xytext=(-14, 7), textcoords="offset points", ha="center", fontsize=8.8, fontweight="bold", color=MODEL_STYLES["Qwen3-0.6B-Base"]["color"])
            ax.annotate("16.2", (0.95, 16.20), xytext=(-18, 6), textcoords="offset points", ha="center", fontsize=8.8, fontweight="bold", color=MODEL_STYLES["gpt2-large"]["color"])
            ax.annotate("9.4", (0.99, 9.40), xytext=(-10, -14), textcoords="offset points", ha="center", fontsize=8.8, fontweight="bold", color=MODEL_STYLES["gpt2-large"]["color"])

    out_path = ASSETS_DIR / "perplexity_curves.png"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return out_path


def plot_repetition_and_diversity(df_main: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(14.8, 8.0))
    fig.subplots_adjust(top=0.81, bottom=0.09, left=0.065, right=0.98, wspace=0.20, hspace=0.30)

    add_header(
        fig,
        "Degeneration (Looping) & Lexical Diversity Across Decoding Strategies",
        "Top: Repeated-suffix rate (↓ lower = less degenerate looping)  ·  Bottom: Self-BLEU-4 (↓ lower = more diverse continuations)",
        y_title=0.985,
    )
    add_model_legend(fig, y=0.905)

    families = [
        ("temperature", "Temperature (t)", "t"),
        ("top_k", "Top-k Sampling", "k (log scale)"),
        ("top_p", "Nucleus / Top-p Sampling", "p (probability mass)"),
    ]

    for col_idx, (family, col_title, xlabel) in enumerate(families):
        sub_f = df_main[df_main["family"] == family]

        # Row 0: Repetition Rate (%)
        ax_rep = axes[0, col_idx]
        style_axis(ax_rep)
        for model, st in MODEL_STYLES.items():
            sub = sub_f[sub_f["model"] == model].sort_values("x")
            y_pct = sub["repeat_rate"] * 100.0
            ax_rep.plot(
                sub["x"],
                y_pct,
                color=st["color"],
                marker=st["marker"],
                markersize=7.0,
                markeredgecolor="white",
                markeredgewidth=1.4,
                linewidth=2.4,
                zorder=4,
            )
            ax_rep.fill_between(sub["x"], 0, y_pct, color=st["color"], alpha=0.09, zorder=2)

        ax_rep.set_title(col_title, fontsize=12, fontweight="bold", pad=10)
        ax_rep.set_ylim(-4, 88)
        ax_rep.set_yticks([0, 25, 50, 75])
        ax_rep.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
        if col_idx == 0:
            ax_rep.set_ylabel("Suffix Repetition Rate (↓)", fontsize=10, labelpad=7)
        else:
            ax_rep.set_yticklabels([])

        if family == "top_k":
            ax_rep.annotate(
                "Greedy (k = 1): 25% looping\n0% across all k ≥ 10",
                xy=(1.0, 25.0),
                xytext=(12.0, 16.0),
                fontsize=8.6,
                color="#1E3A8A",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#93C5FD", alpha=0.95),
                arrowprops=dict(arrowstyle="->", color=MODEL_STYLES["Qwen3-0.6B-Base"]["color"], lw=1.2),
                zorder=5,
            )

        # Row 1: Self-BLEU-4
        ax_sb = axes[1, col_idx]
        style_axis(ax_sb)
        for model, st in MODEL_STYLES.items():
            sub = sub_f[sub_f["model"] == model].sort_values("x")
            ax_sb.plot(
                sub["x"],
                sub["self_bleu"],
                color=st["color"],
                marker=st["marker"],
                markersize=7.0,
                markeredgecolor="white",
                markeredgewidth=1.4,
                linewidth=2.4,
                zorder=4,
            )

        ax_sb.set_ylim(-0.008, 0.205)
        ax_sb.set_yticks([0.00, 0.05, 0.10, 0.15, 0.20])
        ax_sb.set_xlabel(xlabel, fontsize=10, labelpad=7)
        if col_idx == 0:
            ax_sb.set_ylabel("Self-BLEU-4 (↓ more diverse)", fontsize=10, labelpad=7)
        else:
            ax_sb.set_yticklabels([])

        # Peak annotations on Self-BLEU
        if family == "temperature":
            ax_sb.annotate("0.177", (0.9, 0.1766), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.6, fontweight="bold", color=MODEL_STYLES["gpt2-large"]["color"])
        elif family == "top_k":
            ax_sb.annotate("0.125", (1.0, 0.1253), xytext=(16, 4), textcoords="offset points", ha="left", fontsize=8.6, fontweight="bold", color=MODEL_STYLES["gpt2-large"]["color"])
        elif family == "top_p":
            ax_sb.annotate("0.102", (0.95, 0.1020), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.6, fontweight="bold", color=MODEL_STYLES["gpt2-large"]["color"])

        # Shared x-axis formatting for both rows in this column
        for ax in (ax_rep, ax_sb):
            if family == "temperature":
                ax.set_xticks([0.5, 0.7, 0.9, 1.0, 1.2])
                ax.set_xlim(0.45, 1.25)
            elif family == "top_k":
                ax.set_xscale("log")
                ax.set_xticks([1, 10, 40, 160, 640])
                ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
                ax.xaxis.set_minor_formatter(mticker.NullFormatter())
                ax.set_xlim(0.75, 950)
            elif family == "top_p":
                ax.set_xticks([0.85, 0.90, 0.95, 0.99])
                ax.set_xlim(0.84, 1.002)

    out_path = ASSETS_DIR / "repetition_and_diversity.png"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return out_path


def plot_beam_width_effects(df_beam: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 5.1))
    fig.subplots_adjust(top=0.73, bottom=0.14, left=0.06, right=0.98, wspace=0.26)

    add_header(
        fig,
        "Beam Search Width Effects (B = 1 to 16)",
        "Comparing greedy decoding (B = 1) vs. expanding beam widths on OpenWebText prompts (N = 8, max_new_tokens = 100)",
    )
    add_model_legend(fig, y=0.875)

    beams_order = [1, 2, 4, 8, 16]

    # Panel 1: Avg Continuation Length
    ax0 = axes[0]
    style_axis(ax0)
    ax0.axhline(100, color="#94A3B8", linestyle="--", linewidth=1.1, zorder=2)
    ax0.text(1.05, 100.8, "max_new_tokens = 100", fontsize=8.4, color=MUTED)
    for model, st in MODEL_STYLES.items():
        sub = df_beam[df_beam["model"] == model].sort_values("beams")
        ax0.plot(
            sub["beams"],
            sub["avg_new_tokens"],
            color=st["color"],
            marker=st["marker"],
            markersize=7.5,
            markeredgecolor="white",
            markeredgewidth=1.5,
            linewidth=2.5,
            zorder=4,
        )
    ax0.set_xscale("log", base=2)
    ax0.set_xticks(beams_order)
    ax0.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax0.set_ylim(81, 104)
    ax0.set_title("Avg. Continuation Length", fontsize=12, fontweight="bold", pad=10)
    ax0.set_xlabel("Beam width (B, log2 scale)", fontsize=10, labelpad=7)
    ax0.set_ylabel("Tokens generated", fontsize=10, labelpad=7)
    ax0.annotate("84.5", (4, 84.5), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=8.8, fontweight="bold", color=MODEL_STYLES["gpt2-large"]["color"])

    # Panel 2: Avg Distinct Word Trigrams
    ax1 = axes[1]
    style_axis(ax1)
    ax1.axvspan(3.3, 9.5, color="#FEF3C7", alpha=0.55, zorder=1)
    ax1.text(5.65, 71.7, "Diversity dip\n(B = 4–8)", ha="center", va="top", fontsize=8.5, color="#92400E", fontweight="bold")
    for model, st in MODEL_STYLES.items():
        sub = df_beam[df_beam["model"] == model].sort_values("beams")
        ax1.plot(
            sub["beams"],
            sub["avg_distinct_trigrams"],
            color=st["color"],
            marker=st["marker"],
            markersize=7.5,
            markeredgecolor="white",
            markeredgewidth=1.5,
            linewidth=2.5,
            zorder=4,
        )
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(beams_order)
    ax1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax1.set_ylim(56, 73.2)
    ax1.set_title("Lexical Variety (Distinct Trigrams)", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("Beam width (B, log2 scale)", fontsize=10, labelpad=7)
    ax1.set_ylabel("Avg. distinct word trigrams (↑)", fontsize=10, labelpad=7)
    ax1.annotate("69.4", (16, 69.375), xytext=(-2, 8), textcoords="offset points", ha="center", fontsize=8.8, fontweight="bold", color=MODEL_STYLES["Qwen3-0.6B-Base"]["color"])
    ax1.annotate("58.6", (4, 58.625), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8.8, fontweight="bold", color=MODEL_STYLES["gpt2-large"]["color"])

    # Panel 3: Early-Stop Rate (%) as crisp grouped bars
    ax2 = axes[2]
    style_axis(ax2)
    ax2.grid(True, axis="y", alpha=0.85, zorder=0)
    ax2.grid(False, axis="x")
    x_pos = np.arange(len(beams_order))
    width = 0.34

    for idx, (model, st) in enumerate(MODEL_STYLES.items()):
        sub = df_beam[df_beam["model"] == model].set_index("beams").loc[beams_order]
        vals = sub["stop_early_rate"].values * 100.0
        offset = -width / 2 if idx == 0 else width / 2
        bars = ax2.bar(
            x_pos + offset,
            vals,
            width=width,
            color=st["color"],
            alpha=0.88,
            edgecolor="white",
            linewidth=1.0,
            zorder=3,
        )
        for bar, val in zip(bars, vals):
            if val > 0:
                ax2.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.5,
                    f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                    color=st["color"],
                )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([str(b) for b in beams_order])
    ax2.set_ylim(0, 18.5)
    ax2.set_yticks([0, 5, 10, 15])
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax2.set_title("Early-Stop Rate (< 20 tokens)", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel("Beam width (B)", fontsize=10, labelpad=7)
    ax2.set_ylabel("Early-stop rate (%)", fontsize=10, labelpad=7)
    ax2.text(
        0.5,
        0.92,
        "Qwen3-0.6B-Base: 0% across all beam widths",
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=8.5,
        color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#BFDBFE", alpha=0.92),
    )

    out_path = ASSETS_DIR / "beam_width_effects.png"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return out_path


def plot_quality_diversity_tradeoff(df_main: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), sharey=True)
    fig.subplots_adjust(top=0.74, bottom=0.14, left=0.07, right=0.98, wspace=0.14)

    add_header(
        fig,
        "Perplexity vs. Diversity Trade-off Landscape",
        "Bottom-left = confident & diverse  ·  Marker size scales with suffix-repetition rate  ·  t = 1.2 collapse (PPL > 500) omitted for clarity",
    )

    handles = [
        plt.Line2D(
            [0],
            [0],
            color=st["color"],
            marker=st["marker"],
            markersize=7.5,
            markeredgecolor="white",
            markeredgewidth=1.3,
            linewidth=2.0,
            label=st["label"],
        )
        for st in FAMILY_STYLES.values()
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.875),
        ncol=3,
        fontsize=10,
        framealpha=0.95,
        columnspacing=2.0,
    )

    # Curated non-overlapping label offsets per (model, family, x)
    label_specs = {
        ("gpt2-large", "temperature", 0.5): ("t=0.5", (-16, 11)),
        ("gpt2-large", "temperature", 0.9): ("t=0.9", (12, -2)),
        ("gpt2-large", "top_k", 1.0): ("k=1", (12, 4)),
        ("gpt2-large", "top_k", 10.0): ("k=10", (-26, 10)),
        ("gpt2-large", "top_k", 640.0): ("k=640", (10, -11)),
        ("gpt2-large", "top_p", 0.9): ("p=0.90", (12, -9)),
        ("gpt2-large", "top_p", 0.95): ("p=0.95", (12, 4)),
        ("Qwen3-0.6B-Base", "temperature", 0.5): ("t=0.5", (-2, 11)),
        ("Qwen3-0.6B-Base", "temperature", 1.0): ("t=1.0", (8, 9)),
        ("Qwen3-0.6B-Base", "top_k", 1.0): ("k=1 (25% loop)", (-4, -17)),
        ("Qwen3-0.6B-Base", "top_k", 40.0): ("k=40", (0, 11)),
        ("Qwen3-0.6B-Base", "top_k", 640.0): ("k=640", (-4, -15)),
        ("Qwen3-0.6B-Base", "top_p", 0.85): ("p=0.85", (-24, -15)),
        ("Qwen3-0.6B-Base", "top_p", 0.99): ("p=0.99", (8, -11)),
    }

    models_order = [("gpt2-large", "GPT-2 Large (2019)"), ("Qwen3-0.6B-Base", "Qwen3-0.6B-Base (2025)")]
    for ax, (model, title) in zip(axes, models_order):
        style_axis(ax)
        sub_m = df_main[(df_main["model"] == model) & (df_main["ppl"] < 100)].copy()

        for family, st in FAMILY_STYLES.items():
            sub = sub_m[sub_m["family"] == family].sort_values("x")
            ax.plot(
                sub["ppl"],
                sub["self_bleu"],
                color=st["color"],
                linewidth=1.7,
                alpha=0.6,
                zorder=3,
            )
            sizes = 55 + sub["repeat_rate"] * 220
            ax.scatter(
                sub["ppl"],
                sub["self_bleu"],
                s=sizes,
                color=st["color"],
                marker=st["marker"],
                edgecolors="white",
                linewidths=1.3,
                alpha=0.92,
                zorder=4,
            )

            for _, row in sub.iterrows():
                key = (model, family, float(row["x"]))
                if key in label_specs:
                    text, offset = label_specs[key]
                    ax.annotate(
                        text,
                        (row["ppl"], row["self_bleu"]),
                        xytext=offset,
                        textcoords="offset points",
                        fontsize=8.3,
                        fontweight="bold",
                        color=st["color"],
                        zorder=5,
                    )

        if model == "Qwen3-0.6B-Base":
            ax.text(
                0.04,
                0.60,
                "Consistent low Self-BLEU (0.015–0.030)\n& 0% suffix looping across all stochastic sweeps",
                transform=ax.transAxes,
                ha="left",
                va="center",
                fontsize=8.8,
                color="#1E3A8A",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#BFDBFE", alpha=0.94),
                zorder=5,
            )

        ax.set_xscale("log")
        ax.set_xlim(1.6, 36)
        ax.set_xticks([2, 5, 10, 20, 30])
        ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_ylim(-0.008, 0.205)
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("Continuation Perplexity (PPL, log scale)", fontsize=10, labelpad=7)

        outlier_ppl = df_main[(df_main["model"] == model) & (df_main["family"] == "temperature") & (df_main["x"] == 1.2)]["ppl"].iloc[0]
        ax.text(
            0.97,
            0.95,
            f"Omitted outlier: t = 1.2\n(PPL = {outlier_ppl:.0f})",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.3,
            color=MUTED,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#E2E8F0", alpha=0.92),
        )

    axes[0].set_ylabel("Self-BLEU-4 (↓ more diverse)", fontsize=10, labelpad=7)

    out_path = ASSETS_DIR / "quality_diversity_tradeoff.png"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return out_path


def main() -> None:
    configure_style()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    df_main, df_beam = load_results()

    outputs = [
        plot_perplexity_curves(df_main),
        plot_repetition_and_diversity(df_main),
        plot_beam_width_effects(df_beam),
        plot_quality_diversity_tradeoff(df_main),
    ]
    for path in outputs:
        print(f"Saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
