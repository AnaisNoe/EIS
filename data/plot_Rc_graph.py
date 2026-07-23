"""
================================================================================
EIS COATING CLASSIFICATION — Rc (COATING RESISTANCE) PLOTS
================================================================================

WHAT THIS SCRIPT DOES
--------------------------------------------------------------------------------
Plots coating resistance (Rc) versus time for every sample in the wide-format
EIS dataset (the same CSV consumed by the feature-engineering pipeline), so
the raw Rc trajectories can be inspected visually alongside the coating
type (Intact/Defective) at each timestamp.

For every sample, the script produces:
    - One individual PNG plot (Rc vs time, log-scale y-axis, points colored
      by coating type at each timestamp), named after the sample.
    - One combined figure showing all samples side by side in a grid.
    - A print-ready version of that combined figure, split across 2 A4
      portrait pages with larger fonts/markers for legibility on paper.

Usage:
    Edit CSV_PATH and OUTPUT_DIR at the bottom of this file (in the
    `if __name__ == "__main__":` block) to point at your own data, then run:
        python plot_Rc_graph.py
================================================================================
"""

import sys
import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D

# ── CONFIG ────────────────────────────────────────────────────────────────────
DPI_INDIV    = 150
DPI_COMBINED = 300
MARKER_SIZE  = 5
LINE_WIDTH   = 1.2

# Fixed y-axis range shared by every plot (individual + combined)
Y_MIN = 1e4
Y_MAX = 1e15

COLOR_D = "#E06C00"   # orange for degraded
COLOR_I = "#2b2b2b"   # dark grey for intact

TYPE_COLOR = {"d": COLOR_D, "i": COLOR_I}
TYPE_LABEL = {"d": "D (Direct)", "i": "I (Inverse)"}

# ── HELPERS ───────────────────────────────────────────────────────────────────
def parse_time_points(columns):
    pattern = re.compile(r"^Rc_(.+)$")
    suffixes = []
    for col in columns:
        m = pattern.match(col)
        if m:
            suffixes.append(m.group(1))
    def sort_key(s):
        nums = re.findall(r"\d+", s)
        return (int(nums[0]), int(nums[1]) if len(nums) > 1 else 0)
    return sorted(suffixes, key=sort_key)


def get_numeric_hour(suffix):
    nums = re.findall(r"\d+", suffix)
    if not nums:
        return None
    hour = float(nums[0])
    if len(nums) > 1:
        hour += int(nums[1]) * 0.05
    return hour


def extract_sample_series(row, columns):
    suffixes = parse_time_points(columns)
    times, rcs, types = [], [], []
    for suf in suffixes:
        rc_col   = f"Rc_{suf}"
        type_col = f"Type_{suf}"
        if rc_col not in columns or type_col not in columns:
            continue
        rc_val   = row.get(rc_col,   np.nan)
        type_val = row.get(type_col, np.nan)
        if pd.isna(rc_val) or pd.isna(type_val):
            continue
        try:
            rc_val = float(str(rc_val).replace(",", "."))
        except (ValueError, TypeError):
            continue
        if rc_val <= 0:
            continue
        hour = get_numeric_hour(suf)
        if hour is None:
            continue
        times.append(hour)
        rcs.append(rc_val)
        types.append(str(type_val).strip().lower())
    return times, rcs, types


def plot_single(sample_name, times, rcs, types, ax=None, title=True, fontscale=1.0,
                 show_legend=True, title_fontsize=None):
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(5, 3.8))
    else:
        fig = None

    if len(times) == 0:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes,
                ha="center", va="center", fontsize=9 * fontscale, color="grey")
    else:
        for t_h, rc, typ in zip(times, rcs, types):
            ax.plot(t_h, rc, marker="s", color=TYPE_COLOR.get(typ, "blue"),
                    markersize=MARKER_SIZE * fontscale, linestyle="None", zorder=5)
        for i in range(len(times) - 1):
            c = TYPE_COLOR.get(types[i], "blue")
            ax.plot([times[i], times[i + 1]], [rcs[i], rcs[i + 1]],
                    color=c, linewidth=LINE_WIDTH * fontscale, linestyle="--", zorder=4)
    
    ax.set_yscale("log")
    ax.set_ylim(Y_MIN, Y_MAX)
    ax.set_xlabel("Time (Hours)", fontsize=13 * fontscale)
    ax.set_ylabel("Coating Resistance (Ω·cm²)", fontsize=12 * fontscale)
    if title:
        tfs = title_fontsize if title_fontsize is not None else 16 * fontscale
        ax.set_title(str(sample_name), fontsize=tfs, fontweight="bold")

    ax.tick_params(axis="both", labelsize=11 * fontscale)

    if times:
        max_t = max(times)
        ax.set_xlim(left=-2)
        major_ticks = np.arange(0, max_t + 25, 24)
        ax.set_xticks(major_ticks)
        ax.set_xticklabels([f"{int(x)}" for x in major_ticks], fontsize=11 * fontscale)

    ax.set_yticks([10 ** p for p in range(4, 16)])
    ax.yaxis.set_major_formatter(ticker.LogFormatterSciNotation())
    ax.grid(True, which="both", linestyle=":", linewidth=0.4, alpha=0.6)

    if show_legend:
        legend_elements = [
            Line2D([0], [0], color=COLOR_I, marker="s", linestyle="--",
                   markersize=4 * fontscale, label=TYPE_LABEL["i"]),
            Line2D([0], [0], color=COLOR_D, marker="s", linestyle="--",
                   markersize=4 * fontscale, label=TYPE_LABEL["d"]),
        ]
        ax.legend(handles=legend_elements, fontsize=6.5 * fontscale, loc="best",
                  framealpha=0.7, edgecolor="grey")

    if standalone:
        fig.tight_layout()
        return fig, ax
    return None, ax


# ── A4 PRINT-READY SPLIT (2 pages) ───────────────────────────────────────────
def save_a4_pages(sample_data, output_dir, n_pages=2, dpi=300):
    """
    Save the combined view as `n_pages` separate figures, each sized exactly
    to an A4 page (portrait), with large, print-legible titles/labels/legend.
    """
    n = len(sample_data)
    per_page = int(np.ceil(n / n_pages))

    # Grid chosen to comfortably fit ~12 subplots per A4 portrait page
    ncols = 3
    nrows = int(np.ceil(per_page / ncols))

    A4_WIDTH_IN  = 8.27
    A4_HEIGHT_IN = 11.69

    PAGE_FONTSCALE = 0.8           # scale for axis ticks/labels/legend markers
    SAMPLE_TITLE_FONTSIZE = 12     # sample name above each subplot (fixed, large)
    LEGEND_FONTSIZE = 12           # legend font size (fixed, large)
    SUPTITLE_FONTSIZE = 20         # Main title above the whole page (fixed, large)

    for page in range(n_pages):
        chunk = sample_data[page * per_page: (page + 1) * per_page]
        if not chunk:
            continue

        fig, axes = plt.subplots(nrows, ncols, figsize=(A4_WIDTH_IN, A4_HEIGHT_IN))
        axes_flat = np.array(axes).flatten() if (nrows * ncols) > 1 else [axes]

        for i, (name, times, rcs, types) in enumerate(chunk):
            plot_single(name, times, rcs, types, ax=axes_flat[i], title=True,
                        fontscale=PAGE_FONTSCALE, show_legend=False,
                        title_fontsize=SAMPLE_TITLE_FONTSIZE)

        for j in range(len(chunk), len(axes_flat)):
            axes_flat[j].set_visible(False)

        legend_elements = [
            Line2D([0], [0], color=COLOR_I, marker="s", linestyle="--",
                   markersize=18, linewidth=4.5, label=TYPE_LABEL["i"]),
            Line2D([0], [0], color=COLOR_D, marker="s", linestyle="--",
                   markersize=18, linewidth=4.5, label=TYPE_LABEL["d"]),
        ]
        fig.legend(handles=legend_elements, loc="upper center",
                   bbox_to_anchor=(0.5, 0.965), ncol=2, fontsize=LEGEND_FONTSIZE,
                   frameon=True, framealpha=0.9, edgecolor="grey",
                   handlelength=3.5, borderpad=0.9)

        fig.suptitle(f"Rc as a function of Time — every sample  (page {page + 1}/{n_pages})",
                     fontsize=SUPTITLE_FONTSIZE, fontweight="bold", y=0.995)

        # Reserve a fixed top margin for suptitle + legend, rest for the grid
        fig.tight_layout(h_pad=3.2, w_pad=1.8, rect=[0, 0, 1, 0.85])

        outpath = os.path.join(output_dir, f"ALL_Rc_graph_A4_page{page + 1}.png")
        # No bbox_inches="tight" here: it would resize the page away from A4.
        fig.savefig(outpath, dpi=dpi)
        plt.close(fig)
        print(f"  Saved {outpath}  (A4 page {page + 1}/{n_pages}, {len(chunk)} samples)")


# ── MAIN ──────────────────────────────────────────────────────────────────────
def main(csv_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(csv_path, sep=";", dtype=str)
    df.columns = [c.strip() for c in df.columns]
    cols = list(df.columns)
    print(f"Loaded {len(df)} samples from: {csv_path}")
    print(f"Output folder:               {os.path.abspath(output_dir)}\n")

    sample_data = []
    for _, row in df.iterrows():
        name = str(row.get("Sample_nb", row.name)).strip()
        times, rcs, types = extract_sample_series(row, cols)
        sample_data.append((name, times, rcs, types))

    # ── 1. Individual plots ───────────────────────────────────────────────────
    for name, times, rcs, types in sample_data:
        fig, _ = plot_single(name, times, rcs, types, title=True, fontscale=1.0)
        safe    = re.sub(r"[^\w\-.]", "_", name)
        outpath = os.path.join(output_dir, f"{safe}_Rc_graph.png")
        fig.savefig(outpath, dpi=DPI_INDIV, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {outpath}")

    # ── 2. Combined figure ────────────────────────────────────────────────────
    n     = len(sample_data)
    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))

    # Big scale factor so text/markers stay legible even when the figure
    # is printed/fit onto an A4 page.
    COMBINED_FONTSCALE = 2.3

    fig_all, axes = plt.subplots(nrows, ncols,
                                 figsize=(ncols * 7.5, nrows * 6.2))
    axes_flat = np.array(axes).flatten() if n > 1 else [axes]

    for i, (name, times, rcs, types) in enumerate(sample_data):
        plot_single(name, times, rcs, types, ax=axes_flat[i], title=True,
                    fontscale=COMBINED_FONTSCALE, show_legend=False)

    for j in range(i + 1, len(axes_flat)):
        axes_flat[j].set_visible(False)

    # Single shared legend for the whole figure, large and readable
    legend_elements = [
        Line2D([0], [0], color=COLOR_I, marker="s", linestyle="--",
               markersize=18, linewidth=4, label=TYPE_LABEL["i"]),
        Line2D([0], [0], color=COLOR_D, marker="s", linestyle="--",
               markersize=18, linewidth=4, label=TYPE_LABEL["d"]),
    ]
    fig_all.legend(handles=legend_elements, loc="upper center",
                    bbox_to_anchor=(0.5, 1.015), ncol=2, fontsize=30,
                    frameon=True, framealpha=0.9, edgecolor="grey",
                    markerscale=1.0, handlelength=3.5, borderpad=1.0)

    fig_all.suptitle("Rc as a function of Time — every sample",
                     fontsize=36, fontweight="bold", y=1.045)
    fig_all.tight_layout(h_pad=5.0, w_pad=3.5, rect=[0, 0, 1, 0.97])
    combined_path = os.path.join(output_dir, "ALL_Rc_graph.png")
    fig_all.savefig(combined_path, dpi=DPI_COMBINED, bbox_inches="tight")
    plt.close(fig_all)
    print(f"\nCombined figure saved: {combined_path}")

    # ── 3. A4 print-ready version, split across 2 pages ───────────────────────
    print("\nGenerating A4 print-ready pages...")
    save_a4_pages(sample_data, output_dir, n_pages=2)

    print("Done.")


if __name__ == "__main__":
    # ── EDIT THESE TWO PATHS ────────────────────────────────────────────────
    CSV_PATH   = "EIS_metal_concatenated_data.csv"   # path to the input CSV file
    OUTPUT_DIR = "../graphes/graphs_Rc_metal"        # output folder for the plots
    # ─────────────────────────────────────────────────────────────────────────

    if not os.path.isfile(CSV_PATH):
        print(f"Error: file not found -> {CSV_PATH}")
        sys.exit(1)

    main(CSV_PATH, OUTPUT_DIR)