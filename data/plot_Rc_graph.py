"""
Plot Rc (Coating Resistance) vs Time for each sample in the EIS dataset.
- Individual PNG per sample (named by Sample_nb)
- One combined figure with all samples

Usage:
    python plot_Rc.py                                  → prompts for CSV and output folder
    python plot_Rc.py data.csv                         → prompts for output folder
    python plot_Rc.py data.csv ./my_output_folder      → fully non-interactive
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
DPI_COMBINED = 200
MARKER_SIZE  = 5
LINE_WIDTH   = 1.2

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


def plot_single(sample_name, times, rcs, types, ax=None, title=True, fontscale=1.0):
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
                    color=c, linewidth=LINE_WIDTH, linestyle="--", zorder=4)
    
    ax.set_yscale("log")
    ax.set_xlabel("Time (Hours)", fontsize=9 * fontscale)
    ax.set_ylabel("Coating Resistance (Ω·cm²)", fontsize=8 * fontscale)
    if title:
        ax.set_title(str(sample_name), fontsize=9 * fontscale, fontweight="bold")

    ax.tick_params(axis="both", labelsize=7 * fontscale)

    if times:
        max_t = max(times)
        ax.set_xlim(left=-2)
        major_ticks = np.arange(0, max_t + 25, 24)
        ax.set_xticks(major_ticks)
        ax.set_xticklabels([f"{int(x)}" for x in major_ticks], fontsize=7 * fontscale)

    ax.yaxis.set_major_formatter(ticker.LogFormatterSciNotation())
    ax.grid(True, which="both", linestyle=":", linewidth=0.4, alpha=0.6)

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

    fig_all, axes = plt.subplots(nrows, ncols,
                                 figsize=(ncols * 5.5, nrows * 4.2))
    axes_flat = np.array(axes).flatten() if n > 1 else [axes]

    for i, (name, times, rcs, types) in enumerate(sample_data):
        plot_single(name, times, rcs, types, ax=axes_flat[i], title=True, fontscale=1.0)

    for j in range(i + 1, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig_all.suptitle("Rc vs Time — tous les échantillons",
                     fontsize=16, fontweight="bold", y=1.005)
    fig_all.tight_layout(h_pad=3.5, w_pad=2.5)
    combined_path = os.path.join(output_dir, "ALL_Rc_graph.png")
    fig_all.savefig(combined_path, dpi=DPI_COMBINED, bbox_inches="tight")
    plt.close(fig_all)
    print(f"\nCombined figure saved: {combined_path}")
    print("Done.")


if __name__ == "__main__":
    # ── À MODIFIER ────────────────────────────────────────────────────────────
    CSV_PATH   = "EIS_metal_concatenated_data.csv"   # chemin vers le fichier CSV
    OUTPUT_DIR = "../graphes/graphs_Rc"                              # dossier de sortie
    # ─────────────────────────────────────────────────────────────────────────

    if not os.path.isfile(CSV_PATH):
        print(f"Erreur : fichier introuvable → {CSV_PATH}")
        sys.exit(1)

    main(CSV_PATH, OUTPUT_DIR)