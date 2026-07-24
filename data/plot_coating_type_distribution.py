"""
Plots a bar chart of the number of samples belonging to three
categories: IIII (coating intact throughout), DDDD (coating
defective throughout), and Other (all intermediate cases:
IIID, IIDD, IDDD).

Uses the same data loading / cleaning as the validation pipeline
(STEP A) and the same sequence logic as build_nb_I_target().
"""

import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

# ------------------------------------------------------------------
# CONFIGURATION — edit as needed
# ------------------------------------------------------------------
INPUT_CSV_PATH = "../data/EIS_metal_concatenated_data.csv"   # path to the raw CSV
RAW_TYPE_COLS = ["Type_t24_0", "Type_t48_0", "Type_t72_0", "Type_t96"]
OUTPUT_PATH = "../graphes/coating_type_distribution.png"

# ------------------------------------------------------------------
# STEP A — Loading and cleaning (identical to the pipeline)
# ------------------------------------------------------------------
data = pd.read_csv(INPUT_CSV_PATH, sep=";", header=0)

for col in data.columns:
    if col == "Sample_nb" or "Type" in col:
        continue
    if data[col].dtype in ["object", "string"]:
        data[col] = pd.to_numeric(
            data[col].astype(str).str.replace(",", "."), errors="coerce"
        )

# ------------------------------------------------------------------
# Building the Type sequence (e.g. "IIII", "IIDD", "DDDD", ...)
# ------------------------------------------------------------------
type_matrix = data[RAW_TYPE_COLS].astype(str).apply(lambda s: s.str.strip().str.upper())
seq_str = type_matrix.apply(lambda row: "".join(row.values), axis=1)

# ------------------------------------------------------------------
# Classification into 3 categories: IIII / DDDD / Other
# ------------------------------------------------------------------
def categorize(seq):
    if seq == "IIII":
        return "IIII"
    elif seq == "DDDD":
        return "DDDD"
    else:
        return "Other"

categories = seq_str.apply(categorize)
counts = categories.value_counts().reindex(["IIII", "DDDD", "Other"], fill_value=0)

print("Sample distribution by category:")
print(counts)

# ------------------------------------------------------------------
# Plotting the bar chart
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 5))
colors = ["#7A6AC9", "#2E726D", "#8C8C8C"]
bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="black")

for bar, value in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
             str(value), ha="center", va="bottom", fontsize=11)

ax.set_ylabel("Number of samples")
ax.set_title("Sample distribution by coating type category")
ax.set_ylim(0, counts.values.max() + 2)

plt.tight_layout()
plt.savefig(OUTPUT_PATH, dpi=300)
print(f"\nPlot saved to: {Path(OUTPUT_PATH).resolve()}")