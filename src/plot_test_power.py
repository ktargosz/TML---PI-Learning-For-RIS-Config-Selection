from pathlib import Path
import csv
import re

import numpy as np
import matplotlib.pyplot as plt


# Project directories
ROOT = Path(__file__).resolve().parents[1]

table_path = ROOT / "paper_assets" / "tables" / "test_results.csv"
output_dir = ROOT / "paper_assets" / "figures"

output_dir.mkdir(parents=True, exist_ok=True)


# Load actual experimental results
results = {}

with open(table_path, encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:

        # Extract dimensions regardless of character encoding
        dimensions = re.findall(r"\d+", row["Geometry"])
        geometry = "x".join(dimensions)

        objective = row["Objective"].strip()

        mean = float(row["Power mean"])
        std = float(row["Power std"])

        results[(geometry, objective)] = (mean, std)


# Geometry order
geometries = ["8x8", "4x16"]
x = np.arange(len(geometries))


# Match Figure 2 styling
ink = "#142e43"
blue = "#165997"
orange = "#bb4907"

plt.rcParams.update({
    "font.size": 8.5,
    "text.color": ink,
    "xtick.color": ink,
    "ytick.color": ink,
    "axes.edgecolor": "#93a5b3",
    "pdf.fonttype": 42
})


# Create figure
fig, ax = plt.subplots(figsize=(4.5, 3.0))

methods = [
    ("Hard-label CE", blue),
    ("Power-informed soft CE", orange)
]


# Grouped bar chart
width = 0.32

for i, (objective, color) in enumerate(methods):

    means = np.array([
        results[(g, objective)][0]
        for g in geometries
    ])

    stds = np.array([
        results[(g, objective)][1]
        for g in geometries
    ])

    print(f"\n{objective}")

    for geometry, mean, std in zip(geometries, means, stds):
        print(f"{geometry}: {mean:.2f}% +/- {std:.2f}%")

    offset = (i - 0.5) * width

    bars = ax.bar(
        x + offset,
        means,
        width=width,
        color=color,
        label=objective,
        yerr=stds,
        capsize=4,
        error_kw={
            "elinewidth": 1,
            "capthick": 1,
            "ecolor": ink
        }
    )

    # Display mean values inside bars
    for bar, mean in zip(bars, means):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            mean - 1.5,
            f"{mean:.2f}%",
            ha="center",
            va="center",
            color="white",
            fontsize=8.5,
            fontweight="bold"
        )


# Title
ax.set_title(
    "Normalized test power (%)",
    loc="left",
    fontweight="bold",
    fontsize=11,
    pad=32
)


# Axes
ax.set_xticks(x)
ax.set_xticklabels(["8×8", "4×16"])
ax.set_xlabel("RIS geometry", color=ink)

ax.set_ylim(85, 100.2)
ax.set_yticks([85, 88, 91, 94, 97, 100])


# Grid
ax.grid(
    axis="y",
    color="#d9e1e7",
    linewidth=0.6
)

ax.set_axisbelow(True)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.tick_params(length=0, pad=4)


# Legend
ax.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.01),
    ncol=2,
    frameon=False,
    fontsize=8.5
)


fig.tight_layout()


# Export PNG
fig.savefig(
    output_dir / "test_power_comparison.png",
    dpi=400,
    bbox_inches="tight"
)


# Export vector PDF
fig.savefig(
    output_dir / "test_power_comparison.pdf",
    bbox_inches="tight"
)


print(f"\nSaved figures to: {output_dir}")

plt.show()