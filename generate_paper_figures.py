# Generate reproducible figures and tables for the TML final paper

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUTPUT = ROOT / "paper_assets"
FIGURES = OUTPUT / "figures"
TABLES = OUTPUT / "tables"

for folder in (FIGURES, TABLES):
    folder.mkdir(parents=True, exist_ok=True)

GEOMETRIES = ["8x8", "4x16"]
LOSSES = ["ce", "zecchin_l1"]
SEEDS = [42, 123, 456, 789, 2026]
LABELS = {
    "ce": "Hard-label CE",
    "zecchin_l1": "Power-informed soft CE",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_figure(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {name}")


def load_results():
    test = pd.read_csv(RESULTS / "planar_test_results.csv")
    validation_frames = []

    for geometry in GEOMETRIES:
        path = RESULTS / geometry / "experiment_summary.csv"
        frame = pd.read_csv(path)
        frame["geometry"] = geometry
        validation_frames.append(frame)

    validation = pd.concat(validation_frames, ignore_index=True)

    # Keep latest entry for a repeated run, if any.
    validation = validation.drop_duplicates(
        subset=["geometry", "loss", "seed"], keep="last"
    )
    test = test.drop_duplicates(
        subset=["geometry", "loss", "seed"], keep="last"
    )

    for name, frame in [("validation", validation), ("test", test)]:
        for geometry in GEOMETRIES:
            for loss in LOSSES:
                subset = frame[
                    (frame["geometry"] == geometry)
                    & (frame["loss"] == loss)
                ]
                actual = sorted(subset["seed"].astype(int).tolist())
                if actual != sorted(SEEDS):
                    raise ValueError(
                        f"{name}: incomplete runs for {geometry}/{loss}: "
                        f"{actual}"
                    )

    return validation, test


def summary_table(df, split):
    rows = []

    for geometry in GEOMETRIES:
        for loss in LOSSES:
            subset = df[
                (df["geometry"] == geometry)
                & (df["loss"] == loss)
            ]

            acc_col = "val_accuracy" if split == "validation" \
                else "test_accuracy"
            power_col = "val_power" if split == "validation" \
                else "test_power"

            rows.append({
                "Geometry": geometry.replace("x", "×"),
                "Objective": LABELS[loss],
                "Accuracy mean": 100 * subset[acc_col].mean(),
                "Accuracy std": 100 * subset[acc_col].std(ddof=1),
                "Power mean": 100 * subset[power_col].mean(),
                "Power std": 100 * subset[power_col].std(ddof=1),
            })

    return pd.DataFrame(rows)


def write_table(frame, name):
    frame.to_csv(TABLES / f"{name}.csv", index=False)

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{"
        + ("Validation" if name == "validation_results" else "Held-out test")
        + r" performance across five seeds.}",
        r"\label{tab:" + name + "}",
        r"\small",
        r"\begin{tabular}{llcc}",
        r"\hline",
        r"RIS & Objective & Accuracy (\%) & Power (\%) \\",
        r"\hline",
    ]

    for _, row in frame.iterrows():
        acc = f"{row['Accuracy mean']:.2f} $\\pm$ {row['Accuracy std']:.2f}"
        power = f"{row['Power mean']:.2f} $\\pm$ {row['Power std']:.2f}"

        objective = (
            "Hard CE"
            if row["Objective"] == LABELS["ce"]
            else "Soft CE"
        )

        lines.append(
            f"{row['Geometry']} & {objective} & {acc} & {power} "
            + r"\\"
        )

    lines += [
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
    ]

    (TABLES / f"{name}.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"Saved table: {name}")


def plot_power_comparison(test):
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    x = np.arange(len(GEOMETRIES))
    width = 0.34

    for i, loss in enumerate(LOSSES):
        means, stds = [], []

        for geometry in GEOMETRIES:
            subset = test[
                (test["geometry"] == geometry)
                & (test["loss"] == loss)
            ]["test_power"]

            means.append(100 * subset.mean())
            stds.append(100 * subset.std(ddof=1))

        offset = (i - 0.5) * width

        bars = ax.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            capsize=3,
            label=LABELS[loss],
            hatch="" if i == 0 else "//",
            edgecolor="black",
            linewidth=0.6,
            zorder=3,
        )

        for bar, value in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.18,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(["8×8 RIS", "4×16 RIS"])
    ax.set_ylabel("Normalized received power (%)")
    ax.set_ylim(96, 100.2)
    ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.legend(loc="upper right", frameon=False)

    fig.tight_layout()
    save_figure(fig, "test_power_comparison")


def plot_training_curves():
    fig, ax = plt.subplots(figsize=(5.5, 3.4))

    for loss in LOSSES:
        paths = []

        for seed in SEEDS:
            beta = 0.8 if loss == "ce" else 1.0
            name = (
                f"{loss}_lambda0.90_temp0.050"
                f"_beta{beta:.2f}_seed{seed}_controlled.csv"
            )
            path = RESULTS / "8x8" / "history" / name
            if not path.exists():
                raise FileNotFoundError(path)
            paths.append(path)

        curves = [pd.read_csv(path) for path in paths]
        epochs = curves[0]["epoch"].to_numpy()

        values = np.stack([
            curve["val_power"].to_numpy()
            for curve in curves
        ])

        mean = 100 * values.mean(axis=0)
        std = 100 * values.std(axis=0, ddof=1)

        line, = ax.plot(
            epochs, mean, linewidth=1.6, label=LABELS[loss]
        )
        ax.fill_between(
            epochs,
            mean - std,
            mean + std,
            alpha=0.15,
            color=line.get_color(),
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation normalized power (%)")
    ax.set_xlim(1, 200)
    ax.set_ylim(85, 100)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    fig.tight_layout()
    save_figure(fig, "training_curves")


def plot_ris_system():
    fig, ax = plt.subplots(figsize=(7.0, 2.8))

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")

    # Source
    ax.plot(1.1, 1.3, marker="o", markersize=9)
    ax.plot([1.1, 1.1], [0.5, 1.2], linewidth=1.5)
    ax.text(1.1, 0.15, "Source", ha="center")

    # Receiver
    ax.plot(8.9, 1.3, marker="o", markersize=9)
    ax.plot([8.9, 8.9], [0.5, 1.2], linewidth=1.5)
    ax.text(8.9, 0.15, "Receiver", ha="center")

    # 8x8 RIS
    left, bottom = 4.35, 2.0
    size = 1.3
    cell = size / 8

    for row in range(8):
        for col in range(8):
            ax.add_patch(Rectangle(
                (left + col * cell, bottom + row * cell),
                cell, cell, facecolor="none",
                edgecolor="black", linewidth=0.45
            ))

    ax.text(5.0, 3.55, "8×8 planar RIS", ha="center")
    ax.text(5.0, 1.65, "64 reflecting elements", ha="center", fontsize=9)

    # Cascaded propagation paths
    arrow1 = FancyArrowPatch(
        (1.3, 1.5), (4.3, 2.55),
        arrowstyle="-|>", mutation_scale=13,
        linewidth=1.5, linestyle="--"
    )
    arrow2 = FancyArrowPatch(
        (5.7, 2.55), (8.7, 1.5),
        arrowstyle="-|>", mutation_scale=13,
        linewidth=1.5, linestyle="--"
    )
    ax.add_patch(arrow1)
    ax.add_patch(arrow2)

    ax.text(2.7, 2.45, "Source–RIS channel", ha="center", fontsize=9)
    ax.text(7.3, 2.45, "RIS–receiver channel", ha="center", fontsize=9)

    fig.tight_layout()
    save_figure(fig, "ris_system")


def main():
    validation, test = load_results()

    val_table = summary_table(validation, "validation")
    test_table = summary_table(test, "test")

    write_table(val_table, "validation_results")
    write_table(test_table, "test_results")

    plot_ris_system()
    plot_power_comparison(test)
    plot_training_curves()

    print("\nGenerated assets in:", OUTPUT)
    print("\nHeld-out test results:")
    print(test_table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
