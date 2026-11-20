from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


HISTORY_DIR = Path("results/history")
FIGURE_DIR = Path("results/figures")

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 456, 789, 2026]


EXPERIMENTS = {
    "Cross-entropy": {
        "prefix": "ce",
        "beta": 0.8,
        "color": "#2563eb"
    },
    "Power-informed soft labels": {
        "prefix": "zecchin_l1",
        "beta": 1.0,
        "color": "#dc2626"
    }
}


def load_experiment(prefix, beta):

    histories = []

    for seed in SEEDS:

        filename = (
            f"{prefix}"
            f"_lambda0.90"
            f"_temp0.050"
            f"_beta{beta:.2f}"
            f"_seed{seed}"
            f"_controlled.csv"
        )

        path = HISTORY_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Missing experiment history: {path}"
            )

        df = pd.read_csv(path)

        histories.append(df)

    return histories


def plot_metric(ax, metric, ylabel):

    for name, config in EXPERIMENTS.items():

        histories = load_experiment(
            config["prefix"],
            config["beta"]
        )

        epochs = histories[0]["epoch"].to_numpy()

        values = np.array([
            df[metric].to_numpy()
            for df in histories
        ])

        # Mean across five random seeds
        mean = values.mean(axis=0)

        # Sample standard deviation
        std = values.std(axis=0, ddof=1)

        color = config["color"]

        ax.plot(
            epochs,
            mean * 100,
            label=name,
            color=color,
            linewidth=2.2
        )

        ax.fill_between(
            epochs,
            (mean - std) * 100,
            (mean + std) * 100,
            color=color,
            alpha=0.15
        )

    ax.set_xlabel("Training epoch")
    ax.set_ylabel(ylabel)

    ax.set_xlim(1, 200)

    ax.grid(
        True,
        linestyle="--",
        alpha=0.3
    )

    ax.legend()


def main():

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150
    })

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 4.5)
    )

    plot_metric(
        axes[0],
        "val_accuracy",
        "Validation accuracy (%)"
    )

    plot_metric(
        axes[1],
        "val_power",
        "Normalized received power (%)"
    )

    axes[0].set_title(
        "(a) Configuration selection accuracy"
    )

    axes[1].set_title(
        "(b) Communication performance"
    )

    plt.tight_layout()

    png_path = FIGURE_DIR / "controlled_learning_curves.png"
    pdf_path = FIGURE_DIR / "controlled_learning_curves.pdf"

    plt.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.savefig(
        pdf_path,
        bbox_inches="tight"
    )

    plt.show()

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


if __name__ == "__main__":
    main()