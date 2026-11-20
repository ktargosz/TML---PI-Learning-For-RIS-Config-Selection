from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


RESULTS_PATH = Path("results/experiment_summary.csv")
FIGURE_DIR = Path("results/figures")

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

BETAS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
SEEDS = [42, 123, 456, 789, 2026]


def load_results():

    df = pd.read_csv(RESULTS_PATH)

    # Select only our L1-normalized beta experiments
    df = df[df["loss"] == "zecchin_l1"].copy()

    # Exclude controlled experiments
    df = df[
        ~df["name"].str.contains("_controlled", na=False)
    ]

    # Extract beta from the experiment filename
    df["beta"] = df["name"].str.extract(
        r"_beta([0-9.]+)_seed"
    ).astype(float)

    # Keep only the intended beta values and seeds
    df = df[
        df["beta"].round(2).isin(BETAS)
        & df["seed"].isin(SEEDS)
    ]

    # Avoid double-counting repeated runs
    df = df.drop_duplicates(
        subset=["beta", "seed"],
        keep="last"
    )

    counts = df.groupby("beta")["seed"].nunique()

    for beta in BETAS:
        if counts.get(beta, 0) != len(SEEDS):
            raise ValueError(
                f"Expected 5 seeds for beta={beta}, "
                f"found {counts.get(beta, 0)}"
            )

    return df


def main():

    df = load_results()

    summary = df.groupby("beta").agg(
        accuracy_mean=("val_accuracy", "mean"),
        accuracy_std=("val_accuracy", "std"),
        power_mean=("val_power", "mean"),
        power_std=("val_power", "std")
    ).reindex(BETAS)

    print("\nBeta ablation summary:")
    print(summary.to_string())

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150
    })

    fig, axes = plt.subplots(
        1, 2, figsize=(11, 4.2)
    )

    beta = summary.index.to_numpy()

    # Accuracy plot
    axes[0].errorbar(
        beta,
        summary["accuracy_mean"] * 100,
        yerr=summary["accuracy_std"] * 100,
        marker="o",
        markersize=6,
        linewidth=2,
        capsize=4,
        color="#2563eb"
    )

    axes[0].set_xlabel("Soft-label mixing coefficient β")
    axes[0].set_ylabel("Validation accuracy (%)")
    axes[0].set_title("(a) Configuration selection accuracy")

    # Received-power plot
    axes[1].errorbar(
        beta,
        summary["power_mean"] * 100,
        yerr=summary["power_std"] * 100,
        marker="o",
        markersize=6,
        linewidth=2,
        capsize=4,
        color="#dc2626"
    )

    axes[1].set_xlabel("Soft-label mixing coefficient β")
    axes[1].set_ylabel("Normalized received power (%)")
    axes[1].set_title("(b) Communication performance")

    for ax in axes:
        ax.set_xticks(BETAS)
        ax.set_xlim(-0.05, 1.05)
        ax.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()

    png_path = FIGURE_DIR / "beta_ablation.png"
    pdf_path = FIGURE_DIR / "beta_ablation.pdf"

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

    print(f"\nSaved: {png_path}")
    print(f"Saved: {pdf_path}")


if __name__ == "__main__":
    main()