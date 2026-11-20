import subprocess
import sys

SEEDS = [42, 123, 456, 789, 2026]

BETAS = [0.0, 0.2, 0.4, 0.6, 1.0]


def main():

    total = len(SEEDS) * len(BETAS)
    current = 0

    for beta in BETAS:

        for seed in SEEDS:

            current += 1

            command = [
                sys.executable,
                "-m",
                "src.train",
                "--loss",
                "zecchin_l1",
                "--beta",
                str(beta),
                "--seed",
                str(seed)
            ]

            print(
                f"\nExperiment {current}/{total} | "
                f"Beta: {beta} | Seed: {seed}",
                flush=True
            )

            subprocess.run(
                command,
                check=True
            )

    print("\nBeta ablation completed.")


if __name__ == "__main__":
    main()