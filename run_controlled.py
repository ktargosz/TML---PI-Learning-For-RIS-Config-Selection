import subprocess
import sys


SEEDS = [42, 123, 456, 789, 2026]

EXPERIMENTS = [
    ["--loss", "ce"],

    [
        "--loss", "zecchin_l1",
        "--beta", "1.0"
    ]
]


def main():

    total = len(SEEDS) * len(EXPERIMENTS)
    current = 0

    for experiment in EXPERIMENTS:

        for seed in SEEDS:

            current += 1

            command = [
                sys.executable,
                "-m",
                "src.train",
                *experiment,
                "--seed",
                str(seed),
                "--controlled"
            ]

            print(
                f"\nControlled experiment "
                f"{current}/{total}",
                flush=True
            )

            subprocess.run(command, check=True)

    print("\nControlled experiments completed.")


if __name__ == "__main__":
    main()