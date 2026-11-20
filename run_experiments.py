import subprocess
import sys

SEEDS = [42, 123, 456, 789, 2026]

EXPERIMENTS = [
    ["--loss", "ce"],

    ["--loss", "power"],

    [
        "--loss", "hybrid",
        "--lambda-ce", "0.5"
    ],

    [
        "--loss", "soft",
        "--temperature", "0.05"
    ],
]


def main():

    total_runs = len(SEEDS) * len(EXPERIMENTS)
    current_run = 0

    for experiment in EXPERIMENTS:

        for seed in SEEDS:

            current_run += 1

            command = [
                sys.executable,
                "-m",
                "src.train",
                *experiment,
                "--seed",
                str(seed)
            ]

            print(
                f"\nRunning experiment "
                f"{current_run}/{total_runs}"
            )

            print("Command:", " ".join(command))

            subprocess.run(
                command,
                check=True
            )

    print("\nAll experiments completed.")


if __name__ == "__main__":
    main()