import argparse
import copy
import csv
import random
from pathlib import Path
from xml.parsers.expat import model

import numpy as np
import torch
import torch.nn.functional as F

from src.dataset import get_dataloaders
from src.models import RISMLP


DATA_PATH = "data/deepmimo_ris_pilot.npz"
RESULTS_DIR = Path("results")
MAX_EPOCHS = 200
PATIENCE = 20


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def calculate_loss(logits, labels, powers, loss_type,
                   lambda_ce=0.9, temperature=0.05, beta=0.8):

    # Standard cross-entropy
    ce = F.cross_entropy(logits, labels)

    # Model probabilities over the 64 RIS configurations
    probabilities = F.softmax(logits, dim=1)

    # Expected normalized received power
    expected_power = (probabilities * powers).sum(dim=1)

    power_loss = (1.0 - expected_power).mean()

    if loss_type == "ce":
        return ce

    if loss_type == "power":
        return power_loss

    if loss_type == "hybrid":
        return lambda_ce * ce + (1.0 - lambda_ce) * power_loss

    if loss_type in ["zecchin", "zecchin_l1"]:

        # Choose normalization method
        if loss_type == "zecchin":

            # L2: Euclidean normalization
            power_targets = F.normalize(
                powers,
                p=2,
                dim=1
            )

        else:

            # L1: Normalize power values to sum to one
            power_targets = F.normalize(
                powers,
                p=1,
                dim=1
            )

        # Cross-entropy using power-informed targets
        log_probabilities = F.log_softmax(
            logits,
            dim=1
        )

        power_label_loss = -(
            power_targets * log_probabilities
        ).sum(dim=1).mean()

        # Combine hard-label and soft-label objectives
        return (
            (1.0 - beta) * ce
            + beta * power_label_loss
        )

    if loss_type == "soft":

        # Convert physical power values into target probabilities
        targets = F.softmax(powers / temperature, dim=1)

        log_probabilities = F.log_softmax(logits, dim=1)

        return -(targets * log_probabilities).sum(dim=1).mean()

    raise ValueError(f"Unknown loss: {loss_type}")


def evaluate(model, loader, args, device):

    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_power = 0.0
    total_samples = 0

    with torch.no_grad():
        for X, y, powers in loader:

            X = X.to(device)
            y = y.to(device)
            powers = powers.to(device)

            logits = model(X)

            loss = calculate_loss(
                logits,
                y,
                powers,
                args.loss,
                args.lambda_ce,
                args.temperature,
                args.beta
            )

            predictions = logits.argmax(dim=1)

            selected_power = powers.gather(
                1, predictions.unsqueeze(1)
            ).squeeze(1)

            n = X.size(0)

            total_loss += loss.item() * n
            total_correct += (predictions == y).sum().item()
            total_power += selected_power.sum().item()
            total_samples += n

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "power": total_power / total_samples
    }


def train(args):

    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    train_loader, val_loader, _ = get_dataloaders(
        args.dataset,
        batch_size=args.batch_size
    )

    model = RISMLP().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr
    )

    best_val_loss = float("inf")
    best_val_power = float("-inf")

    best_state = None
    best_epoch = 0
    patience_counter = 0

    history = []

    print(f"Device: {device}")
    print(f"Loss: {args.loss}")
    print(f"Seed: {args.seed}")

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()

        for X, y, powers in train_loader:

            X = X.to(device)
            y = y.to(device)
            powers = powers.to(device)

            optimizer.zero_grad()

            logits = model(X)

            loss = calculate_loss(
                logits,
                y,
                powers,
                args.loss,
                args.lambda_ce,
                args.temperature,
                args.beta
            )

            loss.backward()
            optimizer.step()

        train_metrics = evaluate(
            model, train_loader, args, device
        )

        val_metrics = evaluate(
            model, val_loader, args, device
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_power": train_metrics["power"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_power": val_metrics["power"]
        })
        
        if args.controlled:
            # Select checkpoint using validation received power
            improved = val_metrics["power"] > best_val_power
        else:
            # Select checkpoint using validation loss
            improved = val_metrics["loss"] < best_val_loss

        if improved:
            best_val_loss = val_metrics["loss"]
            best_val_power = val_metrics["power"]

            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch

            patience_counter = 0
        else:
            patience_counter += 1

        # Print progress independently of checkpoint improvement
        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:3d} | "
                f"Train Acc: {train_metrics['accuracy']:.4f} | "
                f"Val Acc: {val_metrics['accuracy']:.4f} | "
                f"Val Power: {val_metrics['power']:.4f}"
            )

        # Early stopping only for non-controlled experiments
        if not args.controlled and patience_counter >= PATIENCE:
            print(f"Early stopping: epoch {epoch}")
            break

    # Restore the best checkpoint according to the selected criterion
    model.load_state_dict(best_state)

    final_val = evaluate(
        model, val_loader, args, device
    )

    # Unique name for every experimental configuration
    name = (
        f"{args.loss}"
        f"_lambda{args.lambda_ce:.2f}"
        f"_temp{args.temperature:.3f}"
        f"_beta{args.beta:.2f}"
        f"_seed{args.seed}"
    )
    
    if args.controlled:
        name += "_controlled"

    experiment_dir = (
    RESULTS_DIR / args.experiment_tag
    if args.experiment_tag
    else RESULTS_DIR
    )   

    model_dir = experiment_dir / "models"
    history_dir = experiment_dir / "history"

    model_dir.mkdir(parents=True, exist_ok=True)
    history_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        model.state_dict(),
        model_dir / f"{name}.pt"
    )

    # Save epoch-by-epoch history
    history_path = history_dir / f"{name}.csv"

    with open(history_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(history[0].keys())
        )
        writer.writeheader()
        writer.writerows(history)

    # Append summary of this run
    summary_path = experiment_dir / "experiment_summary.csv"

    summary = {
        "name": name,
        "dataset": args.dataset,
        "experiment_tag": args.experiment_tag,
        "loss": args.loss,
        "lambda_ce": args.lambda_ce,
        "temperature": args.temperature,
        "beta": args.beta,
        "controlled": args.controlled,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "val_accuracy": final_val["accuracy"],
        "val_power": final_val["power"],
        "val_regret": 1.0 - final_val["power"]
    }

    write_header = not summary_path.exists()

    with open(summary_path, "a", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(summary.keys())
        )

        if write_header:
            writer.writeheader()

        writer.writerow(summary)

    print("\nBest checkpoint:")
    print(f"Epoch: {best_epoch}")
    print(f"Validation accuracy: {final_val['accuracy']:.2%}")
    print(f"Validation power: {final_val['power']:.2%}")
    print(f"Validation regret: {1-final_val['power']:.2%}")
    print(f"Saved: {name}.pt")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--loss",
        choices=["ce", "power", "hybrid", "soft", "zecchin", "zecchin_l1"],
        required=True
    )

    parser.add_argument(
        "--seed", type=int, default=42
    )

    parser.add_argument(
        "--lambda-ce", type=float, default=0.9
    )

    parser.add_argument(
        "--temperature", type=float, default=0.05
    )

    parser.add_argument(
        "--lr", type=float, default=0.001
    )

    parser.add_argument(
        "--batch-size", type=int, default=32
    )
    
    parser.add_argument(
        "--beta",
        type=float,
        default=0.8
    )
    
    parser.add_argument(
    "--controlled",
    action="store_true",
    help="Run all 200 epochs and select by validation power"
    )
    
    parser.add_argument(
    "--dataset",
    type=str,
    default=DATA_PATH,
    help="Path to the DeepMIMO dataset"
    )

    parser.add_argument(
        "--experiment-tag",
        type=str,
        default="",
        help="Experiment identifier, e.g. 4x16 or 8x8"
    )

    args = parser.parse_args()

    if not 0 <= args.lambda_ce <= 1:
        parser.error("--lambda-ce must be between 0 and 1")

    if args.temperature <= 0:
        parser.error("--temperature must be positive")

    if not 0 <= args.beta <= 1:
        parser.error("--beta must be between 0 and 1")

    train(args)


if __name__ == "__main__":
    main()