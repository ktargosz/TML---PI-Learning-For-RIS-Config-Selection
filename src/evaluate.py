import torch
import numpy as np

from src.dataset import get_dataloaders
from src.models import RISMLP


DATA_PATH = "data/deepmimo_ris_pilot.npz"
MODEL_PATH = "results/models/baseline_hybrid.pt"


def evaluate_model(model, loader, device):

    model.eval()

    all_predictions = []
    all_labels = []
    all_received_power = []

    with torch.no_grad():

        for X, y, powers in loader:

            X = X.to(device)
            y = y.to(device)
            powers = powers.to(device)

            outputs = model(X)

            predictions = outputs.argmax(dim=1)

            # Power achieved by each predicted configuration
            received_power = powers.gather(
                1,
                predictions.unsqueeze(1)
            ).squeeze(1)

            all_predictions.append(predictions.cpu())
            all_labels.append(y.cpu())
            all_received_power.append(received_power.cpu())

    predictions = torch.cat(all_predictions)
    labels = torch.cat(all_labels)
    received_power = torch.cat(all_received_power)

    accuracy = (predictions == labels).float().mean().item()

    mean_power = received_power.mean().item()

    mean_regret = (1.0 - received_power).mean().item()

    incorrect = predictions != labels

    if incorrect.any():
        wrong_prediction_power = (
            received_power[incorrect].mean().item()
        )
    else:
        wrong_prediction_power = float("nan")

    return {
        "accuracy": accuracy,
        "mean_power": mean_power,
        "mean_regret": mean_regret,
        "wrong_prediction_power": wrong_prediction_power
    }


def main():
    print("Evaluating model:", MODEL_PATH)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    _, val_loader, test_loader = get_dataloaders(
        DATA_PATH,
        batch_size=32
    )

    model = RISMLP().to(device)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=device,
            weights_only=True
        )
    )

    for split_name, loader in [
        ("Validation", val_loader),
        ("Test", test_loader)
    ]:

        results = evaluate_model(model, loader, device)

        print(f"\n{split_name} Results")
        print("-" * 40)

        print(
            f"Classification Accuracy: "
            f"{results['accuracy']:.2%}"
        )

        print(
            f"Mean Normalized Power: "
            f"{results['mean_power']:.2%}"
        )

        print(
            f"Mean Normalized Regret: "
            f"{results['mean_regret']:.2%}"
        )

        print(
            f"Mean Power When Incorrect: "
            f"{results['wrong_prediction_power']:.2%}"
        )


if __name__ == "__main__":
    main()