import torch

from src.dataset import get_dataloaders
from src.models import RISMLP


DATA_PATH = "data/deepmimo_ris_pilot.npz"


def load_model(path):
    model = RISMLP()

    model.load_state_dict(
        torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()
    return model


ce_model = load_model(
    "results/models/baseline_ce.pt"
)

hybrid_model = load_model(
    "results/models/baseline_hybrid.pt"
)

_, val_loader, test_loader = get_dataloaders(
    DATA_PATH,
    batch_size=32
)


def compare_predictions(loader, split_name):

    total = 0
    disagreements = 0

    with torch.no_grad():

        for X, y, powers in loader:

            ce_predictions = ce_model(X).argmax(dim=1)
            hybrid_predictions = hybrid_model(X).argmax(dim=1)

            disagreements += (
                ce_predictions != hybrid_predictions
            ).sum().item()

            total += len(y)

    print(f"\n{split_name}")
    print(f"Total samples: {total}")
    print(f"Different predictions: {disagreements}")
    print(f"Disagreement rate: {disagreements / total:.2%}")


compare_predictions(val_loader, "Validation")
compare_predictions(test_loader, "Test")