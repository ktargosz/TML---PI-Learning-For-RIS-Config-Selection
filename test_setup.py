from src.dataset import get_dataloaders
from src.models import RISMLP

import torch

DATA_PATH = "data/deepmimo_ris_pilot.npz"

train_loader, val_loader, test_loader = get_dataloaders(
    DATA_PATH,
    batch_size=32
)

model = RISMLP()

X, y, powers = next(iter(train_loader))

outputs = model(X)

print("Input shape:", X.shape)
print("Label shape:", y.shape)
print("Power shape:", powers.shape)
print("Model output shape:", outputs.shape)

print("\nModel parameters:")
print(sum(p.numel() for p in model.parameters()))

print("\nSample prediction:", outputs.argmax(dim=1)[0].item())
print("Actual optimal configuration:", y[0].item())