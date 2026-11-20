import torch
from src.losses import PowerAwareLoss

criterion = PowerAwareLoss()

# Artificial example with four configurations
logits = torch.tensor(
    [[2.0, 1.0, 0.0, -1.0]],
    requires_grad=True
)

powers = torch.tensor(
    [[1.0, 0.9, 0.2, 0.1]]
)

loss = criterion(logits, powers)

print("Power-aware loss:", loss.item())

loss.backward()

print("Gradients:", logits.grad)