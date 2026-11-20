import torch
import torch.nn as nn
import torch.nn.functional as F


class PowerAwareLoss(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, logits, powers):

        # Convert output scores into probabilities
        probabilities = F.softmax(logits, dim=1)

        # Expected normalized power for each sample
        expected_power = torch.sum(
            probabilities * powers,
            dim=1
        )

        # Minimize lost expected power
        loss = 1.0 - expected_power

        return loss.mean()