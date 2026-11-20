import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class RISDataset(Dataset):
    def __init__(self, file_path, split="train"):

        data = np.load(file_path)

        # Input features: 128 real-valued features
        self.X = torch.tensor(
            data[f"X_{split}"],
            dtype=torch.float32
        )

        # Optimal RIS configuration labels
        self.y = torch.tensor(
            data[f"y_{split}"],
            dtype=torch.long
        )

        # Indices linking samples to the full power matrix
        indices = data[f"idx_{split}"]

        # Received power for all 64 configurations
        powers = data["codebook_powers"][indices]

        # Normalize each sample by its best codebook power
        best_powers = np.max(powers, axis=1, keepdims=True)

        normalized_powers = powers / np.maximum(
            best_powers,
            np.finfo(np.float64).tiny
        )

        self.powers = torch.tensor(
            normalized_powers,
            dtype=torch.float32
        )

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (
            self.X[idx],
            self.y[idx],
            self.powers[idx]
        )


def get_dataloaders(file_path, batch_size=32):

    train_dataset = RISDataset(file_path, "train")
    val_dataset = RISDataset(file_path, "val")
    test_dataset = RISDataset(file_path, "test")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, test_loader