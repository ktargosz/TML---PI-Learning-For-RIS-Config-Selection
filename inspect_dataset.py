import numpy as np

data = np.load("data/deepmimo_ris_pilot.npz")

print("Available arrays:")
for key in data.files:
    print(f"{key}: {data[key].shape}")

print("\nDataset splits:")
print("Training:", data["X_train"].shape)
print("Validation:", data["X_val"].shape)
print("Testing:", data["X_test"].shape)

print("\nPower matrix:", data["codebook_powers"].shape)

print("\nNumber of classes:", len(np.unique(
    np.concatenate([
        data["y_train"],
        data["y_val"],
        data["y_test"]
    ])
)))