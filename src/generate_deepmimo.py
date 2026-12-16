"""Prepare a separate feasibility dataset; never train models or run attacks here."""

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path

import numpy as np

from src.codebook import (
    generate_dft_codebook,
    generate_2d_dft_codebook,
    received_power,
    oracle_power,
)

ROOT = Path(__file__).resolve().parents[1]

def prepare_arrays(h_source, h_receivers, positions, source_ids, seed=42, array_shape=(64, 1)):
    """Turn already-generated 64-element links into pilot inputs and labels."""
    # DeepMIMO v4 returns transmission coefficients. Under the reciprocal scalar
    # link assumption, reversing RIS->source gives source->RIS without conjugation.
    # Thus y = sum(h_receiver * reflection * h_source) * transmitted_symbol.
    # Do not transplant Ht*conj(Hr) from the older MATLAB example: its conventions
    # are not interchangeable. The LOS regression test checks our v4 phase signs.
    h_source = np.asarray(h_source, dtype=np.complex128)
    h_receivers = np.asarray(h_receivers, dtype=np.complex128)
    positions = np.asarray(positions, dtype=float)
    source_ids = np.asarray(source_ids)
    if h_source.shape != (64,) or h_receivers.ndim != 2 or h_receivers.shape[1] != 64:
        raise ValueError("Expected one (64,) source link and (samples, 64) receiver links.")
    count = len(h_receivers)
    if positions.shape != (count, 3) or source_ids.shape != (count,):
        raise ValueError("Positions and source indices must match the channel rows.")
    if count < 20 or len(np.unique(source_ids)) != count:
        raise ValueError("Need at least 20 distinct receiver indices.")
    if not np.isfinite(h_source).all() or not np.any(np.abs(h_source) > 0):
        raise ValueError("The fixed source has an invalid or zero-power link.")
    if not np.isfinite(positions).all():
        raise ValueError("Receiver positions must be finite.")

    z = h_source[None, :] * h_receivers
    valid = np.isfinite(z).all(axis=1) & (np.sum(np.abs(z), axis=1) > 0)
    # Do not silently replace blocked/invalid links with fabricated observations.
    z, positions, source_ids = z[valid], positions[valid], source_ids[valid]
    if len(z) < 20:
        raise ValueError("Too few valid nonzero links after filtering.")

    # Keep our existing linear-array DFT codebook and [all real, all imaginary]
    # feature ordering. We are not copying the paper's planar-array codebook.
    if tuple(array_shape) == (64, 1):
        codebook = generate_dft_codebook(64, 64)
    else:
        codebook = generate_2d_dft_codebook(*array_shape)    
    powers = np.abs(z @ np.exp(1j * codebook).T) ** 2
    oracle = np.array([oracle_power(row) for row in z])
    labels = powers.argmax(axis=1)
    best = powers[np.arange(len(z)), labels]
    if not np.isfinite(powers).all() or not np.isfinite(oracle).all():
        raise ValueError("Nonfinite power calculation.")
    if np.any(oracle <= 0) or np.any(best > oracle * (1 + 1e-10)):
        raise ValueError("Codebook power failed the continuous-alignment bound.")
    # Cross-check vectorized label generation against the original scalar helper.
    scalar = np.array([received_power(row, codebook[label])
                       for row, label in zip(z, labels)])
    np.testing.assert_allclose(best, scalar, rtol=1e-10, atol=0)
    raw = np.concatenate([z.real, z.imag], axis=1)

    # Keep a spatial block in just one split. The 10 m block size is a pilot
    # choice, not an established independence distance; adjacent blocks may still
    # be correlated. Preserve positions so a later spatial audit is possible.
    cells = np.floor((positions[:, :2] - positions[:, :2].min(axis=0)) / 10)
    _, groups = np.unique(cells, axis=0, return_inverse=True)
    order = np.random.default_rng(seed).permutation(np.unique(groups))
    if len(order) < 10:
        raise ValueError("Need at least 10 occupied spatial blocks for the pilot split.")
    n_test, n_val = max(1, round(.2 * len(order))), max(1, round(.1 * len(order)))
    split_groups = {"test": order[:n_test], "val": order[n_test:n_test + n_val],
                    "train": order[n_test + n_val:]}
    splits = {name: np.flatnonzero(np.isin(groups, ids))
              for name, ids in split_groups.items()}

    # Fit the transform on training data only, including the handling of constant
    # features. Do not add a fixed raw-unit epsilon that could dominate tiny links.
    mean = raw[splits["train"]].mean(axis=0)
    std = raw[splits["train"]].std(axis=0)
    constant = (np.ptp(raw[splits["train"]], axis=0) == 0) | (std == 0)
    std[constant] = 1.0
    features = ((raw - mean) / std).astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Normalization produced nonfinite features.")

    arrays = {"z": z, "h_source": h_source, "h_receivers": h_receivers[valid],
              "positions": positions, "source_ids": source_ids,
              "spatial_groups": groups, "codebook_powers": powers,
              "oracle_powers": oracle, "best_powers": best}
    for name, indices in splits.items():
        arrays.update({f"X_{name}": features[indices], f"y_{name}": labels[indices],
                       f"z_{name}": z[indices], f"idx_{name}": indices})
    # The vocabulary is the fixed 64-codeword action set, not classes discovered
    # by looking at test labels. Report missing training classes rather than hiding
    # them or moving difficult test samples into training.
    train_classes = np.unique(labels[splits["train"]])
    metadata = {
        "status": "feasibility_only_not_thesis_evidence",
        "physical_hardware_validated": False,
        "method_reference": "https://github.com/Abdelrahman-Taha/LIS-DeepLearning/blob/master/Main_fn.m",
        "channel_convention": "reciprocal_link_product_v4",
        "channel_equation": "z[n] = h_source[n] * h_receiver[n]; y = sum(z * exp(j*phase))",
        "channel_assumptions": "reciprocal scalar links, ideal unit-magnitude reflection, no direct link or coupling",
        "convention_reference": "https://github.com/DeepMIMO/DeepMIMO/blob/v4.0.0/deepmimo/datasets/dataset.py",
        "n_requested": count, "n_samples": len(z), "n_rejected": int((~valid).sum()),
        "N_ris_elements": 64, "A_codebook_states": 64, "feature_dim": 128,
        "n_output_classes": 64, "n_observed_classes": len(np.unique(labels)),
        "label_map_remapped_to_original": {str(i): i for i in range(64)},
        "class_counts": np.bincount(labels, minlength=64).tolist(),
        "split_counts": {name: len(idx) for name, idx in splits.items()},
        "class_counts_by_split": {name: np.bincount(labels[idx], minlength=64).tolist()
                                  for name, idx in splits.items()},
        "heldout_classes_absent_from_training": {
            name: np.setdiff1d(labels[splits[name]], train_classes).tolist()
            for name in ("val", "test")},
        "split": {"seed": seed, "method": "random assignment of 10 m XY blocks",
                  "independent_environments": False},
        "normalization_mode": "global",
        "normalization": {"mean": mean.tolist(), "std": std.tolist(),
                          "constant_training_features": np.flatnonzero(constant).tolist()},
        "mean_best_codebook_normalized_power": float(np.mean(best / oracle)),
        "power_units": "channel-gain-squared; not calibrated hardware received watts",
        "array_shape": list(array_shape),
        "codebook_type": (
            "1d_dft" if tuple(array_shape) == (64, 1) else "2d_dft"
        ),
    }
    return arrays, metadata


def generate_links(dm, args, array_shape=(64, 1)):
    """Load explicitly chosen v4 sites; never guess v1-to-v4 index mappings."""
    # A dataset TX array site is interpreted as an idealized RIS location.
    # One RX-grid point is the fixed endpoint and other points are receivers.
    # These choices must be based on a geometry inspection, not performance.
    dataset = dm.load(args.scenario, tx_sets={args.tx_set: [args.tx_index]},
                      rx_sets={args.rx_set: "all"}, max_paths=5,
                      matrices=["aoa_az", "aoa_el", "aod_az", "aod_el",
                                "power", "phase", "delay", "rx_pos", "tx_pos"])
    if not isinstance(dataset, dm.Dataset):
        raise ValueError("Expected exactly one TX/RX dataset.")
    positions = np.asarray(dataset.rx_pos)
    if not 0 <= args.source_index < len(positions):
        raise ValueError("Source index is outside the selected receiver grid.")
    candidates = np.flatnonzero(np.arange(len(positions)) != args.source_index)
    if args.samples > len(candidates):
        raise ValueError("Requested more receivers than this grid contains.")
    ids = np.sort(np.random.default_rng(args.seed).choice(candidates, args.samples, replace=False))
    # Generate channels only for the small pilot, not the entire receiver grid.
    selected = np.r_[args.source_index, ids]
    subset = dataset.trim(idxs=selected)
    params = dm.ChannelParameters()
    params.bs_antenna.shape = list(array_shape)
    params.ue_antenna.shape = [1, 1]
    params.num_paths = 5
    params.ofdm.bandwidth = 100e6
    params.ofdm.selected_subcarriers = [0]
    channels = np.asarray(subset.compute_channels(params))
    if channels.shape != (len(selected), 1, 64, 1):
        raise ValueError(f"Unexpected channel shape: {channels.shape}")
    arrays, metadata = prepare_arrays(channels[0, 0, :, 0], channels[1:, 0, :, 0],
                                      positions[ids], ids, args.seed, array_shape=array_shape)
    metadata.update({"scenario": args.scenario, "tx_set": args.tx_set,
                     "tx_index": args.tx_index, "rx_set": args.rx_set,
                     "source_index": args.source_index,
                     "source_position": positions[args.source_index].tolist(),
                     "array_site_position": np.asarray(dataset.tx_pos).tolist(),
                     # DeepMIMO uses a Mapping wrapper, not a plain JSON dict.
                     "channel_parameters": json.loads(json.dumps(params.to_dict(), default=lambda x: x.tolist()))})
    return arrays, metadata


def main():
    """Inspect/download explicitly, or prepare a dataset after choosing geometry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["download", "inspect", "prepare"])
    parser.add_argument("--scenario", default="o1_28")
    parser.add_argument("--tx-set", type=int)
    parser.add_argument("--tx-index", type=int)
    parser.add_argument("--rx-set", type=int)
    parser.add_argument("--source-index", type=int)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--array-shape", nargs=2, type=int, default=[64, 1], metavar=("ROWS", "COLS"))
    args = parser.parse_args()
    if args.samples < 20:
        parser.error("--samples must be at least 20")
    if args.scenario != "o1_28":
        parser.error("This first pilot is limited to o1_28")
    if np.prod(args.array_shape) != 64:
        parser.error("Array shape must contain exactly 64 elements.")

    # Import the optional package only here; unit tests need just NumPy.
    import deepmimo as dm
    raw_dir = ROOT / "data" / "deepmimo_raw"
    dm.config.set("scenarios_folder", str(raw_dir))
    scenario_dir = raw_dir / args.scenario
    if args.action == "download":
        # This requests a large archive and may consume the site's daily quota.
        # No automatic retry: stop if the official service refuses the request.
        dm.download(args.scenario)
        if not scenario_dir.is_dir():
            raise SystemExit("Download incomplete; no pilot dataset was prepared.")
        return
    if not scenario_dir.is_dir():
        raise SystemExit("Scenario is not downloaded. Run the explicit download action first.")
    if args.action == "inspect":
        dm.summary(args.scenario)
        for pair in dm.get_txrx_pairs(dm.get_txrx_sets(args.scenario)):
            print(pair)
        return
    if any(v is None for v in (args.tx_set, args.tx_index, args.rx_set, args.source_index)):
        parser.error("Inspect geometry first; supply --tx-set, --tx-index, --rx-set, --source-index.")
    arrays, metadata = generate_links(dm, args, array_shape=tuple(args.array_shape))
    metadata["versions"] = {name: importlib.metadata.version(name)
                            for name in ("deepmimo", "numpy", "scipy")}
    # Separate filenames intentionally prevent accidental use by the WiSeCom
    # pipeline. Wiring in model training comes only after the real-data checks.
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_UTC")
    output = ROOT / "data" / "processed_deepmimo_pilot" / stamp
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "deepmimo_ris_pilot.npz", **arrays)
    with (output / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, allow_nan=False)
    print(f"Saved feasibility-only pilot to {output}")
    print(f"Valid samples: {metadata['n_samples']}; classes: {metadata['n_observed_classes']}")
    print(f"Split sizes: {metadata['split_counts']}")


if __name__ == "__main__":
    main()
