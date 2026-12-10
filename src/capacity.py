"""Compare matched CNN/GRU dropout effects at two model sizes."""

import argparse
import json

import numpy as np
import pandas as pd

from .selection import CACHE, PROTOCOL, RESULTS, SEEDS, digest, prepare, run_name, train

CAPACITY = RESULTS / "capacity"
SMALL = {"cnn": 64, "gru": 58}
LARGE = {"cnn": 128, "gru": 94}
DROPOUT = (0.0, 0.5)


def train_small(seeds=SEEDS):
    """Train the 12 additional runs using the same selection protocol as Step 1."""
    info = prepare()
    with np.load(CACHE) as cache:
        data = tuple(cache[key] for key in ("x_train", "y_train", "x_val", "y_val"))
    for seed in seeds:
        for arch, width in SMALL.items():
            for rate in DROPOUT:
                train(arch, rate, seed, data, info, run_dir=CAPACITY, encoder_width=width)


def paired_results():
    """Pair by size, model and seed before averaging, keeping all seeds equally weighted."""
    info = json.loads((RESULTS / "preprocessing.json").read_text())
    rows = []
    for size, folder, widths in [("small", CAPACITY, SMALL), ("large", RESULTS, LARGE)]:
        for arch, width in widths.items():
            for seed in SEEDS:
                row = dict(size=size, architecture=arch, encoder_width=width, seed=seed)
                for rate in DROPOUT:
                    name = run_name(arch, rate, seed)
                    path = folder / "runs" / f"{name}.json"
                    record = json.loads(path.read_text())
                    if (record["protocol"] != PROTOCOL or record["cache_sha256"] != info["cache_sha256"]
                            or record["vocabulary_sha256"] != info["vocabulary_sha256"]
                            or record.get("encoder_width", LARGE[arch]) != width
                            or (record["architecture"], record["seed"], record["dropout"]) != (arch, seed, rate)):
                        raise ValueError(f"Unexpected configuration in {path}")
                    if digest(RESULTS / record["checkpoint"]) != record["checkpoint_sha256"]:
                        raise ValueError(f"Invalid weights for {path}")
                    best = int(np.argmin(record["history"]["val_loss"]))
                    if (record["best_epoch"] != best + 1
                            or abs(record["val_accuracy"] - record["history"]["val_accuracy"][best]) > 1e-5):
                        raise ValueError(f"Invalid checkpoint metrics in {path}")
                    if rate == 0:
                        row["params"] = record["params"]
                        row["non_embedding_params"] = record["encoder_and_head_params"]
                    elif record["params"] != row["params"]:
                        raise ValueError(f"Dropout changed the parameter count for {name}")
                    suffix = "p00" if rate == 0 else "p50"
                    row[f"accuracy_{suffix}"] = 100 * record["val_accuracy"]
                    row[f"epoch_{suffix}"] = record["best_epoch"]
                row["change_pp"] = row["accuracy_p50"] - row["accuracy_p00"]
                rows.append(row)
    return pd.DataFrame(rows)


def summarize_capacity():
    pairs = paired_results()
    summary = (pairs.groupby(["size", "architecture"], sort=False)
               .agg(encoder_width=("encoder_width", "first"), params=("params", "first"),
                    non_embedding_params=("non_embedding_params", "first"),
                    accuracy_p00=("accuracy_p00", "mean"), accuracy_p50=("accuracy_p50", "mean"),
                    change_pp=("change_pp", "mean"), sd_change_pp=("change_pp", "std"),
                    seeds_improved=("change_pp", lambda x: (x > 0).sum()))
               .reset_index())
    pairs.to_csv(CAPACITY / "paired_seeds.csv", index=False)
    summary.to_csv(CAPACITY / "summary.csv", index=False)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--seed", type=int, choices=SEEDS, help="Train or resume a single seed.")
    mode.add_argument("--summarize-only", action="store_true", help="Read existing checkpoints and metrics.")
    args = parser.parse_args()
    if not args.summarize_only:
        train_small(SEEDS if args.seed is None else [args.seed])
    if args.seed is None:
        print(summarize_capacity().round(3).to_string(index=False))
