"""Validation-only selection for the IMDb follow-up. Run with python -m src.selection."""

import argparse
import hashlib
import json
import re
import tarfile
import tempfile
import time
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from filelock import FileLock

from .data import MAX_LEN, URL, VOCAB_SIZE, standardize
from .models import build_model

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "followup"
CACHE = ROOT / "data" / "followup_train20k_seed42_v1.npz"
ARCHITECTURES = ("flat", "cnn", "gru")
RATES = (0.0, 0.3, 0.5, 0.7)
SEEDS = (0, 1, 2)
PROTOCOL = "train20k-seed42-emb64-embdrop-adam001-b128-pat3-max20-v1"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        tmp = Path(staging) / path.name
        tmp.write_text(json.dumps(value, indent=2) + "\n")
        tmp.replace(path)


def vectorizer(vocabulary=None):
    from tensorflow import keras

    return keras.layers.TextVectorization(max_tokens=VOCAB_SIZE, standardize=standardize,
                                         output_mode="int", output_sequence_length=MAX_LEN,
                                         vocabulary=vocabulary)


def prepare():
    """Only labeled training members of the Stanford archive are opened."""
    import tensorflow as tf

    RESULTS.mkdir(parents=True, exist_ok=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    metadata = RESULTS / "preprocessing.json"
    with FileLock(str(CACHE) + ".lock"):
        if CACHE.exists() and metadata.exists():
            info = json.loads(metadata.read_text())
            if (info["protocol"] == PROTOCOL and digest(CACHE) == info["cache_sha256"]
                    and digest(RESULTS / "vocabulary.json") == info["vocabulary_sha256"]):
                return info
        archive = CACHE.parent / "aclImdb_v1.tar.gz"
        if not archive.exists():
            with tempfile.TemporaryDirectory(dir=CACHE.parent) as staging:
                tmp = Path(staging) / archive.name
                urlretrieve(URL, tmp)
                tmp.replace(archive)
        docs = {}
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                if member.isfile() and re.fullmatch(r"aclImdb/train/(pos|neg)/\d+_\d+\.txt", member.name):
                    docs[member.name] = tar.extractfile(member).read().decode("utf-8")
        names = sorted(docs, key=lambda n: ("/neg/" in n, n))
        labels = np.array([int("/pos/" in n) for n in names], dtype="int32")
        if len(names) != 25_000 or labels.sum() != 12_500:
            raise ValueError("Expected 12,500 positive and 12,500 negative training reviews.")
        indices = np.random.default_rng(42).permutation(len(names))
        val_ids, train_ids = indices[:5000], indices[5000:]

        def batches(ids):
            return tf.data.Dataset.from_tensor_slices([docs[names[i]] for i in ids]).batch(512)

        vec = vectorizer()
        vec.adapt(batches(train_ids))
        vocab = vec.get_vocabulary()
        def encode(ids):
            return np.concatenate([vec(b).numpy().astype("int32") for b in batches(ids)])

        with tempfile.TemporaryDirectory(dir=CACHE.parent) as staging:
            tmp = Path(staging) / CACHE.name
            np.savez_compressed(tmp, x_train=encode(train_ids), y_train=labels[train_ids],
                                x_val=encode(val_ids), y_val=labels[val_ids],
                                train_ids=train_ids, val_ids=val_ids)
            tmp.replace(CACHE)
        vocab_path = RESULTS / "vocabulary.json"
        write_json(vocab_path, vocab)
        info = dict(protocol=PROTOCOL, archive_sha256=digest(archive), cache_sha256=digest(CACHE),
                    vocabulary_sha256=digest(vocab_path), vocab_size=len(vocab), max_tokens_per_review=MAX_LEN,
                    split_seed=42, train_size=len(train_ids), validation_size=len(val_ids),
                    positive_train=int(labels[train_ids].sum()), positive_validation=int(labels[val_ids].sum()),
                    source_order="positive then negative; lexicographic file name within each label")
        write_json(metadata, info)
        return info


def run_name(arch, rate, seed):
    return f"{arch}_p{int(round(rate * 100)):02d}_s{seed}"


def restore(record):
    """Reload one seed's validation-loss checkpoint for inference."""
    path = RESULTS / record["checkpoint"]
    if digest(path) != record["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash mismatch: {path}")
    model = build_model(arch=record["architecture"], dropout=record["dropout"], placement="emb",
                        seed=record["seed"], encoder_width=record.get("encoder_width"))
    model.optimizer.build(model.trainable_variables)
    model.load_weights(path)
    return model


def train(arch, rate, seed, data, info, *, run_dir=RESULTS, encoder_width=None):
    from tensorflow import keras

    name = run_name(arch, rate, seed)
    logs = run_dir / "runs"
    weights = run_dir / "checkpoints"
    logs.mkdir(parents=True, exist_ok=True)
    weights.mkdir(exist_ok=True)
    record_path = logs / f"{name}.json"
    with FileLock(str(record_path) + ".lock"):
        if record_path.exists():
            record = json.loads(record_path.read_text())
            path = RESULTS / record["checkpoint"]
            if (record["protocol"] != PROTOCOL or record["cache_sha256"] != info["cache_sha256"]
                    or record.get("encoder_width") != encoder_width):
                raise ValueError(f"Different run protocol or data at {record_path}")
            if path.exists() and digest(path) == record["checkpoint_sha256"]:
                return
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed)
        model = build_model(arch=arch, dropout=rate, placement="emb", seed=seed,
                            encoder_width=encoder_width)
        initial_embedding = hashlib.sha256(model.layers[1].get_weights()[0].tobytes()).hexdigest()
        clock = time.monotonic()
        x, y, xv, yv = data
        print(f"Starting {name}", flush=True)
        with tempfile.TemporaryDirectory(dir=weights) as staging:
            tmp = Path(staging) / f"{name}.weights.h5"
            callbacks = [
                keras.callbacks.ModelCheckpoint(tmp, monitor="val_loss", mode="min", save_best_only=True,
                                                save_weights_only=True),
                keras.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=3),
            ]
            h = model.fit(x, y, validation_data=(xv, yv), batch_size=128, epochs=20,
                          callbacks=callbacks, verbose=2).history
            best = int(np.argmin(h["val_loss"]))
            model.load_weights(tmp)
            loss, accuracy = model.evaluate(xv, yv, batch_size=128, verbose=0)
            np.testing.assert_allclose([loss, accuracy], [h["val_loss"][best], h["val_accuracy"][best]],
                                       atol=1e-5, rtol=1e-5)
            path = weights / tmp.name
            tmp.replace(path)
        record = dict(protocol=PROTOCOL, cache_sha256=info["cache_sha256"],
                      vocabulary_sha256=info["vocabulary_sha256"], architecture=arch, dropout=rate, seed=seed,
                      params=model.count_params(), encoder_and_head_params=model.count_params()-VOCAB_SIZE*64,
                      epochs_run=len(h["loss"]), best_epoch=best+1, val_accuracy=float(accuracy),
                      val_loss=float(loss), checkpoint=str(path.relative_to(RESULTS)),
                      checkpoint_sha256=digest(path), seconds=round(time.monotonic()-clock, 2),
                      keras_version=keras.__version__, history=h)
        record["initial_embedding_sha256"] = initial_embedding
        if encoder_width is not None:
            record["encoder_width"] = encoder_width
        write_json(record_path, record)
        print(f"Finished {name}: epoch {best+1}, validation accuracy {accuracy:.4f}", flush=True)


def summarize():
    import pandas as pd

    records = [json.loads((RESULTS / "runs" / (run_name(a, p, s)+".json")).read_text())
               for a in ARCHITECTURES for p in RATES for s in SEEDS]
    frame = pd.DataFrame(records)
    scores = (frame.groupby(["architecture", "dropout"]).agg(
        mean_val_accuracy=("val_accuracy", "mean"), sd_val_accuracy=("val_accuracy", "std"),
        mean_val_loss=("val_loss", "mean"), seeds=("seed", "size"))
        .reset_index().sort_values(["mean_val_accuracy", "mean_val_loss", "architecture", "dropout"],
                                   ascending=[False, True, True, True]))
    scores.to_csv(RESULTS / "validation_ranking.csv", index=False)
    winner = scores.iloc[0]
    selected = [r for r in records if r["architecture"] == winner.architecture and r["dropout"] == winner.dropout]
    write_json(RESULTS / "selected.json", dict(protocol=PROTOCOL, architecture=winner.architecture,
               dropout=float(winner.dropout), mean_val_accuracy=float(winner.mean_val_accuracy),
               runs=[{k:r[k] for k in ("architecture", "dropout", "seed", "best_epoch", "val_accuracy", "checkpoint", "checkpoint_sha256",
                                        "vocabulary_sha256")} for r in selected]))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=ARCHITECTURES)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    info = prepare()
    if args.prepare_only:
        print(info)
        return
    with np.load(CACHE) as z:
        data = tuple(z[k] for k in ("x_train","y_train","x_val","y_val"))
    for arch in ((args.arch,) if args.arch else ARCHITECTURES):
        for rate in RATES:
            for seed in SEEDS:
                train(arch, rate, seed, data, info)
    if not args.arch:
        print(summarize().to_string(index=False))


if __name__ == "__main__":
    main()
