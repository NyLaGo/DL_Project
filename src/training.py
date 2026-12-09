"""Fit the IMDb classifiers and resume from the study's JSON Lines logs."""

import json
import tempfile
import time
from pathlib import Path

import numpy as np

from .models import build_model


def read_runs(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def train_one(job, data, *, monitor=None, epochs=20):
    from tensorflow import keras

    model_keys = ("arch", "dropout", "placement", "seed", "width", "depth", "lr")
    keras.utils.set_random_seed(job["seed"])
    model = build_model(**{k: job[k] for k in model_keys if k in job})
    x_train, y_train = data.train
    n_train = job.get("n_train", len(x_train))
    train = (x_train[:n_train], y_train[:n_train])
    callbacks = []
    train_losses, train_accuracies = [], []

    if job.get("eval_train"):
        def evaluate_train(epoch, logs):
            loss, accuracy = model.evaluate(*train, batch_size=1024, verbose=0)
            train_losses.append(float(loss))
            train_accuracies.append(float(accuracy))

        callbacks.append(keras.callbacks.LambdaCallback(on_epoch_end=evaluate_train))

    metric = job.get("es", monitor)
    if metric:
        callbacks.append(keras.callbacks.EarlyStopping(
            monitor=metric, mode="max" if metric == "val_accuracy" else "min",
            patience=3, restore_best_weights=True,
        ))

    start = time.monotonic()
    history = model.fit(*train, validation_data=data.validation, epochs=epochs,
                        batch_size=128, verbose=0, callbacks=callbacks).history
    test_loss, test_acc = model.evaluate(*data.test, batch_size=1024, verbose=0)
    history = {key: list(map(float, values)) for key, values in history.items()}
    if train_losses:
        history.update(train_loss_eval=train_losses, train_acc_eval=train_accuracies)

    record = {key: value for key, value in job.items() if key != "eval_train"}
    record.update(params=int(model.count_params()), test_acc=float(test_acc), test_loss=float(test_loss),
                  seconds=time.monotonic() - start, history=history)
    if metric or "es" in job:
        record["epochs_run"] = len(history["loss"])
        record["es"] = metric
    if metric == "val_loss":
        record["best_epoch"] = int(np.argmin(history["val_loss"])) + 1
    return record


def run_missing(path, jobs, get_data, *, monitor=None):
    """Load data only for missing jobs. Publish each completed record atomically."""
    from filelock import FileLock

    def completed(job, records):
        requested_monitor = job.get("es", monitor)
        for record in records:
            # The original E5 log used val_loss for every job and omitted the field.
            stored_monitor = record.get("es", "val_loss" if record.get("exp") == "E5" else None)
            if requested_monitor != stored_monitor:
                continue
            if job.get("eval_train") and "train_loss_eval" not in record["history"]:
                continue
            if all(record.get(k) == v for k, v in job.items() if k not in ("eval_train", "es")):
                return True
        return False

    records = read_runs(path) if path.exists() else []
    pending = [job for job in jobs if not completed(job, records)]
    print(f"{path.name}: {len(jobs) - len(pending)} saved, {len(pending)} pending")
    if not pending:
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    data = get_data()
    with FileLock(str(path) + ".lock"):
        records = read_runs(path) if path.exists() else []
        for job in pending:
            if completed(job, records):
                continue
            record = train_one(job, data, monitor=monitor)
            records.append(record)
            with tempfile.TemporaryDirectory(dir=path.parent) as staging:
                output = Path(staging) / path.name
                with output.open("w", encoding="utf-8") as stream:
                    for row in records:
                        stream.write(json.dumps(row) + "\n")
                output.replace(path)
            print(f"{job.get('name') or job['exp']}, seed {job['seed']}, "
                  f"test accuracy {record['test_acc']:.4f}", flush=True)
