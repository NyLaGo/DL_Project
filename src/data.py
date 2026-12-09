"""Data preparation for the original IMDb experiment protocol."""

import re
import string
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

VOCAB_SIZE, MAX_LEN = 10_000, 200
URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"


@dataclass
class Dataset:
    train: tuple
    validation: tuple
    test: tuple


def read_reviews(directory):
    texts, labels = [], []
    for label, sentiment in [(1, "pos"), (0, "neg")]:
        for path in sorted((directory / sentiment).glob("*.txt")):
            texts.append(path.read_text(encoding="utf-8"))
            labels.append(label)
    return texts, np.array(labels, dtype="int32")


def standardize(text):
    import tensorflow as tf

    text = tf.strings.lower(text)
    text = tf.strings.regex_replace(text, r"<br\s*/?>", " ")
    return tf.strings.regex_replace(text, "[%s]" % re.escape(string.punctuation), " ")


def prepare_cache(root, cache):
    from tensorflow import keras
    import tensorflow as tf

    directory = root / "data" / "aclImdb"
    if not directory.is_dir():
        archive = keras.utils.get_file("aclImdb_v1.tar.gz", URL)
        directory.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory.parent) as staging:
            with tarfile.open(archive) as tar:
                tar.extractall(staging, filter="data")
            (Path(staging) / "aclImdb").rename(directory)

    train_texts, y_train = read_reviews(directory / "train")
    test_texts, y_test = read_reviews(directory / "test")
    vectorizer = keras.layers.TextVectorization(
        max_tokens=VOCAB_SIZE, standardize=standardize,
        output_mode="int", output_sequence_length=MAX_LEN,
    )
    # The published runs fitted the vocabulary before holding out validation reviews.
    train_batches = tf.data.Dataset.from_tensor_slices(train_texts).batch(1024)
    vectorizer.adapt(train_batches)
    test_batches = tf.data.Dataset.from_tensor_slices(test_texts).batch(1024)

    def encode(batches):
        return np.concatenate([vectorizer(batch).numpy().astype("int32") for batch in batches])

    x_train = encode(train_batches)
    x_test = encode(test_batches)
    punctuation = re.compile("[%s]" % re.escape(string.punctuation))
    lengths = np.array([len(punctuation.sub(" ", re.sub(r"<br\s*/?>", " ", t.lower())).split())
                        for t in train_texts])
    print(f"Review length in words: mean {lengths.mean():.1f}, median {np.median(lengths):.0f}, "
          f"90th percentile {np.percentile(lengths, 90):.0f}, longer than 200: {(lengths > 200).mean():.1%}")
    print(f"Out-of-vocabulary share of non-padding tokens: {(x_train == 1).sum() / (x_train != 0).sum():.4f}")

    with tempfile.TemporaryDirectory(dir=root) as staging:
        output = Path(staging) / cache.name
        np.savez_compressed(output, x_train=x_train, y_train=y_train, x_test=x_test,
                            y_test=y_test, vocab=vectorizer.get_vocabulary())
        output.replace(cache)


def load_data(root):
    """Reuse the original encoded cache and reproduce the seed-42 validation split."""
    cache = root / "imdb_seq.npz"
    if not cache.exists():
        from filelock import FileLock

        with FileLock(str(cache) + ".lock"):
            if not cache.exists():
                prepare_cache(root, cache)
    with np.load(cache) as arrays:
        x, y = arrays["x_train"], arrays["y_train"]
        indices = np.random.default_rng(42).permutation(len(x))
        validation, train = indices[:5000], indices[5000:]
        return Dataset((x[train], y[train]), (x[validation], y[validation]),
                       (arrays["x_test"], arrays["y_test"]))
