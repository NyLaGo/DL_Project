"""Score controlled sentence moves using the frozen Step 1 checkpoints."""

import json

import numpy as np
import pandas as pd

from .selection import ARCHITECTURES, RESULTS, SEEDS, digest, restore, run_name, vectorizer

POSITION = RESULTS / "position"
SENTENCES = [
    ("I loved this movie.", "I hated this movie."),
    ("The acting was excellent.", "The acting was awful."),
    ("I really enjoyed this film.", "I really disliked this film."),
    ("The writing was brilliant.", "The writing was terrible."),
    ("The film was wonderful.", "The film was horrible."),
    ("I thought the movie was fantastic.", "I thought the movie was disappointing."),
    ("The performances were superb.", "The performances were dreadful."),
    ("I found this movie entertaining.", "I found this movie boring."),
    ("The direction was great.", "The direction was poor."),
    ("I thought the film was amazing.", "I thought the film was dull."),
]


def make_pairs():
    contexts = (POSITION / "contexts.txt").read_text().splitlines()
    if len(set(contexts)) != 50 or len(contexts) != 50:
        raise ValueError("Expected 50 distinct plot descriptions.")
    rows = []
    for i, context in enumerate(contexts):
        for label, phrase in zip(("positive", "negative"), SENTENCES[i % len(SENTENCES)]):
            rows.append(dict(context_id=i+1, sentiment=label, phrase=phrase,
                             beginning=f"{phrase} {context}", end=f"{context} {phrase}"))
    return pd.DataFrame(rows)


def encode_pairs(pairs, vocab):
    import tensorflow as tf

    encoder = vectorizer(vocab)
    start = encoder(tf.constant(pairs.beginning.tolist())).numpy()
    end = encoder(tf.constant(pairs.end.tolist())).numpy()
    phrases = encoder(tf.constant(pairs.phrase.tolist())).numpy()
    if (phrases == 1).any():
        raise ValueError("A moved sentence contains an out-of-vocabulary token.")
    for a, b, phrase in zip(start, end, phrases, strict=True):
        if a[-1] or b[-1]:
            raise ValueError("A review could have been truncated.")
        tokens = a[a != 0]
        prefix = phrase[phrase != 0]
        np.testing.assert_array_equal(tokens[:len(prefix)], prefix)
        np.testing.assert_array_equal(b[b != 0], np.roll(tokens, -len(prefix)))
    return start, end


def evaluate():
    from tensorflow import keras

    pairs = make_pairs()
    vocab_path = RESULTS / "vocabulary.json"
    vocab_hash = digest(vocab_path)
    start, end = encode_pairs(pairs, json.loads(vocab_path.read_text()))
    pairs["tokens"] = np.count_nonzero(start, axis=1)
    inputs = np.concatenate([start, end])
    results = []
    for arch in ARCHITECTURES:
        for rate in (0.0, 0.5):
            for seed in SEEDS:
                name = run_name(arch, rate, seed)
                record = json.loads((RESULTS / "runs" / f"{name}.json").read_text())
                if record["vocabulary_sha256"] != vocab_hash:
                    raise ValueError(f"Vocabulary mismatch for {name}")
                keras.backend.clear_session()
                model = restore(record)
                probs = model(inputs, training=False).numpy().ravel()
                if not np.isfinite(probs).all() or not ((0 <= probs) & (probs <= 1)).all():
                    raise ValueError(f"Invalid probabilities from {name}")
                first, last = np.split(probs, 2)
                results.append(pairs[["context_id", "sentiment"]].assign(
                    architecture=arch, dropout=rate, seed=seed, p_start=first, p_end=last,
                    abs_change_pp=100 * np.abs(last - first), flipped=(first > 0.5) != (last > 0.5)))
                print(name, flush=True)
    predictions = pd.concat(results, ignore_index=True)
    summary = predictions.groupby(["architecture", "dropout"]).agg(
        mean_abs_change_pp=("abs_change_pp", "mean"), flips=("flipped", "sum"),
        comparisons=("flipped", "size"), flip_percent=("flipped", "mean")).reset_index()
    summary["flip_percent"] *= 100
    pairs.to_csv(POSITION / "pairs.csv", index=False)
    predictions.to_csv(POSITION / "predictions.csv", index=False)
    summary.to_csv(POSITION / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    evaluate()
