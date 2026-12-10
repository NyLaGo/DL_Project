"""Independent evaluation of the three validation-selected IMDb classifiers."""

import hashlib
import json
import re
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .selection import ROOT, RESULTS, SEEDS, digest, restore, run_name, vectorizer, write_json

SOURCE = "https://huggingface.co/datasets/Daksh0505/IMDB-Reviews"
REVISION = "3d89053f4f8d2cb6e54e9f954096ce36a1b4ea78"
DATA = ROOT / "data" / "fresh"
OUT = RESULTS / "fresh"
ARCHIVE = ROOT / "data" / "aclImdb_v1.tar.gz"
SETTINGS = {"gru": 0.7, "cnn": 0.0, "flat": 0.7}


def fetch(url, path):
    if not path.exists():
        tmp = path.with_suffix(".part")
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "90",
                        url, "-o", str(tmp)], check=True)
        tmp.replace(path)


def download():
    DATA.mkdir(parents=True, exist_ok=True)
    listing = DATA / "source.json"
    fetch(f"https://huggingface.co/api/datasets/Daksh0505/IMDB-Reviews/revision/{REVISION}", listing)
    source = json.loads(listing.read_text())
    if source["sha"] != REVISION:
        raise ValueError("Unexpected source revision")
    excluded = set()
    with tarfile.open(ARCHIVE, "r|gz") as archive:
        for member in archive:
            if "/urls_" in member.name:
                excluded.update(re.findall(r"tt\d+", archive.extractfile(member).read().decode()))
    names = [item["rfilename"] for item in source["siblings"]
             if re.fullmatch(r"tt\d+_reviews.json", item["rfilename"])
             and item["rfilename"].split("_")[0] not in excluded]

    def get(name):
        fetch(f"{SOURCE}/resolve/{REVISION}/{name}", DATA / name)

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(get, names))
    return names


def movie_ids(names):
    import gzip

    metadata = DATA / "title.basics.tsv.gz"
    fetch("https://datasets.imdbws.com/title.basics.tsv.gz", metadata)
    candidates = {name.split("_")[0] for name in names}
    movies = set()
    with gzip.open(metadata, "rb") as stream:
        for line in stream:
            title, kind, _ = line.split(b"\t", 2)
            if kind == b"movie" and title.decode() in candidates:
                movies.add(title.decode())
    return sorted(movies)


def words(text):
    return re.findall(r"\w+", text.lower().replace("<br />", " "))


def spans(tokens):
    for i in range(len(tokens) - 11):
        yield " ".join(tokens[i:i+12])


def sample(movies):
    # Draw a reserve pool before screening for copied text.
    rng = np.random.default_rng(42)
    candidates = []
    seen = set()
    for movie in movies:
        source = json.loads((DATA / f"{movie}_reviews.json").read_text())
        if source["movie_id"] != movie:
            raise ValueError(movie)
        counts = [0, 0]
        for idx in rng.permutation(len(source["reviews"])):
            review = source["reviews"][idx]
            rating = str(review.get("rating"))
            if rating not in {"1", "2", "3", "4", "7", "8", "9", "10"}:
                continue
            label = int(int(rating) >= 7)
            if counts[label] == 20:
                continue
            text = review.get("review") or ""
            tokens = words(text)
            if len(tokens) < 20:
                continue
            grams = set(spans(tokens))
            if not seen.isdisjoint(grams):
                continue
            seen.update(grams)
            candidates.append(dict(movie=movie, row=int(idx), label=label, text=text,
                                   sha256=hashlib.sha256(text.encode()).hexdigest()))
            counts[label] += 1
            if counts == [20, 20]:
                break

    # Only use the original corpus for overlap detection. No labels or scores enter this check.
    matches = set()
    scanned = 0
    with tarfile.open(ARCHIVE, "r|gz") as archive:
        for member in archive:
            if re.fullmatch(r"aclImdb/(train|test)/(pos|neg|unsup)/[^/]+\.txt", member.name):
                tokens = words(archive.extractfile(member).read().decode())
                matches.update(seen.intersection(spans(tokens)))
                scanned += 1
    if scanned != 100000:
        raise ValueError(f"Unexpected Stanford review count: {scanned}")
    clean = [row for row in candidates if matches.isdisjoint(spans(words(row["text"])))]
    frame = pd.DataFrame(clean)
    sizes = frame.groupby(["movie", "label"]).size().unstack(fill_value=0).min(axis=1)
    chosen = frame[frame.movie.isin(sizes[sizes >= 10].index)].groupby(["movie", "label"]).head(10)
    if len(chosen) < 500:
        raise ValueError(f"Only {len(chosen)} reviews available")
    return chosen.reset_index(drop=True), len(candidates)-len(clean)


def prepare_sample():
    OUT.mkdir(exist_ok=True)
    manifest = OUT / "sample.csv"
    if manifest.exists():
        frame = pd.read_csv(manifest)
        texts = []
        for movie, group in frame.groupby("movie", sort=False):
            path = DATA / f"{movie}_reviews.json"
            fetch(f"{SOURCE}/resolve/{REVISION}/{path.name}", path)
            reviews = json.loads(path.read_text())["reviews"]
            for row in group.itertuples():
                text = reviews[row.row]["review"]
                if hashlib.sha256(text.encode()).hexdigest() != row.sha256:
                    raise ValueError("Review changed")
                texts.append(text)
        return frame.assign(text=texts)
    movies = movie_ids(download())
    frame, removed = sample(movies)
    frame.drop(columns="text").to_csv(manifest, index=False)
    write_json(OUT / "protocol.json", dict(source=SOURCE, revision=REVISION,
               metadata="https://datasets.imdbws.com/title.basics.tsv.gz",
               metadata_sha256=digest(DATA / "title.basics.tsv.gz"), seed=42,
               eligible_movies_before_sampling=len(movies), movies=int(frame.movie.nunique()),
               reviews=len(frame), original_reviews_screened=100000, shared_12_word_candidates_removed=removed,
               sample_sha256=digest(manifest), settings=SETTINGS, seeds=list(SEEDS),
               primary="gru", metric="mean accuracy across seeds", bootstrap_unit="movie"))
    return frame


def report(predictions):
    # Paired cluster bootstrap: each draw includes every seed and model for the same films.
    scores = predictions.assign(correct=(predictions.probability > 0.5) == predictions.label)
    film = scores.groupby(["movie", "model"]).correct.mean().unstack()
    rng = np.random.default_rng(42)
    ids = rng.integers(len(film), size=(10000, len(film)))
    draws = {key: 100 * film[key].to_numpy()[ids].mean(axis=1) for key in SETTINGS}
    rows = []
    for key, rate in SETTINGS.items():
        subset = scores[scores.model == key]
        low, high = np.percentile(draws[key], [2.5, 97.5])
        delta = draws["gru"] - draws[key]
        dlo, dhi = np.percentile(delta, [2.5, 97.5])
        rows.append(dict(model=key, dropout=rate, accuracy=100*subset.correct.mean(),
                         ci_low=low, ci_high=high, gru_minus_model_pp=100*(film.gru-film[key]).mean(),
                         difference_low=dlo, difference_high=dhi,
                         positive_recall=100*subset[subset.label == 1].correct.mean(),
                         negative_recall=100*subset[subset.label == 0].correct.mean()))
    return pd.DataFrame(rows)


def evaluate():
    import tensorflow as tf

    frame = prepare_sample()
    manifest = json.loads((OUT / "protocol.json").read_text())
    if digest(OUT / "sample.csv") != manifest["sample_sha256"] or manifest["settings"] != SETTINGS:
        raise ValueError("Frozen sample or model settings changed")
    vocab = RESULTS / "vocabulary.json"
    encoder = vectorizer(json.loads(vocab.read_text()))
    inputs = encoder(tf.constant(frame.text.tolist())).numpy()
    results = []
    for arch, rate in SETTINGS.items():
        for seed in SEEDS:
            name = run_name(arch, rate, seed)
            record = json.loads((RESULTS / "runs" / f"{name}.json").read_text())
            if record["vocabulary_sha256"] != digest(vocab):
                raise ValueError("Vocabulary mismatch")
            tf.keras.backend.clear_session()
            model = restore(record)
            probs = model.predict(inputs, batch_size=128, verbose=0).ravel()
            if not np.isfinite(probs).all() or not ((probs >= 0) & (probs <= 1)).all():
                raise ValueError(name)
            results.append(frame[["movie", "row", "label"]].assign(model=arch, seed=seed, probability=probs))
            print(name, float(((probs > 0.5) == frame.label).mean()), flush=True)
    predictions = pd.concat(results, ignore_index=True)
    predictions.to_csv(OUT / "predictions.csv", index=False)
    summary = report(predictions)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    evaluate()
