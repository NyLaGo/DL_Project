# Sentiment Analysis of Movie Reviews: Impact of Dropout on Overfitting

CSCI 494: Deep Learning, course project.

**Team:** Anuar Maidan, Sultanbek Sissemaliyev, Yerassyl Yerbolat

## Overview

We classify IMDB movie reviews as positive or negative and study how dropout
regularization affects overfitting in a feed-forward neural network (MLP) built on
word embeddings.

**Research question:** what happens when we change model depth, width, dropout, or
learning rate? To what extent does dropout improve generalization and reduce
overfitting on text data?

**Approach:** train a baseline MLP and a dropout-enhanced MLP with identical
architecture, data split, number of epochs and seeds. Then compare:
- classification accuracy on the 25,000-review test set
- the gap between training loss and validation loss across epochs

## Follow-up for the professor’s feedback

[Start here for model selection and the matched CNN–GRU comparison](notebooks/imdb_dropout_followup.ipynb). Run all cells to read all four experiments from the saved results. The follow-up fits a new vocabulary on 20,000 training reviews and evaluates checkpoints on 5,000 validation reviews.

The metrics, vocabulary and checkpoint index live in [results/followup](results/followup/). To train or resume the grid, activate the environment and run `python -m src.selection`. The first run downloads the raw Stanford archive into `data/`. The follow-up cache is independent of the original notebook.

Step 2 pairs the 128-filter CNN and 94-unit GRU from Step 1 with a second comparison using a 64-filter CNN and a 58-unit GRU. Run `python -m src.capacity` to train or resume the 12 smaller-model runs. Run `python -m src.capacity --summarize-only` to rebuild the [paired results](results/followup/capacity/) from the 24 saved checkpoints and their metrics.

Step 3 moves an opinion sentence from the beginning to the end of 100 constructed review pairs. Run `python -m src.position` to score them with the 18 saved Step 1 checkpoints. The [pairs, predictions and summary](results/followup/position/) are available for inspection.

Step 4 evaluates nine frozen checkpoints on 1,820 fresh reviews from 91 movies. The validation-selected GRU scored 79.73%, while the CNN scored 82.29%. The [sample manifest and results](results/followup/fresh/) let the notebook run offline. To reproduce inference, run `python -m src.fresh`. It downloads missing [review files](https://huggingface.co/datasets/Daksh0505/IMDB-Reviews) into the ignored data directory and verifies the sampled texts by hash.

## Run the notebook

From the repository root, set up the environment and launch Jupyter.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook notebooks/dl_project_imdb_dropout.ipynb
```

Select **Run All** to regenerate the tables and figures from the 163 saved run records. The notebook finds the project root automatically and writes its outputs under `outputs/`. The default workflow runs offline and needs only the saved logs.

To train missing configurations, set `TRAIN_MISSING = True` in the setup cell and run all cells. The notebook checks `RUN_DIR` before loading IMDb. To repeat the full study independently, also set `RUN_DIR = ROOT / "outputs" / "fresh-runs"`. Reusing that directory resumes interrupted training. Enable `RUN_TRANSFORMER` to include the four optional transformer configurations.

## Project layout

| Path | Contents |
|---|---|
| `notebooks/dl_project_imdb_dropout.ipynb` | Experiment settings, comparisons, tables and figures |
| `src/data.py` | Raw IMDb download, text encoding, cache and train/validation split |
| `src/models.py` | Model architectures and dropout placement |
| `src/training.py` | Training, early stopping, evaluation and resumable run logs |
| `results/` | Recorded runs and published tables and figures |
| `docs/` | Project proposal and presentation |
| `outputs/` | Locally generated tables and figures |

## Dataset and results

The study uses the Stanford IMDb dataset with 25,000 labeled training reviews and 25,000 test reviews. The original experiment fits the vocabulary on all 25,000 training reviews before reserving 5,000 for validation with seed 42. The smaller training sets are nested subsets of the remaining 20,000. [IMDb dataset](https://ai.stanford.edu/~amaas/data/sentiment/)

After 20 epochs, mean test accuracy across three matched seeds was **81.68%** for the baseline dense network and **83.17%** with 50% dropout. The sweeps also ranked configurations on this shared test set. Treat those rankings as exploratory.
