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

## Dataset

[IMDB Movie Reviews](https://keras.io/api/datasets/imdb/): 50,000 highly polar
reviews (25,000 train / 25,000 test). It is downloaded automatically by Keras the
first time you run the code, so it is not stored in this repo.

## Setup

```bash
git clone <repo-url>
cd <repo-folder>
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Or open the notebooks in Google Colab (no installation needed).

## Repository structure

```
.
├── README.md
├── requirements.txt
├── notebooks/     # experiments (one notebook per team member)
├── src/           # shared code: data loading, model builder, training, plots
├── results/       # tables (CSV) and figures (PNG) used in the report
└── report/        # proposal and final report
```

Update this section if the layout changes.

## How to run

1. Open `notebooks/00_starter.ipynb` and run all cells from top to bottom.
2. Settings (vocabulary size, sequence length, epochs, seeds) are defined at the top
   of the notebook, so every experiment uses the same ones.

## Results

_To be filled in._

| Model | Test accuracy (mean ± std) | Final train/val loss gap (mean ± std) |
|---|---|---|
| Baseline (no dropout) | | |
| Dropout (p = 0.5) | | |

## Reproducibility

- Fixed train/validation split (seed 42), same for all models.
- Each configuration is run with several random seeds (0, 1, 2).
- The test set is used only for final reporting, never for tuning.
