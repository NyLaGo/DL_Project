# Confirmatory study (Yerassyl's follow-up)

These files support the confirmatory part of `report/CSCI494_Final_Report_Dropout_IMDb.docx` (sections 4 and 6). This study is separate from `results/followup/`, which uses a different design.

It answers the professor's three requests:

1. Choose settings on validation data and compare once on fresh reviews.
2. Test whether parameter count explains dropout's different effects. The CNN and GRU have similar sizes.
3. Move an opinion sentence from the start to the end of a review.

## Protocol

**Data**
- The 25,000 IMDb training reviews were split with a seed-42 permutation into 20,000 for training and 5,000 for validation.
- The 10,000-word vocabulary was fit on the 20,000 training reviews only.
- Each review was cut to its first 200 tokens.

**Training**
- Early stopping on validation accuracy, with patience 3 and at most 20 epochs.
- 20 settings, each run with 3 seeds, for 60 runs in total.
- Settings were chosen by mean validation accuracy.

**Models** (all share `Embedding(10000, 64)`)

| Model | Structure | Parameters after the embedding layer |
|---|---|---|
| Dense MLP | flatten → 128 → 128 | 1,655,169 |
| Small MLP | flatten → 4 → 128 | 51,973 |
| Averaged embeddings | global average pooling | 24,961 |
| CNN | Conv1D, 128 filters, kernel 5, global max pooling → 128 | 57,729 |
| GRU | GRU with 94 units → 128 | 57,409 |

**Fresh reviews**
- 2,000 reviews from Pang & Lee's polarity dataset v2.0, as provided by NLTK `movie_reviews`.
- Each review is scored in two ways:
  - Whole review: split into 200-word chunks and average the predicted probabilities. This is the main measure.
  - First 200 words only.
- 95% confidence intervals come from bootstrapping: 10,000 resamples for the fresh reviews and 2,000 for the IMDb test set.

**Sentence-move test**
- 1,000 opinion items and 1,000 neutral items, taken from IMDb test reviews of at most 180 words.
- Opinion sentences were picked with VADER (|compound| ≥ 0.5) and the Hu & Liu opinion lexicon. Neutral sentences have |compound| < 0.05 and no opinion words.
- In each item, the first sentence is moved to the end and every word is kept.

## Files

| File | Contents |
|---|---|
| `e7_runs.jsonl` | Full record of each of the 60 runs, including epoch-level details |
| `e7_runs.csv` | One row per run: best epoch, validation, IMDb test and fresh-review accuracy, sentence-move results |
| `e7_settings.csv` | One row per setting: the run results averaged over its 3 seeds |
| `e7_fresh_comparison.csv` | For each model, the setting chosen on validation against no dropout, with bootstrap intervals |
| `e7_param_test.csv` | Fixed 50% dropout settings on the size-matched models, against no dropout |
| `e7_sentence_move.csv` | Results of moving the sentence, for each model and dropout setting |
| `sentence_move_items.csv` | The 2,000 items: the IMDb test index, the label, the sentence that was moved, its VADER score and its opinion-word counts |
| `fig3_fresh_reviews.png`, `fig4_size_matched.png`, `fig5_sentence_move.png` | Figures 3 to 5 of the report |

Accuracies and changes in probability are fractions between 0 and 1. The report gives them as percentages or percentage points.

`notebooks/imdb_dropout_confirmatory.ipynb` records the cells that produced these files, with their outputs. Its paths point to the original workspace, so it does not run top to bottom on another machine as it is. The trained weights (about 0.8 GB) are not included. Two of the 60 runs were trained again from scratch and gave identical results.
