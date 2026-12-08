# Annotation: sampling, double annotation and agreement

This folder shows how the 800 headlines were chosen and how the agreement numbers and the human upper bound in the paper were computed. The frozen splits themselves are in `../data/`.

## 1. Source data

Benzinga headlines from the Kaggle dataset *Massive Stock News Analysis DB for NLP Backtests* (Miguel Aenlle): https://www.kaggle.com/datasets/miguelaenlle/massive-stock-news-analysis-db-for-nlpbacktests. We used `raw_analyst_ratings.csv` and `raw_partner_headlines.csv`. They are not included here because of their size; download them from Kaggle.

## 2. Sampling (`sampling/`)

| Step | Script | What it does |
| --- | --- | --- |
| 1 | `sample_headlines.py` | Keeps only headlines that name the company (by name or ticker), and drops those where the company only appears as the firm issuing a rating on someone else. Removes exact duplicates and near-duplicates (word-overlap Jaccard ≥ 0.8). Fills 4 slots per sector (2 train, 1 dev, 1 test), each with a first-choice company and backups fixed in advance. A backup is used only when the first choice has fewer than 20 usable headlines (see `company_choices.txt`). Samples 20 headlines per company with seed 42, giving 400 headlines. |
| 2 | `make_round_files.py` | Splits the 400 into the labeling files: the 30-headline pilot, `double_150` (all 100 test + 5 per train company), `solo_dev_100` and `solo_train_120`. Rows are shuffled and the split column is hidden, so the second annotator could not tell test rows from training rows. |
| 3 | `extend_sample.py` | Adds 400 more headlines by continuing the same seed-42 order for each company (30 more per train company, 20 per dev company). Test companies get none, so the test set stays the 100 double-annotated headlines. |
| 4 | `top_up.py` | Target had only 8 more usable headlines, so the 12 missing slots went to the other four dev companies (3 each). Two duplicates (#618, #782) were replaced from the same company. This is why dev has 43 headlines for four companies and 28 for Target. |

Final sizes: train 500 (10 companies × 50), dev 200, test 100 (5 companies × 20).

## 3. Guidelines

`annotation_guidelines_v3.pdf` is the final version (v3, December 1), with the label definitions, the general rules for borderline cases and a change log of every rule change since the first draft.

## 4. Labels (`labels/`)

| File | Contents |
| --- | --- |
| `pilot_uurdmandakh.csv`, `pilot_syed.csv` | Both annotators' independent pilot labels (30 training headlines). The label SUPPLY_CHAIN is renamed OPERATIONS in these copies so the scripts run. |
| `pilot_final.csv` | Agreed pilot labels after discussion (guidelines v2) |
| `double_150_labeled_Uurdmandakh.csv`, `double_150_syed.csv` | Both annotators' original, independent labels on the 150 double-annotated headlines, before adjudication (guidelines v3) |
| `double_150_key.csv` | Which of the 150 are test (100) and which are train (50) |

The adjudicated labels are the gold labels in `../data/test.csv` and `../data/train.csv`.

## 5. Reproducing the numbers in the paper

From inside `scripts/`:

```bash
# Pilot: 24/30 identical, mean kappa 0.644 over the six event types that occur
python agreement.py ../labels/pilot_uurdmandakh.csv ../labels/pilot_syed.csv

# Main round: 131/150 identical, mean kappa 0.785 (0.835 on test), per-label kappa in Table 1
python agreement.py ../labels/double_150_labeled_Uurdmandakh.csv ../labels/double_150_syed.csv --key ../labels/double_150_key.csv

# Unsure flags: 39 flagged headlines, 69% vs 94% identical, 12 of 19 disagreements on flagged rows
python unsure_split.py ../labels/double_150_labeled_Uurdmandakh.csv ../labels/double_150_syed.csv

# Label counts and human upper bound: macro-F1 0.961 and 0.884, mean 0.922 (micro-F1 0.933)
python stats_and_upper_bound.py ../../data ../labels stats.md
```

`agreement.py` and `stats_and_upper_bound.py` need only the Python standard library. `unsure_split.py` needs pandas and numpy.
