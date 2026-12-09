# Economic Event Detection in Company News

NLP final project (CSCI-UA.0469, Fall 2026), Team 9: Uurdmandakh Munkhbayar, Sophie Zhao, Syed Muhammad Gillani.

We classify company news headlines into eight event types (PRODUCT_LAUNCH, QUARTERLY_RESULTS, LEGAL, EXECUTIVE_CHANGE, MERGER_ACQUISITION, ANALYST_RATING, SHAREHOLDER_RETURN, OPERATIONS) or NONE. Train, dev and test contain different companies, so every score measures performance on companies the model has never seen.

For a longer explanation of the project, see `NLP_Project_Plain_English_Guide.md`. For a critical review of the results, see `Project_Evaluation.md`.

## Data

| File | Contents |
| --- | --- |
| `data/train.csv` | 500 headlines, 10 companies (frozen) |
| `data/dev.csv` | 200 headlines, 5 companies (frozen) |
| `data/test.csv` | 100 headlines, 5 companies (frozen, used once) |
| `data/external_train.csv` | 1,400 SentiFM and EDT examples mapped to our labels (training only) |
| `data/label_mapping.csv` | Which SentiFM / EDT type maps to which of our labels |

Source: Benzinga headlines from the Kaggle dataset *Massive Stock News Analysis DB for NLP Backtests* (https://www.kaggle.com/datasets/miguelaenlle/massive-stock-news-analysis-db-for-nlpbacktests). How the 800 headlines were sampled, and the scripts that do it, are described in `annotation/README.md`.

External data: SentiFM (Jacobs et al., 2018; https://github.com/GillesJ/sentivent-economic-event-detection) and EDT (Zhou et al., 2021; https://github.com/Zhihan1996/TradeTheEvent). Their original files are not included here; `make_external.py` rebuilds `external_train.csv` from them.

## Environment

Python 3.13.1 on macOS, CPU only. Exact package versions used for the reported runs (output of `python3 print_versions.py`; also pinned in `requirements.txt`):

```
python 3.13.1
pandas 2.2.3
numpy 2.5.0
scipy 1.17.0
scikit-learn 1.8.0
nltk not installed
sentence-transformers 6.3.0
torch 2.12.1
embedding model sentence-transformers/all-MiniLM-L6-v2
```

`requirements.txt` also pins `transformers==5.26.0`. `nltk` is only needed for the WordNet variant of the keyword rules, a dev-only baseline that was not used on test; it was not installed for the reported runs.

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet')"   # only for the WordNet keyword variant
```

The embedding model `sentence-transformers/all-MiniLM-L6-v2` is downloaded on first use (about 90 MB). The exact revision used, `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, is pinned in `embed_classifier.py`.

**On macOS, use `python3` instead of `python`** in all commands below (the default macOS install has no `python` command).

## Reproducing the paper

All settings were fixed on dev and are frozen in `run_experiment.py` and `run_test.py` (TF-IDF: logistic regression, C = 0.1, word + character n-grams; embeddings: C = 0.3). Logistic regression is deterministic, so rerunning the commands below gives the same predictions.

1. Model selection on dev (reproduces the choice; nothing needs to change afterwards):

   ```bash
   python tune.py --train data/train.csv --dev data/dev.csv
   python tune.py --train data/train.csv --dev data/dev.csv --embed
   ```

2. Dev runs for the three training settings. Repeat each with `--model embed`. Prediction files are written to the current folder as `pred_<setting>[_embed]_dev.csv`; the copies reported in the paper are in `results/`.

   ```bash
   python run_experiment.py --setting ours --train data/train.csv --dev data/dev.csv --baselines
   python run_experiment.py --setting external --external data/external_train.csv --train data/train.csv --dev data/dev.csv
   python run_experiment.py --setting ours_plus_external --external data/external_train.csv --train data/train.csv --dev data/dev.csv
   ```

3. The single test run. It was run once, on 2026-12-07, and its outputs are in `results/test/`. Do not rerun it to tune anything.

   ```bash
   python run_test.py --test data/test.csv --train data/train.csv --external data/external_train.csv
   ```

### Which command produces which table

| Paper | Source |
| --- | --- |
| Table 1, label counts | Counts of the label columns in `data/train.csv`, `data/dev.csv`, `data/test.csv` |
| Table 1, agreement (κ) | python agreement.py ../labels/double_150_labeled_Uurdmandakh.csv ../labels/double_150_syed.csv --key ../labels/double_150_key.csv, run from annotation/scripts/ (see annotation/README.md for the pilot, unsure-flag and upper-bound commands) |
| Table 2, dev results | `python score.py data/dev.csv results/pred_*_dev.csv`; rule rows from `run_experiment.py --baselines` |
| Table 3, test results | `results/test/summary_test.csv` and `results/test/summary_baselines_test.csv` |
| Table 4, per-label test F1 | `python score.py data/test.csv results/test/pred_keyword_rules_test.csv results/test/pred_most_frequent_test.csv results/test/pred_ours_test.csv results/test/pred_ours_embed_test.csv` |
| Table 5, dev error groups | `python error_analysis.py --gold data/dev.csv --pred results/pred_ours_embed_dev.csv --other results/pred_ours_dev.csv --out results/errors`; the cause for each error was assigned by hand and is in `results/errors/dev_errors_main_system.csv` |
| Paired comparisons in Section 6 | `python score.py data/test.csv results/test/pred_ours_test.csv --compare results/test/pred_ours_embed_test.csv` (and the same on dev) |
| Six-type macro-F1 and paired comparison in Section 7.2 | python score_six_labels.py |

## Main results

Test set, 100 headlines from five unseen companies:

| System | Macro-F1 (95% range) | Micro-F1 (95% range) |
| --- | --- | --- |
| Embeddings + LR, our data (main system) | 0.604 (0.461–0.678) | 0.837 (0.756–0.909) |
| TF-IDF + LR, our data | 0.424 (0.284–0.515) | 0.759 (0.657–0.854) |
| Keyword rules | 0.611 (0.374–0.699) | 0.667 (0.574–0.750) |
| Most frequent (NONE) | 0.000 | 0.000 |
| Human upper bound (mean of two annotators) | 0.922 | 0.933 |

## Known issues in the code

These were found after the test run and are left unfixed on purpose, so that the code still produces the reported results.

- **Masking of "Target".** `mask_company` in `data.py` protects "price target" only after words such as *raises* or *price*. In "CFRA Maintains Hold, $115 Target On Target", both mentions become `COMPANY`. Only Target headlines are affected, and they are all in dev. A fix would add a pattern such as `\$[\d.]+\s+target` to `_PT`.
- **Broad keyword triggers.** Some triggers in `baselines.py` also match unrelated uses: `buy` matches "Buy rating", `release` matches "press release", and `ceo` matches any CEO comment. The lists were drafted while reading the first 100 dev headlines (so dev scores for the rules are optimistic) and frozen before the test run.
- **Dev scores are slightly optimistic.** `tune.py` compares 30 TF-IDF and 5 embedding settings on the same 200 dev headlines. The test scores are the ones to report.
