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

Source: Benzinga headlines published on Kaggle as [dataset name] ([URL]). [How the 800 headlines were sampled: TODO, Uurdmandakh.]

External data: SentiFM (Jacobs et al., 2018) and EDT (Zhou et al., 2021). Their original files are not included here; `make_external.py` rebuilds `external_train.csv` from them.

## Environment

Python [3.x]. Exact package versions used for the reported runs:

```
[paste the output of: python print_versions.py]
```

`print_versions.py` prints the Python version, the versions of every package in `requirements.txt`, and the sentence-embedding model name. Run it in the environment that produced the results and paste its output above, or pin the same versions in `requirements.txt`.

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet')"
```

The embedding model `sentence-transformers/all-MiniLM-L6-v2` is downloaded on first use.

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
| Table 1, agreement (κ) | Computed by Uurdmandakh from the two double-annotated files (script not in this repo) |
| Table 2, dev results | `python score.py data/dev.csv results/pred_*_dev.csv`; rule rows from `run_experiment.py --baselines` |
| Table 3, test results | `results/test/summary_test.csv` and `results/test/summary_baselines_test.csv` |
| Table 4, per-label test F1 | `python score.py data/test.csv results/test/pred_ours_test.csv results/test/pred_ours_embed_test.csv` |
| Table 5, dev error groups | `python error_analysis.py --gold data/dev.csv --pred results/pred_ours_embed_dev.csv --other results/pred_ours_dev.csv --out results/errors`; the cause for each error was assigned by hand and is in `results/errors/dev_errors_main_system.csv` |
| Paired comparisons in Section 6 | `python score.py data/test.csv results/test/pred_ours_test.csv --compare results/test/pred_ours_embed_test.csv` (and the same on dev) |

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
