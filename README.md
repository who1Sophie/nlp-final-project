# Company Event Detection from News Headlines

Classify a one-line company news headline into 8 event types (or NONE), and test whether it works on **companies the model has never seen**. Train, dev and test use different companies.

For a plain-English explanation of the whole project, see `NLP_Project_Plain_English_Guide.md`. For an assessment of strengths and limitations, see `Project_Evaluation.md`.

## Setup

```bash
pip install -r requirements.txt
```

Python 3.13, CPU only. The first run of the embedding model downloads `sentence-transformers/all-MiniLM-L6-v2` (about 90 MB; the exact revision is pinned in `embed_classifier.py`).

## Data (`data/`)

| File | Contents |
| --- | --- |
| `train.csv` | 500 headlines, 10 companies |
| `dev.csv` | 200 headlines, 5 other companies |
| `test.csv` | 100 headlines, 5 further companies (used once, 2026-12-07) |
| `external_train.csv` | 1,400 SentiFM/EDT rows mapped to 4 of our labels (built with `make_external.py`) |
| `label_mapping.csv` | Which source types became which of our labels |

## Run order

All commands are run from the project folder. Settings are frozen; nothing below should be re-tuned.

```bash
# 1. (Already done) Choose settings on dev, training on train only
python3 tune.py --train data/train.csv --dev data/dev.csv            # TF-IDF: 30 settings -> logreg C=0.1 both
python3 tune.py --train data/train.csv --dev data/dev.csv --embed    # embeddings: 5 C values -> C=0.3

# 2. Dev experiments: settings ours / external / ours_plus_external, for each model
python3 run_experiment.py --setting ours --train data/train.csv --dev data/dev.csv --baselines
python3 run_experiment.py --setting external --external data/external_train.csv --train data/train.csv --dev data/dev.csv
python3 run_experiment.py --setting ours_plus_external --external data/external_train.csv --train data/train.csv --dev data/dev.csv
#    add --model embed to any of these for the embedding model
mv pred_*_dev.csv results/

# 3. Score prediction files, with bootstrap 95% ranges
python3 score.py data/dev.csv results/pred_ours_dev.csv results/pred_ours_embed_dev.csv
python3 score.py data/dev.csv results/pred_ours_dev.csv --compare results/pred_ours_embed_dev.csv

# 4. Error analysis on dev
python3 error_analysis.py --gold data/dev.csv --pred results/pred_ours_embed_dev.csv --other results/pred_ours_dev.csv --out results/errors

# 5. (Already done, ONCE) The test run: six frozen models + two baselines
python3 run_test.py --test data/test.csv --train data/train.csv --external data/external_train.csv
```

Do not re-run step 5. The models were run on test on 2026-12-07; the baselines were added afterwards with `--baselines-only`, without re-running the models.

## Code

| File | Purpose |
| --- | --- |
| `data.py` | Loading, labels, company-name masking, writing prediction files |
| `baselines.py` | Most-frequent and keyword-rule baselines |
| `classifier.py` | TF-IDF + logistic regression (one-vs-rest) |
| `embed_classifier.py` | Sentence embeddings + logistic regression (main system) |
| `tune.py` | Setting selection on dev |
| `run_experiment.py` | Dev experiments |
| `run_test.py` | The single test run |
| `score.py` | Per-label P/R/F1, macro/micro-F1, bootstrap ranges |
| `error_analysis.py` | Error tables |
| `make_external.py` | Builds `external_train.csv` from SentiFM/EDT |

## Results

`results/` holds dev predictions, `results/errors/` the error tables, and `results/test/` the test predictions and summaries. Main system on test (embeddings, setting ours): macro-F1 0.604, micro-F1 0.837. Keyword rules: 0.611 / 0.667. Human upper bound: 0.922 macro-F1. Details and caveats are in section 7b of the guide.

## Known issues

- Masking: "$115 Target On Target" becomes "$115 COMPANY On COMPANY" (the price-target cue is lost). Affects 1 dev headline and no test headlines; left unfixed so the reported results stay reproducible.
