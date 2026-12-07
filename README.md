# Economic Event Detection in Company News

NLP final project (CSCI-UA.0469, Fall 2026), Team 9: Uurdmandakh Munkhbayar, Sophie Zhao, Syed Muhammad Gillani.

We classify company news headlines into eight event types (PRODUCT_LAUNCH, QUARTERLY_RESULTS, LEGAL, EXECUTIVE_CHANGE, MERGER_ACQUISITION, ANALYST_RATING, SHAREHOLDER_RETURN, OPERATIONS) or NONE. Train, dev and test contain different companies, so every score measures performance on unseen companies.

For a longer explanation of the project, see `NLP_Project_Plain_English_Guide.md`. For a critical review of the results, see `Project_Evaluation.md`.

## Files

| Path | What it is |
| --- | --- |
| `data/train.csv`, `data/dev.csv`, `data/test.csv` | Frozen splits: 500 / 200 / 100 headlines (10 / 5 / 5 companies) |
| `data/external_train.csv` | 1,400 SentiFM and EDT examples mapped to our labels (training only) |
| `data/label_mapping.csv` | Which SentiFM / EDT type maps to which of our labels |
| `data.py` | Loading, label handling, company-name masking, prediction writer |
| `baselines.py` | Most-frequent baseline and keyword rules (optionally with WordNet) |
| `classifier.py` | TF-IDF (word + char n-grams) one-vs-rest logistic regression / SVM |
| `embed_classifier.py` | all-MiniLM-L6-v2 sentence embeddings + one-vs-rest logistic regression |
| `make_external.py` | Builds `external_train.csv` from SentiFM and EDT |
| `tune.py` | Model selection on dev (setting "ours" only) |
| `run_experiment.py` | One dev run for one training setting |
| `score.py` | Per-label P/R/F1, macro/micro-F1, bootstrap 95% ranges, paired comparison |
| `run_test.py` | The single test run with all frozen models and both baselines |
| `error_analysis.py` | Error tables on dev |
| `results/` | Dev predictions, test predictions and summaries, error tables |

## How to reproduce

Install the requirements (Python 3):

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet')"
```

The embedding model downloads `sentence-transformers/all-MiniLM-L6-v2` on first use.

1. (Optional) Rebuild the external data. Needs the SentiFM JSON and, optionally, the EDT folder:

   ```bash
   python make_external.py --sentifm experiment_data.json --edt-dir EDT/Event_detection --out data/external_train.csv
   ```

2. Model selection on dev. This only reproduces the choice; the chosen settings are already frozen in `run_experiment.py` and `run_test.py`:

   ```bash
   python tune.py --train data/train.csv --dev data/dev.csv
   python tune.py --train data/train.csv --dev data/dev.csv --embed
   ```

3. Dev runs for the three training settings (repeat with `--model embed`). Prediction files are written to the current folder as `pred_<setting>[_embed]_dev.csv`; the copies we report are in `results/`.

   ```bash
   python run_experiment.py --setting ours --train data/train.csv --dev data/dev.csv --baselines
   python run_experiment.py --setting external --external data/external_train.csv --train data/train.csv --dev data/dev.csv
   python run_experiment.py --setting ours_plus_external --external data/external_train.csv --train data/train.csv --dev data/dev.csv
   ```

4. Score and compare dev predictions:

   ```bash
   python score.py data/dev.csv results/pred_ours_dev.csv results/pred_ours_embed_dev.csv
   python score.py data/dev.csv results/pred_ours_dev.csv --compare results/pred_ours_embed_dev.csv
   ```

5. Error analysis on dev:

   ```bash
   python error_analysis.py --gold data/dev.csv --pred results/pred_ours_embed_dev.csv --other results/pred_ours_dev.csv --out results/errors
   ```

6. The test run. This was done once, on 2026-12-07, and its outputs are in `results/test/`. Do not rerun it to tune anything.

   ```bash
   python run_test.py --test data/test.csv --train data/train.csv --external data/external_train.csv
   ```

## Main results

Test set, 100 headlines from five unseen companies (from `results/test/`):

| System | Macro-F1 (95% range) | Micro-F1 (95% range) |
| --- | --- | --- |
| Embeddings + LR, our data (main system) | 0.604 (0.461–0.678) | 0.837 (0.756–0.909) |
| TF-IDF + LR, our data | 0.424 (0.284–0.515) | 0.759 (0.657–0.854) |
| Keyword rules | 0.611 (0.374–0.699) | 0.667 (0.574–0.750) |
| Most frequent (NONE) | 0.000 | 0.000 |
| Human upper bound (mean of two annotators) | 0.922 | 0.933 |

## Known issues

These were found after the test run. They are left unfixed on purpose so that the code still produces the reported results, and they are described in the paper instead.

- **Masking of "Target".** `mask_company` protects "price target" only when it follows words like *raises* or *price*. In "CFRA Maintains Hold, $115 Target On Target", both mentions become `COMPANY`, so the price-target cue is lost. This affects only Target headlines, which are all in dev. A fix would add a pattern such as `\$[\d.]+\s+target` to `_PT` in `data.py`.
- **Broad keyword triggers.** Some triggers in `baselines.py` also match unrelated uses: `buy` matches "Buy rating" (tagged MERGER_ACQUISITION), `release` matches "press release", and `ceo` matches any CEO comment (EXECUTIVE_CHANGE precision 0.13 on test). The trigger lists were drafted while looking at the first 100 dev headlines, so dev scores for the rules are optimistic. They were frozen before the test run.
- **Dev scores are optimistic.** `tune.py` compares 30 TF-IDF settings and 5 embedding settings on the same 200 dev headlines, so dev numbers are slightly inflated. The test numbers are the ones to report.
- **Package versions are not pinned.** `requirements.txt` lists packages without versions. Pin the versions used for the reported runs (`pip freeze`) to make the results fully reproducible.
- **Annotation.** The second annotator's labels for the 150 double-annotated headlines were drafted with an LLM (Claude) using the same guidelines and then reviewed by the annotator. The agreement and upper-bound figures compare one manual and one LLM-assisted annotation.
