# Project review — multi-label event classification of company headlines

Reviewed 2026-12-01. Read-only pass over the code and the one data file present. No changes made to any source file.

**Task recap.** Multi-label classification of company headlines into 8 event types or NONE, scored by macro-F1. Splits are by company, so test companies never appear in training: 10 train companies, 5 dev, 5 test (test run once, at the end).

---

## 1. What's on disk

| File | Role | State |
|---|---|---|
| `data.py` | loading, 8-label set, COMPANY masking | works |
| `baselines.py` | Tier 1: MostFrequent + KeywordRules (+WordNet) | works except WordNet |
| `classifier.py` | Tier 2: OvR logreg/LinearSVC on word(1,2) + char_wb(2,5) TF-IDF | works |
| `score.py` | per-label P/R/F1, macro (all-8 and supported-only), micro | works |
| `run_dev.py` | driver, with a LOCO fallback when no `--train` | works |
| `solo_dev_100_labeled.csv` | 100 headlines, 5 companies × 20 | only data file present |

Smoke test run: `python3 run_dev.py --dev solo_dev_100_labeled.csv`

Tier 1a keyword rules on dev:

```
                    precision  recall     f1  support
PRODUCT_LAUNCH          0.000   0.000  0.000        0
QUARTERLY_RESULTS       0.526   0.909  0.667       11
LEGAL                   1.000   1.000  1.000        1
EXECUTIVE_CHANGE        0.250   1.000  0.400        1
MERGER_ACQUISITION      0.062   0.250  0.100        4
ANALYST_RATING          1.000   0.867  0.929       15
SHAREHOLDER_RETURN      1.000   1.000  1.000        3
OPERATIONS              0.857   0.750  0.800        8

macro-F1 (all 8) 0.612 | macro-F1 (7 supported) 0.699 | micro-F1 0.660
```

Tier 1b crashed: `nltk` is not installed in this environment.

---

## 2. The data reality

100 rows, 5 companies × 20 each (Bank of America, ConocoPhillips, Merck, Nvidia, Target), dated 2009-09-21 to 2020-06-11.

Label counts:

```
NONE                58      ANALYST_RATING      15
QUARTERLY_RESULTS   11      OPERATIONS           8
MERGER_ACQUISITION   4      SHAREHOLDER_RETURN   3
LEGAL                1      EXECUTIVE_CHANGE     1
PRODUCT_LAUNCH       0
```

Label cardinality: 58 rows with no label, 41 with exactly one, 1 with two. The `NONE` column agrees with "all eight zeros" on 100/100 rows. 14 rows are flagged `unsure`; 80 carry annotator notes.

**Missing data.** There is no `train.csv` (10 companies), no test file, and no mapped SentiFM/EDT file. Tier 2 therefore cannot be run for real yet — only the leave-one-company-out smoke path inside dev, whose numbers `run_dev.py` itself warns are not reportable.

---

## 3. Things that will bite

### 3.1 Macro-F1 is hostage to three labels
LEGAL and EXECUTIVE_CHANGE have one gold example each on dev; PRODUCT_LAUNCH has zero. One headline flipping moves macro-F1 by roughly 0.06. If the test split's 5 companies are similarly sparse, the headline number is mostly noise. This is the single biggest threat to the project, and it is a data-collection problem rather than a modeling one.

### 3.2 A zero-support label scores 0, not 1
`score.py` uses `zero_division=0`, so correctly predicting nothing for PRODUCT_LAUNCH earns F1 = 0 and caps `macro_f1_all8` at 0.875. Reporting both `macro_f1_all8` and `macro_f1_supported` is the right call — but one of them should be fixed as *the* headline metric now, and not switched after seeing test numbers.

### 3.3 External data won't be masked
SentiFM/EDT CSVs won't carry `company`/`ticker` columns, so `mask_company` receives empty names and leaves raw company names in the text. The corpus says `COMPANY` while the external data says `Pfizer` — a vocabulary mismatch that blunts exactly the comparison Tier 2 is built around. Fixing this needs a company list or an NER pass over the external text.

### 3.4 `ALIASES` only covers the 5 dev companies
`data.py:20` lists aliases for the dev companies only. Train's 10 and test's 5 fall back to exact name + ticker, so "BofA"-style variants go unmasked for them. Adding aliases uses no label information, so it is legitimate — but it must happen *before* the one-shot test run.

### 3.5 WordNet expansion will probably hurt
`wordnet_expand` pulls every lemma of every synset with no POS filter and no sense selection. `fine` expands to "all right"/"o.k."; `order`, `buy`, `stake`, and `results` are similarly polysemous. Expect Tier 1b to land well below Tier 1a. That is a perfectly reportable finding — worth running deliberately (and perhaps alongside a POS-restricted variant) rather than discovering it by accident.

### 3.6 No thresholds, no scores
Tier 2 calls `.predict()` at the default cutoff. For rare labels under macro-F1, per-label threshold tuning on dev is usually the largest single gain available. `LinearSVC` also exposes no probabilities, which blocks the planned Tier 3 ensemble.

### 3.7 `unsure` and `notes` are unused
Neither column is read anywhere. The filename `solo_dev_100_labeled.csv` also implies a single annotator; a double-annotated subset with agreement numbers is standard for a report of this kind. A sensitivity check that drops the 14 `unsure` rows would be cheap and informative.

### 3.8 Minor
- `classifier.py:19` — word vectorizer uses `min_df=1`, heavy overfitting risk on a small train set.
- `run_dev.py:50` — `--extra` is reloaded once per model instead of once.
- `data.py:16` — the OPERATIONS vs SUPPLY_CHAIN TODO is still open; renaming that label silently breaks wide-format detection in `load_split`.
- Results print to stdout only — no run log, no seed. Worth a CSV/JSON of runs for the writeup.

---

## 4. Candidate next steps

- Install `nltk` + `wordnet` so Tier 1b runs at all.
- Build `train.csv` (10 companies) — and consider oversampling the rare event types during collection, which directly addresses 3.1.
- Decide and freeze the headline metric (3.2).
- Mask external data before the "+SentiFM/EDT" comparison (3.3).
- Extend `ALIASES` to all 20 companies before the test run (3.4).
- Add per-label threshold tuning on dev, and switch to probability/decision scores (3.6).
