# NLP Final Project: A Plain-English Guide

## 1. The big picture in one minute

**Natural language processing (NLP)** means teaching a computer to work with human language. Our project is about one narrow task:

> Read a one-line news headline about a company and decide what *kind of event* it reports.

For example:

- "Bank of America raises dividend, announces $12B share buyback" → **SHAREHOLDER_RETURN**
- "Morgan Stanley maintains Equal-Weight, raises price target" → **ANALYST_RATING**
- "Company reports strong quarter, beats estimates" → **QUARTERLY_RESULTS**
- A headline that is just commentary or a stock tip → **NONE** (no event)

The research question is the interesting part: **does the system still work on companies it has never seen before?** If it only works on companies it studied, it learned company names, not what events look like. So we deliberately train on some companies and test on completely different ones.

## 2. Words you will keep seeing

| Word        | Plain meaning                                                                                                             |
| ----------- | ------------------------------------------------------------------------------------------------------------------------- |
| Headline    | One line of news text. It is the input to the system.                                                                     |
| Label       | The correct answer for a headline, written by a human (e.g. LEGAL).                                                       |
| Event type  | One of the 8 categories we care about (see section 4).                                                                    |
| NONE        | Not a label of its own: it means "none of the 8 event types applies".                                                     |
| Multi-label | A headline can have more than one label, e.g. a lawsuit about an acquisition. Rare in our data.                           |
| Model       | A program that learns patterns from labeled examples, then guesses labels for new headlines.                              |
| Training    | Showing the model labeled examples so it can learn.                                                                       |
| Train set   | The headlines the model learns from.                                                                                      |
| Dev set     | Headlines used to check and compare models while we build. We may look at it as often as we like, but never train on it.  |
| Test set    | The final exam. Run **once**, at the end. Nobody looks at it before.                                                |
| Baseline    | A simple method used as a yardstick. A fancy model is only impressive if it beats it.                                     |
| Features    | The numbers a model sees instead of raw words (see TF-IDF below).                                                         |
| TF-IDF      | A way to turn text into numbers: words that are distinctive for a headline get higher weight, very common words get less. |
| Masking     | Replacing the company's name with the word COMPANY, so the model cannot just memorize "Pfizer headlines are about drugs". |
| Precision   | Of the headlines the model tagged with a label, what fraction were right.                                                 |
| Recall      | Of the headlines that really have the label, what fraction the model found.                                               |
| F1          | One number combining precision and recall (0 = useless, 1 = perfect).                                                     |
| Macro-F1    | Average F1 across the 8 labels, counting every label equally. Rare labels matter as much as common ones. Our main score.  |
| Micro-F1    | F1 computed over all predictions pooled together. Dominated by common labels.                                             |
| Support     | How many real examples of a label exist in a file.                                                                        |

## 3. The whole project as a pipeline

| Step | What happens                                                                                         | Who                               | Status                                                          |
| ---- | ---------------------------------------------------------------------------------------------------- | --------------------------------- | --------------------------------------------------------------- |
| 1    | Collect headlines and split them **by company** into train, dev and test                       | Teammate (Uurdmandakh)            | Done                                                            |
| 2    | Humans label every headline with the 8 event types or NONE                                           | Teammates (per the proposal)      | Done, labels frozen                                             |
| 3    | Get extra labeled headlines from outside datasets (SentiFM and EDT) and convert them to our 8 labels | Teammate                          | Done: `data/external_train.csv` + `data/label_mapping.csv`  |
| 4    | Mask company names and turn headlines into numbers                                                   | You (code written with Claude)    | Done                                                            |
| 5    | Build baselines (simple yardsticks)                                                                  | You (code written with Claude)    | Done                                                            |
| 6    | Train the main classifier, choose settings on dev                                                    | You (code written with Claude)    | Done for experiment (a)                                         |
| 7    | Run the three experiments (a), (b), (c) and send prediction files                                    | You                               | All three run; files in `results/`. (b) and (c) still to send |
| 8    | Score the predictions and record them in `results_dev.md`                                          | Teammate                          | Waiting on your (b) and (c) files                               |
| 9    | Optional stronger model: a transformer (BERT-style) | You | Light version done (sentence embeddings); full fine-tuning not started |
| 10   | Error analysis: look at what the models get wrong                                                    | Teammate (Syed, per the proposal) | Later                                                           |
| 11   | Run the test set once, together; write the paper | Whole team | Test run done (2026-12-07); paper next |

A diagram of this flow is at the end of this document.

## 4. Data: what we need and what we have

### What the data looks like

Every row is one headline with its company, date and answer key. The answer is one 0/1 column per label.

The 8 event types: `PRODUCT_LAUNCH`, `QUARTERLY_RESULTS`, `LEGAL`, `EXECUTIVE_CHANGE`, `MERGER_ACQUISITION`, `ANALYST_RATING`, `SHAREHOLDER_RETURN`, `OPERATIONS`.

### What we need vs what we have

| Data                                                   | What it is for                                        | Do we have it?                                                   |
| ------------------------------------------------------ | ----------------------------------------------------- | ---------------------------------------------------------------- |
| `train.csv`                                          | The model learns from it                              | Yes: 500 headlines, 10 companies (50 each)                       |
| `dev.csv`                                            | Compare models, choose settings                       | Yes: 200 headlines, 5 other companies (BAC, COP, MRK, NVDA, TGT) |
| `test.csv` | Final exam, run once | Yes: `data/test.csv`, 100 headlines, 5 unseen companies (BP, Intel, Morgan Stanley, Starbucks, UnitedHealth Group). Used once on 2026-12-07 |
| External data (SentiFM/EDT, converted to our 8 labels) | Extra training examples, to see if outside data helps | Yes: `external_train.csv`, 1,400 rows (see below)              |

The train and dev companies do not overlap, and no headline appears in both files. That is correct and is what lets us measure performance on unseen companies.

### How many examples of each label

| Label              | In train | In dev |
| ------------------ | -------- | ------ |
| NONE (no event)    | 279      | 118    |
| QUARTERLY_RESULTS  | 67       | 20     |
| ANALYST_RATING     | 64       | 36     |
| MERGER_ACQUISITION | 27       | 8      |
| OPERATIONS         | 27       | 9      |
| LEGAL              | 24       | 3      |
| PRODUCT_LAUNCH     | 6        | 2      |
| SHAREHOLDER_RETURN | 5        | 4      |
| EXECUTIVE_CHANGE   | 1        | 1      |

**Why this matters:** some labels are very rare. A model cannot learn what an EXECUTIVE_CHANGE headline looks like from a single example, and in dev a single right or wrong guess changes that label's score from 0 to 1. This is why macro-F1 will jump around, and it is the most important thing to discuss in the report.

### The external data (`data/external_train.csv`)

- **1,400 rows:** 1,022 from SentiFM (sentences from FT articles) and 378 from EDT (press-release titles, chosen because they look most like our headlines).
- **Same layout as our prediction files:** `id,date,sentence,labels,source`.
- **Only 4 of our 8 labels are covered:** SHAREHOLDER_RETURN 549, MERGER_ACQUISITION 315, ANALYST_RATING 281, QUARTERLY_RESULTS 267. LEGAL, PRODUCT_LAUNCH, EXECUTIVE_CHANGE and OPERATIONS have no external examples.
- **Only rows with an event are included.** The "no event" sentences were dropped, because those datasets have no LEGAL, PRODUCT_LAUNCH, EXECUTIVE_CHANGE or OPERATIONS type. A lawsuit sentence there would count as "no event", which would teach our model the wrong thing. As a result, a model trained on external data alone almost never predicts NONE.
- **Company names are replaced with COMPANY** wherever possible.
- **`data/label_mapping.csv`** lists which source types became which of our labels, and which were dropped and why. For example, SentiFM "Profit" was dropped because many of those sentences are forecasts, not reported results. EDT "Dividend Cut" was counted as SHAREHOLDER_RETURN.

## 5. Code and models: what they are and what they do

All code is in a folder called `event_detection`. It is plain Python.

| File                  | What it does                                                                                                                          |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| `data.py`           | Reads the CSV files, builds the answer matrix, masks company names, and writes prediction files in the format your teammate asked for |
| `baselines.py`      | Two simple yardsticks (below)                                                                                                         |
| `classifier.py`     | The main model (below)                                                                                                                |
| `score.py` | Computes precision, recall, F1 for each label, plus macro-F1 and micro-F1, with bootstrap 95% ranges. Can be run directly on prediction files (see section 7) |
| `embed_classifier.py` | The light tier-3 model: sentence embeddings + logistic regression |
| `error_analysis.py` | Lists every dev headline a model got wrong, by error type and by label, and where two models disagree. Writes CSVs to `results/errors/` |
| `run_test.py` | **The test run.** Trains all six frozen models (TF-IDF and embeddings × ours / external / ours plus external) and predicts the test file. Run once, with the team |
| `tune.py` | Tries 30 TF-IDF model settings and shows which scores best on dev; `--embed` tries 5 C values for the embedding model |
| `run_experiment.py` | Runs one of the three experiments and writes `pred_<setting>_dev.csv` (or `pred_<setting>_embed_dev.csv` with `--model embed`) |

### The three levels of model ("tiers" in your proposal)

| Tier | Model                                             | In plain words                                                                                                                                                              | Status      |
| ---- | ------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------- |
| 1    | Most-frequent baseline                            | Always answers the most common thing in the train set, which is NONE. A model that cannot beat this is useless.                                                             | Done        |
| 1    | Keyword rules                                     | If a headline contains words like "dividend" or "lawsuit", give that label. Hand-written, no learning. Optionally add synonyms from WordNet, a dictionary of related words. | Done        |
| 2    | Linear classifier (logistic regression) on TF-IDF | Learns which words and letter patterns go with which label. One small yes/no classifier per label ("one-vs-rest"), so a headline can receive zero, one or several labels.   | Done        |
| 3 (light) | Sentence embeddings + logistic regression | A small pretrained language model (all-MiniLM-L6-v2) turns each headline into 384 numbers that capture its meaning; then the same one-yes/no-per-label logistic regression is trained on them. The language model is not fine-tuned, so it runs on a laptop in about a minute. | Done |
| 3 (full) | Transformer (BERT-style), fine-tuned | A pretrained language model fine-tuned on our headlines. Understands context better, needs a GPU (e.g. Colab). | Not started |

### The setting we chose

Logistic regression, regularization strength C=0.1, features from words and letter groups together, company names masked. We tried 30 combinations on dev. The top scores were within noise of each other, so we picked the one that matches your proposal. **The same setting must be used for all three experiments.**

## 6. The three experiments your teammate asked for

All use the same model and settings. Only the training data changes.

| Setting                | Trained on                          | Needs the external data? | Status                                            |
| ---------------------- | ----------------------------------- | ------------------------ | ------------------------------------------------- |
| (a) ours               | `train.csv` only                  | No                       | Done: `results/pred_ours_dev.csv`               |
| (b) external           | the converted SentiFM/EDT data only | Yes                      | Done: `results/pred_external_dev.csv`           |
| (c) ours plus external | `train.csv` + the external data   | Yes                      | Done: `results/pred_ours_plus_external_dev.csv` |

The main comparison is **(a) vs. (c)**. Setting (b) is expected to do badly, because it never saw a "no event" example.

### How to run them (VS Code)

Open the `event_detection` folder in VS Code, open the terminal (View → Terminal), and run:

```bash
python3 run_experiment.py --setting ours --train data/train.csv --dev data/dev.csv
python3 run_experiment.py --setting external --external data/external_train.csv --train data/train.csv --dev data/dev.csv
python3 run_experiment.py --setting ours_plus_external --external data/external_train.csv --train data/train.csv --dev data/dev.csv
mv pred_*_dev.csv results/
```

Each command prints the score table and saves `pred_<setting>_dev.csv` in the folder you ran it from. The last line moves the files into `results/`. All three use the frozen setting (logreg, C=0.1, both); only the training data changes.

The question being answered: **does adding outside data help on companies the model has never seen?**

For each setting you send a file named `pred_<setting>_dev.csv` with four columns (`id`, `date`, `sentence`, `labels`) and one row for each of the 200 dev ids. Labels are separated by semicolons, and NONE means no event. Your teammate scores them and adds them to `results_dev.md`. You also send her `score.py` so she can check that you get the same numbers.

## 7. Results so far (dev set)

### Experiment (a) and the baselines

| Method                           | Macro-F1 | Micro-F1 |
| -------------------------------- | -------- | -------- |
| Most frequent                    | 0.000    | 0.000    |
| Keyword rules                    | 0.580    | 0.657    |
| Keyword rules + WordNet          | 0.495    | 0.487    |
| Logistic regression (our choice) | 0.474    | 0.753    |

How to read this:

- The linear model is best at getting most headlines right overall (micro-F1 0.753), but the keyword rules win on macro-F1 because they fire on rare labels the model never learned.
- The model scores 0 on OPERATIONS, PRODUCT_LAUNCH and EXECUTIVE_CHANGE. It has few or no training examples of them.
- It does well on ANALYST_RATING (0.90), QUARTERLY_RESULTS (0.76), LEGAL (0.80) and MERGER_ACQUISITION (0.67).
- WordNet synonyms made the keyword rules worse. Words like "order" and "contract" pull in unrelated headlines. This is a useful finding for the paper.
- The keyword rules were written after looking at the first 100 dev headlines, so their score on that part was optimistic. The new 100 dev rows are a fairer test, and the score dropped there.
- Treat all of these numbers as rough. With rare labels, one headline can move a score a lot.

### Experiments (a), (b), (c): does external data help?

| Setting             | Macro-F1 | Micro-F1 | Headlines predicted NONE (out of 200; true NONE = 118) |
| ------------------- | -------- | -------- | ------------------------------------------------------ |
| (a) ours            | 0.474    | 0.753    | 137                                                    |
| (b) external        | 0.186    | 0.335    | 42                                                     |
| (c) ours + external | 0.481    | 0.690    | 115                                                    |

F1 per label:

| Label              | Dev support | (a) ours | (b) external | (c) ours + external |
| ------------------ | ----------- | -------- | ------------ | ------------------- |
| PRODUCT_LAUNCH     | 2           | 0.000    | 0.000        | 0.000               |
| QUARTERLY_RESULTS  | 20          | 0.762    | 0.091        | 0.737               |
| LEGAL              | 3           | 0.800    | 0.000        | 1.000               |
| EXECUTIVE_CHANGE   | 1           | 0.000    | 0.000        | 0.000               |
| MERGER_ACQUISITION | 8           | 0.667    | 0.122        | 0.400               |
| ANALYST_RATING     | 36          | 0.899    | 0.744        | 0.853               |
| SHAREHOLDER_RETURN | 4           | 0.667    | 0.533        | 0.857               |
| OPERATIONS         | 9           | 0.000    | 0.000        | 0.000               |

How to read this:

- **(a) vs. (c), the main comparison:** macro-F1 went up by only 0.007, which is within noise on this dev set. Micro-F1 went down by 0.063. The fair summary: **adding external data gave no clear gain on macro-F1 and a loss on micro-F1.**
- **What got better:** SHAREHOLDER_RETURN (0.667 → 0.857; recall rose from 2 of 4 to 3 of 4), the label with the most external examples. LEGAL (0.800 → 1.000) is a single extra correct headline out of 3, so it is mostly noise; there is no external LEGAL data.
- **What got worse:** MERGER_ACQUISITION dropped from 0.667 to 0.400, because precision fell from 1.00 to 0.27. ANALYST_RATING and QUARTERLY_RESULTS dropped slightly. The external data has no "no event" rows, so it pushes the model to tag more headlines as events (115 predicted NONE instead of 137).
- **(b) on its own:** as expected, it rarely predicts NONE (42 of 200, against 118 true NONE). MERGER_ACQUISITION fires on many headlines (precision 0.065). ANALYST_RATING transfers fairly well (0.744), probably because analyst language is similar everywhere.
- **The four labels with no external data** (PRODUCT_LAUNCH, EXECUTIVE_CHANGE, OPERATIONS, and LEGAL) gain nothing real, so the external data cannot fix our weakest labels.
- **A possible reason M&A got worse:** FT sentences and press-release titles are written differently from our headlines (domain shift). Error analysis on the new false M&A predictions would show whether this is true. This is a good point for the paper.

### Light tier 3: sentence embeddings (dev)

Chosen the same way as the TF-IDF model: trained on `train.csv` only, C picked by macro-F1 on dev (C=0.3, from 0.1 / 0.3 / 1 / 3 / 10; all five scored 0.54–0.59 macro-F1). Then frozen for all three settings. Files: `results/pred_<setting>_embed_dev.csv`.

| Setting | TF-IDF macro / micro | Embeddings macro / micro |
| --- | --- | --- |
| (a) ours | 0.474 / 0.753 | **0.591** / 0.704 |
| (b) external | 0.186 / 0.335 | 0.262 / 0.427 |
| (c) ours + external | 0.481 / 0.690 | 0.461 / 0.575 |

How to read this:

- **Embeddings beat TF-IDF on macro-F1 in setting (a)** (0.591 vs 0.474). A bootstrap check (resampling dev 2,000 times) puts the embeddings ahead in 98% of resamples, so this gain is probably real, not luck.
- **Why:** the embedding model already knows what words mean from pretraining. It now finds rare labels TF-IDF missed: OPERATIONS 0.000 → 0.500, PRODUCT_LAUNCH 0.000 → 0.235, SHAREHOLDER_RETURN 0.667 → 1.000. EXECUTIVE_CHANGE is still 0 (1 training example).
- **The cost:** it tags more headlines as events (94 predicted NONE vs 137 for TF-IDF; true NONE = 118). Precision drops for MERGER_ACQUISITION (0.31) and PRODUCT_LAUNCH (0.13), so micro-F1 is a little lower (0.704 vs 0.753; embeddings ahead in only 14% of resamples).
- **External data hurts the embedding model more clearly:** (a) 0.591 → (c) 0.461. Same reason as before: no "no event" rows, so the model over-predicts events.
- **Where the macro-F1 gap comes from:** most of it is 8 headlines in 3 rare labels: OPERATIONS (4 more found), SHAREHOLDER_RETURN (2) and PRODUCT_LAUNCH (2). MERGER_ACQUISITION actually got worse.
- **Why we picked embeddings even though micro-F1 was lower on dev:** macro-F1 was agreed in advance as the main score, because it counts every label equally and our research question is about all 8 event types, including the rare ones. Micro-F1 is dominated by NONE and the two common labels. (On test, embeddings won on both scores.)
- **Caveat:** settings were chosen on the same 200 dev headlines they are scored on (30 TF-IDF settings, 5 embedding settings), so dev numbers are optimistic for both models. The test numbers (section 7b) are the headline result.

To run it:

```bash
python3 run_experiment.py --model embed --setting ours --train data/train.csv --dev data/dev.csv
```

For (b) and (c), add `--external data/external_train.csv` and change `--setting`, as in section 6. The first run downloads the small model (about 90 MB).

### How sure are these numbers? (bootstrap 95% ranges)

`score.py` now resamples the 200 dev headlines 2,000 times and reports the range the score falls in 95% of the time. Wide ranges mean "could easily be different on other headlines".

| Prediction file | Macro-F1 | 95% range | Micro-F1 | 95% range |
| --- | --- | --- | --- | --- |
| TF-IDF (a) ours | 0.474 | 0.316–0.548 | 0.753 | 0.667–0.828 |
| TF-IDF (b) external | 0.186 | 0.133–0.230 | 0.335 | 0.255–0.411 |
| TF-IDF (c) ours + external | 0.481 | 0.347–0.525 | 0.690 | 0.599–0.769 |
| Embeddings (a) ours | 0.591 | 0.474–0.654 | 0.704 | 0.625–0.770 |
| Embeddings (b) external | 0.262 | 0.182–0.310 | 0.427 | 0.354–0.504 |
| Embeddings (c) ours + external | 0.461 | 0.356–0.528 | 0.575 | 0.490–0.650 |

The single-file ranges overlap a lot, so to compare two models use the **paired** comparison (same resampled headlines for both). Embeddings (a) vs TF-IDF (a): macro-F1 difference +0.005 to +0.274, embeddings better in 98% of resamples; micro-F1 difference −0.137 to +0.044, embeddings better in only 14%.

The macro-F1 ranges are lopsided (the score sits near the top of its range), because many resamples contain zero examples of a rare label, which then scores 0.

```bash
# scores + ranges for any number of files
python3 score.py data/dev.csv results/pred_ours_dev.csv results/pred_ours_embed_dev.csv
# head-to-head comparison of two files
python3 score.py data/dev.csv results/pred_ours_dev.csv --compare results/pred_ours_embed_dev.csv
```

### Error analysis (dev, setting (a))

```bash
python3 error_analysis.py --gold data/dev.csv --pred results/pred_ours_embed_dev.csv --other results/pred_ours_dev.csv --out results/errors
```

Files in `results/errors/`: `dev_errors_main_system.csv` (every dev error of the main system with a cause group assigned by hand; this is the source of the paper's error-group table), `errors_<model>.csv` (every wrong headline, with gold, prediction, error type and the annotator's unsure flag and notes), `label_errors_<model>.csv` (false positives and misses per label), and `disagreements.csv` (headlines where TF-IDF and embeddings differ, and who was right).

**The two models make opposite kinds of mistakes.**

| | TF-IDF (a) | Embeddings (a) |
| --- | --- | --- |
| Headlines wrong (of 200) | 35 | 53 |
| False event (gold NONE, predicted an event) | 8 | 33 |
| Missed event (gold has an event, predicted NONE) | 27 | 9 |
| Wrong label (both have events, different labels) | 0 | 11 |

TF-IDF is cautious: it misses events, especially OPERATIONS (all 9 missed). Embeddings are eager: they find more events, including rare ones, but also tag headlines that are not events. Macro-F1 rewards finding rare labels, so embeddings win on it; micro-F1 rewards being right on the many NONE headlines, so TF-IDF wins on that. Where the two disagree (65 headlines), TF-IDF was right 39 times, embeddings 21, both wrong 5.

**Main error patterns for embeddings (a):**

1. **Drug news tagged PRODUCT_LAUNCH (12 of 13 false PRODUCT_LAUNCH tags are Merck).** FDA priority reviews, breakthrough designations, trial results and collaborations were all predicted as product launches. In train, 4 of the 6 PRODUCT_LAUNCH examples are drug approvals, while very similar headlines about reviews, trials and designations are NONE. The model learned "drug regulatory news" but cannot tell a final approval from an earlier step with 6 examples. TF-IDF made none of these mistakes. This is a good example for the paper: the label boundary is fine-grained and depends on the industry.
2. **"Deal-like" headlines tagged MERGER_ACQUISITION (18 false tags).** Joint ventures, collaborations, patent licenses, contracts, an investor increasing its stake, a shelf offering, and an executive selling shares. These share vocabulary with M&A (agreement, stake, shares, acquire) but are not acquisitions. One is a near-miss for a different reason: "Merck Millipore … acquiring Amnis" is about Merck KGaA, a different company from the dev company Merck, so gold NONE is correct.
3. **Earnings previews tagged QUARTERLY_RESULTS.** "NVIDIA To Report Q3 Earnings On Thurs.", "Q4 Earnings Preview: ConocoPhillips", "Analysts Sentiment On Nvidia Ahead Of Q2 Earnings". The model sees "earnings" and "Q3" but not that the results have not happened yet.
4. **OPERATIONS is ambiguous even for humans.** Missed: chip orders that Taiwan Semiconductor received *from* Nvidia, a contract Conoco awarded, an FDA site license. False tags: "Volume Spike", "Executives May Leave". Whether something counts as the company's own operations is a judgment call.
5. **Short analyst headlines missed.** "Sterne Agee Maintains Neutral Rating On NVIDIA", "Goldman Sachs Neutral On Nvidia Corp.", "Bernstein Downgrades Target Corporation …" were predicted NONE, even though ANALYST_RATING is otherwise strong (F1 0.91).
6. **Errors cluster on headlines the annotator was unsure about.** 17 of the 53 wrong headlines (32%) were marked unsure, versus 25 of 200 (12.5%) in all of dev. For TF-IDF it is 9 of 35 (26%). Part of the "error" is real label ambiguity, not model failure.

**What this suggests (for the paper, not for more tuning):** the embedding model's extra mistakes come from labels whose boundary depends on details (approval vs. review, acquisition vs. collaboration, results vs. preview) that 6–27 training examples cannot teach. More labeled examples of exactly these near-misses, or clearer labeling rules, would likely help more than a different model.

## 7b. Test results (run once, 2026-12-07)

The team agreed the plan before the run: main system = embeddings, setting (a); all six frozen runs reported. Before the run, name variants for the 5 test companies were added to the masking code (from the company names only, not from labels); this left the masked train, dev and external text unchanged. "UnitedHealthcare" (a brand of UnitedHealth Group) stays unmasked, the same way "Janssen" (a J&J brand) is unmasked in train.

Command: `python3 run_test.py --test data/test.csv --train data/train.csv --external data/external_train.csv`. Files: `results/test/pred_*_test.csv` and `results/test/summary_test.csv`.

| Model | Setting | Macro-F1 (95% range) | Micro-F1 (95% range) |
| --- | --- | --- | --- |
| **Embeddings** | **(a) ours, main system** | **0.604** (0.461–0.678) | **0.837** (0.756–0.909) |
| Embeddings | (b) external | 0.232 (0.166–0.283) | 0.400 (0.298–0.496) |
| Embeddings | (c) ours + external | 0.600 (0.383–0.684) | 0.689 (0.583–0.781) |
| TF-IDF | (a) ours | 0.424 (0.284–0.515) | 0.759 (0.657–0.854) |
| TF-IDF | (b) external | 0.188 (0.119–0.232) | 0.297 (0.194–0.403) |
| TF-IDF | (c) ours + external | 0.409 (0.294–0.492) | 0.689 (0.560–0.804) |
| Baseline | Most frequent | 0.000 | 0.000 |
| Baseline | Keyword rules | 0.611 (0.374–0.699) | 0.667 (0.574–0.750) |
| Humans | Human upper bound (mean of the two annotators) | 0.922 | 0.933 |

The baselines were added afterwards with `python3 run_test.py --baselines-only ...` (the six models were not re-run). The keyword lists were fixed before the test run.

**Human ceiling:** Syed and Uurdmandakh double-labeled all 100 test and 50 train headlines: 131 of 150 identical, Cohen's κ 0.785 (0.835 on test), all 19 disagreements adjudicated. Scoring each annotator against the final labels and taking the mean of the two gives the human upper bound: macro-F1 0.922, micro-F1 0.933. The main system (0.604 macro) is about two thirds of the way to human performance.

F1 per label, setting (a):

| Label | Test support | TF-IDF | Embeddings |
| --- | --- | --- | --- |
| PRODUCT_LAUNCH | 1 | 0.000 | 0.000 |
| QUARTERLY_RESULTS | 13 | 0.923 | 0.839 |
| LEGAL | 3 | 0.000 | 0.400 |
| EXECUTIVE_CHANGE | 1 | 0.000 | 0.000 |
| MERGER_ACQUISITION | 5 | 0.571 | 1.000 |
| ANALYST_RATING | 16 | 0.897 | 0.903 |
| SHAREHOLDER_RETURN | 3 | 0.500 | 0.857 |
| OPERATIONS | 6 | 0.500 | 0.833 |

Paired comparisons on test (same resampled headlines for both):

| Comparison | Macro-F1 difference (95% range) | Micro-F1 difference (95% range) |
| --- | --- | --- |
| Embeddings (a) vs TF-IDF (a) | +0.046 to +0.327; embeddings better in 99% | −0.016 to +0.175; embeddings better in 95% |
| Embeddings (c) vs (a) | −0.170 to +0.047; (c) better in 31% | −0.228 to −0.075; (c) better in 0% |
| TF-IDF (c) vs (a) | −0.140 to +0.117; (c) better in 48% | −0.160 to +0.020; (c) better in 6% |
| Embeddings (a) vs keyword rules | −0.084 to +0.192; embeddings better in 68% | +0.079 to +0.265; embeddings better in 100% |

How to read this:

- **The main system held up on unseen companies:** macro-F1 0.604 on test vs 0.591 on dev. The dev-based choice carried over.
- **Embeddings beat TF-IDF on test on both scores.** On dev, embeddings only won on macro-F1; on test they also win on micro-F1 (0.837 vs 0.759). Embeddings predicted NONE for 55 headlines, the same as the true number (55); TF-IDF predicted 69 and again missed events (e.g. OPERATIONS recall 0.33).
- **Keyword rules tie with embeddings on macro-F1 (0.611 vs 0.604); embeddings win clearly on micro-F1 (0.837 vs 0.667).** The rules catch the rare labels (PRODUCT_LAUNCH, EXECUTIVE_CHANGE) the models barely saw in training, but over-tag on common ones. The paper should say this openly, together with two facts:
  - **The rules were drafted while looking at dev.** Words like "remodel", "hiring", "restart" and "offload" each appear once in dev and never in train. They were frozen before test, so the test score is fair, but they are not a "blind" baseline.
  - **Some triggers are very broad, which explains their low precision.** "release" also matches "press release" (this caused no errors on test, where PRODUCT_LAUNCH precision was 1.00). "ceo"/"cfo" fire on any executive comment: 6 of the 7 false EXECUTIVE_CHANGE tags on test are "CEO says…" or "CFO warns…" (precision 0.13). "buy" fires on analyst "Buy" ratings and on "Fund X Buys COMPANY" holdings reports: all 12 false MERGER_ACQUISITION tags on test contain "buy" (including "buyback") or "stake".
- **External data did not help, confirming dev.** Macro-F1 is unchanged within noise, and micro-F1 drops (clearly so for embeddings). Same explanation: the external data has no "no event" examples, so the model over-predicts events.
- **Caveats:** only 100 headlines; PRODUCT_LAUNCH and EXECUTIVE_CHANGE have 1 test example each, so each counts for 1/8 of macro-F1 on a single headline. EXECUTIVE_CHANGE scored 0 for every model on both dev and test (1 training example). Report the ranges, not just the point scores.

## 7c. Known issues and checks

- **Leakage check (Syed):** no headline appears in more than one of external, train, dev and test (verified: 0 overlaps for every pair).
- **Masking bug:** "CFRA Maintains Hold, $115 Target On Target" becomes "$115 COMPANY On COMPANY", so the price-target cue is lost. Only Target headlines are affected: 1 dev headline, no test headlines. Left unfixed on purpose so the code still reproduces the reported results; noted in `data.py`.
- **Reproducibility:** package versions and the exact embedding-model revision are pinned (`requirements.txt`, `embed_classifier.py`); `python3 print_versions.py` prints the environment. Pinning did not change any dev prediction file. `README.md` gives the run order and maps each paper table to the command or file that produces it. On macOS, use `python3` instead of `python`.

## 8. Who did what

### Your teammate (Uurdmandakh)

- Collected and sampled the headlines (the dataset grew from 400 to 800).
- Split them by company into train, dev and test, and kept test hidden.
- Wrote the labeling rules and labeled the headlines, and froze the labels.
- Fixed two labels in the old dev set.
- Wrote the scoring workflow and `results_dev.md`.
- Handed you the train and dev files and the list of experiments to run.

The proposal also names Syed for annotation and error analysis.

### What Claude helped you do

- Read your proposal and explained it step by step.
- Inspected the first dev file and flagged issues: single annotator, 14 uncertain labels, rare labels, a possible wrongly labeled Merck headline, and label names that differed from the proposal (OPERATIONS vs SUPPLY_CHAIN, Target vs Costco).
- Wrote all the code in the `event_detection` folder.
- Added company-name masking and made sure it does not break the phrase "price target" for the retailer Target.
- Checked the new files for overlaps between train and dev (there are none).
- Tuned the model on dev, ran experiment (a), and produced `pred_ours_dev.csv`.
- Ran experiments (b) and (c) with the same frozen setting on the external data, and produced `pred_external_dev.csv` and `pred_ours_plus_external_dev.csv`.
- Built the light tier-3 model (sentence embeddings), tuned C on dev, and ran all three settings (`pred_*_embed_dev.csv`).
\1\n- Wrote `run_test.py`, added masking for the test companies, and ran the single agreed test run (section 7b).

### What only you can do

- Decide and send things to your teammate; confirm which macro-F1 version you both report.
- Run the final experiments, write up what you did, and understand it well enough to present it.

## 9. What happens next

1. **Decide with the team** how to report macro-F1 (all 8 labels or only labels that appear in the file). Dev has all 8, but test might not.
3. **Decide what goes to the test run:** which setting ((a) or (c)) and which model (TF-IDF, embeddings, or both). Choose from the dev results and fix it *before* looking at test. Send your teammate the embedding prediction files (`results/pred_*_embed_dev.csv`) too.
4. **Error analysis:** first pass done (section 7 and `results/errors/`). Syed can build on it: check the false PRODUCT_LAUNCH, MERGER_ACQUISITION and QUARTERLY_RESULTS headlines, and the 17 errors on headlines the annotator marked unsure.
5. **Full transformer (optional):** the light version is done. Fine-tuning BERT on Colab is extra, only if time allows.
6. **The single test run:** done on 2026-12-07 (section 7b). Send `results/test/` to Uurdmandakh to double-check the scores with `score.py`.
7. **Write the paper.** Do not change any model or re-run test from here on.

   ```bash
   python3 run_test.py --test data/test.csv --train data/train.csv --external data/external_train.csv
   ```

   It writes six prediction files to `results/test/` (the main system is `pred_ours_embed_test.csv`) and, if the test file has gold labels, prints scores with 95% ranges. A dry run with dev in place of test reproduced all six dev prediction files exactly, so the script uses the same frozen settings.

## 10. Questions worth asking your team

- Which setting, (a) or (c), do we take to the test run?
- Should we write a short paragraph on why external data did not help (no NONE rows, only 4 labels covered, different writing style)?
- Are we reporting macro-F1 over all 8 labels?
- Can the rare labels (EXECUTIVE_CHANGE, PRODUCT_LAUNCH, SHAREHOLDER_RETURN) get more examples before test?
- What is the deadline for the final report?

## 11. The whole project at a glance

Labeled headlines go in, dev scores guide us, and the test set is used only once.

```text
 train.csv         External data       dev.csv            test.csv
 500 headlines     SentiFM/EDT,        200 headlines      held by teammate
 model learns      1,400 rows,         compare, tune      scored one time only
 here              4 labels only
     |                  |                   |                  :
     v                  v                   v                  :
 +----------------------------------------------------+        :
 | Prepare the text (same for every file)             |        :
 | company name -> COMPANY, words -> numbers (TF-IDF) |        :
 +----------------------------------------------------+        :
     |                                      |                   :
     v                                      |                   :
 +--------------------------------+         |                   :
 | Train the model                |         | dev headlines     :
 | (logistic regression)          |         | go to be          :
 | one yes/no classifier per      |         | predicted         :
 | label                          |         |                   :
 +--------------------------------+         |                   :
     |                                      |                   :
     v                                      |                   :
 +--------------------------------+         |                   :
 | Predict labels for dev.csv     |<--------+                   :
 | writes a pred_ file, one row   |                             :
 | per dev headline               |                             :
 +--------------------------------+                             :
     |                                                          :
     v                                                          :
 +--------------------------------+      +---------------------+:
 | Score the predictions          |----->| Teammate:           |:
 | (score.py): compares guesses   |      | results_dev.md      |:
 | to dev.csv answers; macro-F1   |      | re-scores with your |:
 | is the main number             |      | score.py to check   |:
 +--------------------------------+      +---------------------+:
                                                    |           :
                                                    v           v
 +--------------------------------------------------------------------+
 | Final test run, once, with the team                                |
 | the chosen model scores test.csv one time; then the write-up       |
 +--------------------------------------------------------------------+
```

Read it from the top: the data files, then text preparation, the model (the part you built), predictions on dev, scoring, and last the single test run. Dashed lines (`:`) mark what is held back on purpose (the test set).
