# NLP Final Project: A Plain-English Guide

Written for Sophie, assuming no background in natural language processing. Covers what the project is, what data and code we have, who did what, and what is left.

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

| Word | Plain meaning |
| --- | --- |
| Headline | One line of news text. It is the input to the system. |
| Label | The correct answer for a headline, written by a human (e.g. LEGAL). |
| Event type | One of the 8 categories we care about (see section 4). |
| NONE | Not a label of its own: it means "none of the 8 event types applies". |
| Multi-label | A headline can have more than one label, e.g. a lawsuit about an acquisition. Rare in our data. |
| Model | A program that learns patterns from labeled examples, then guesses labels for new headlines. |
| Training | Showing the model labeled examples so it can learn. |
| Train set | The headlines the model learns from. |
| Dev set | Headlines used to check and compare models while we build. We may look at it as often as we like, but never train on it. |
| Test set | The final exam. Run **once**, at the end. Nobody looks at it before. |
| Baseline | A simple method used as a yardstick. A fancy model is only impressive if it beats it. |
| Features | The numbers a model sees instead of raw words (see TF-IDF below). |
| TF-IDF | A way to turn text into numbers: words that are distinctive for a headline get higher weight, very common words get less. |
| Masking | Replacing the company's name with the word COMPANY, so the model cannot just memorize "Pfizer headlines are about drugs". |
| Precision | Of the headlines the model tagged with a label, what fraction were right. |
| Recall | Of the headlines that really have the label, what fraction the model found. |
| F1 | One number combining precision and recall (0 = useless, 1 = perfect). |
| Macro-F1 | Average F1 across the 8 labels, counting every label equally. Rare labels matter as much as common ones. Our main score. |
| Micro-F1 | F1 computed over all predictions pooled together. Dominated by common labels. |
| Support | How many real examples of a label exist in a file. |

## 3. The whole project as a pipeline

| Step | What happens | Who | Status |
| --- | --- | --- | --- |
| 1 | Collect headlines and split them **by company** into train, dev and test | Teammate (Uurdmandakh) | Done |
| 2 | Humans label every headline with the 8 event types or NONE | Teammates (per the proposal) | Done, labels frozen |
| 3 | Get extra labeled headlines from outside datasets (SentiFM and EDT) and convert them to our 8 labels | Not clear yet who does this | **Not received** |
| 4 | Mask company names and turn headlines into numbers | You (code written with Claude) | Done |
| 5 | Build baselines (simple yardsticks) | You (code written with Claude) | Done |
| 6 | Train the main classifier, choose settings on dev | You (code written with Claude) | Done for experiment (a) |
| 7 | Run the three experiments (a), (b), (c) and send prediction files | You | (a) done, (b) and (c) wait on step 3 |
| 8 | Score the predictions and record them in `results_dev.md` | Teammate | Waiting on your files |
| 9 | Optional stronger model: a transformer (BERT-style) | You | Not started |
| 10 | Error analysis: look at what the models get wrong | Teammate (Syed, per the proposal) | Later |
| 11 | Run the test set once, together; write the paper | Whole team | Later |

A diagram of this flow is at the end of this document.

## 4. Data: what we need and what we have

### What the data looks like

Every row is one headline with its company, date and answer key. The answer is one 0/1 column per label.

The 8 event types: `PRODUCT_LAUNCH`, `QUARTERLY_RESULTS`, `LEGAL`, `EXECUTIVE_CHANGE`, `MERGER_ACQUISITION`, `ANALYST_RATING`, `SHAREHOLDER_RETURN`, `OPERATIONS`.

### What we need vs what we have

| Data | What it is for | Do we have it? |
| --- | --- | --- |
| `train.csv` | The model learns from it | Yes: 500 headlines, 10 companies (50 each) |
| `dev.csv` | Compare models, choose settings | Yes: 200 headlines, 5 other companies (BAC, COP, MRK, NVDA, TGT) |
| `test.csv` | Final exam, run once | Held by teammate, not seen by us |
| External data (SentiFM/EDT, converted to our 8 labels) | Extra training examples, to see if outside data helps | **No, not yet** |

The train and dev companies do not overlap, and no headline appears in both files. That is correct and is what lets us measure performance on unseen companies.

### How many examples of each label

| Label | In train | In dev |
| --- | --- | --- |
| NONE (no event) | 279 | 118 |
| QUARTERLY_RESULTS | 67 | 20 |
| ANALYST_RATING | 64 | 36 |
| MERGER_ACQUISITION | 27 | 8 |
| OPERATIONS | 27 | 9 |
| LEGAL | 24 | 3 |
| PRODUCT_LAUNCH | 6 | 2 |
| SHAREHOLDER_RETURN | 5 | 4 |
| EXECUTIVE_CHANGE | 1 | 1 |

**Why this matters:** some labels are very rare. A model cannot learn what an EXECUTIVE_CHANGE headline looks like from a single example, and in dev a single right or wrong guess changes that label's score from 0 to 1. This is why macro-F1 will jump around, and it is the most important thing to discuss in the report.

## 5. Code and models: what they are and what they do

All code is in a folder called `event_detection`. It is plain Python.

| File | What it does |
| --- | --- |
| `data.py` | Reads the CSV files, builds the answer matrix, masks company names, and writes prediction files in the format your teammate asked for |
| `baselines.py` | Two simple yardsticks (below) |
| `classifier.py` | The main model (below) |
| `score.py` | Computes precision, recall, F1 for each label, plus macro-F1 and micro-F1 |
| `tune.py` | Tries 30 model settings and shows which scores best on dev |
| `run_experiment.py` | Runs one of the three experiments and writes `pred_<setting>_dev.csv` |
| `run_dev.py` | An older script that ran the first checks on the 100-row dev file |

### The three levels of model ("tiers" in your proposal)

| Tier | Model | In plain words | Status |
| --- | --- | --- | --- |
| 1 | Most-frequent baseline | Always answers the most common thing in the train set, which is NONE. A model that cannot beat this is useless. | Done |
| 1 | Keyword rules | If a headline contains words like "dividend" or "lawsuit", give that label. Hand-written, no learning. Optionally add synonyms from WordNet, a dictionary of related words. | Done |
| 2 | Linear classifier (logistic regression) on TF-IDF | Learns which words and letter patterns go with which label. One small yes/no classifier per label ("one-vs-rest"), so a headline can receive zero, one or several labels. | Done |
| 3 | Transformer (BERT-style) | A large pretrained language model that is fine-tuned on our headlines. Understands context better, needs a GPU. | Not started |

### The setting we chose

Logistic regression, regularization strength C=0.1, features from words and letter groups together, company names masked. We tried 30 combinations on dev. The top scores were within noise of each other, so we picked the one that matches your proposal. **The same setting must be used for all three experiments.**

## 6. The three experiments your teammate asked for

All use the same model and settings. Only the training data changes.

| Setting | Trained on | Needs the external data? | Status |
| --- | --- | --- | --- |
| (a) ours | `train.csv` only | No | Done |
| (b) external | the converted SentiFM/EDT data only | Yes | Waiting |
| (c) ours plus external | `train.csv` + the external data | Yes | Waiting |

The question being answered: **does adding outside data help on companies the model has never seen?**

For each setting you send a file named `pred_<setting>_dev.csv` with four columns (`id`, `date`, `sentence`, `labels`) and one row for each of the 200 dev ids. Labels are separated by semicolons, and NONE means no event. Your teammate scores them and adds them to `results_dev.md`. You also send her `score.py` so she can check that you get the same numbers.

## 7. Results so far (dev set, experiment (a))

| Method | Macro-F1 | Micro-F1 |
| --- | --- | --- |
| Most frequent | 0.000 | 0.000 |
| Keyword rules | 0.580 | 0.657 |
| Keyword rules + WordNet | 0.495 | 0.487 |
| Logistic regression (our choice) | 0.474 | 0.753 |

How to read this:

- The linear model is best at getting most headlines right overall (micro-F1 0.753), but the keyword rules win on macro-F1 because they fire on rare labels the model never learned.
- The model scores 0 on OPERATIONS, PRODUCT_LAUNCH and EXECUTIVE_CHANGE. It has few or no training examples of them.
- It does well on ANALYST_RATING (0.90), QUARTERLY_RESULTS (0.76), LEGAL (0.80) and MERGER_ACQUISITION (0.67).
- WordNet synonyms made the keyword rules worse. Words like "order" and "contract" pull in unrelated headlines. This is a useful finding for the paper.
- The keyword rules were written after looking at the first 100 dev headlines, so their score on that part was optimistic. The new 100 dev rows are a fairer test, and the score dropped there.
- Treat all of these numbers as rough. With rare labels, one headline can move a score a lot.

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
- Drafted the honest answer to your teammate's quick check about whether we trained on dev.

### What only you can do

- Decide and send things to your teammate; confirm which macro-F1 version you both report.
- Get the external data converted (or find out who is doing it).
- Run the final experiments, write up what you did, and understand it well enough to present it.

## 9. What happens next

1. **Send your teammate** `pred_ours_dev.csv` and `score.py`.
2. **Ask her** who maps SentiFM/EDT to our 8 labels, and when it will be ready.
3. **Run (b) and (c)** once that file exists. With the data ready it is two commands.
4. **Decide with the team** how to report macro-F1 (all 8 labels or only labels that appear in the file). Dev has all 8, but test might not.
5. **Try the transformer** if time allows, and check whether you can use Colab or a school computing cluster.
6. **Error analysis, then the single test run, then the paper.**

## 10. Questions worth asking your team

- Who is converting the external data, and what is the deadline?
- Are we reporting macro-F1 over all 8 labels?
- Can the rare labels (EXECUTIVE_CHANGE, PRODUCT_LAUNCH, SHAREHOLDER_RETURN) get more examples before test?
- What is the deadline for the final report?

## 11. The whole project at a glance

Labeled headlines go in, dev scores guide us, and the test set is used only once.

```text
 train.csv         External data       dev.csv            test.csv
 500 headlines     SentiFM/EDT,        200 headlines      held by teammate
 model learns      mapped              compare, tune      scored one time only
 here              NOT RECEIVED YET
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

Read it from the top: the data files, then text preparation, the model (the part you built), predictions on dev, scoring, and last the single test run. Dashed lines (`:`) and `NOT RECEIVED YET` mark what is held back on purpose (test) or not received yet (external data).
