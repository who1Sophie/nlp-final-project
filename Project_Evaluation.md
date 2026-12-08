# Project Evaluation: How a Professor Would See It

Written after the single test run (2026-12-07). Numbers come from section 7b of `NLP_Project_Plain_English_Guide.md`, `results/test/summary_test.csv` and `results/test/summary_baselines_test.csv`.

**Short answer:** this is not a bad result. It is a solid course project. The scores are moderate, but the method is careful, and the method is usually what gets graded most.

## 1. What a professor would like

### The research design is careful (the strongest part)

- Train, dev and test use **different companies**, so the main question ("does it work on unseen companies?") is actually tested, not assumed.
- Company names are masked, so the model cannot just memorize "Merck means drugs".
- All settings were fixed on dev, the test plan was agreed in advance, and **test was used once**. Many student projects get this wrong.
- Results come with bootstrap 95% ranges and head-to-head (paired) comparisons, not just single numbers.

### Label quality is measured, and there is a human ceiling

- Syed and Uurdmandakh double-labeled **all 100 test headlines and 50 train headlines**: 131 of 150 identical, Cohen's κ = **0.785** overall (**0.835** on test). All 19 disagreements were adjudicated.
- Scoring each annotator against the final labels and taking the **mean of the two** gives a **human upper bound of macro-F1 0.922** (micro-F1 0.933).
- Our main system (0.604) is therefore about **two thirds of the way to human performance** (0.604 / 0.922 ≈ 0.66). This tells the reader how hard the task is and how much room is left, which a baseline alone cannot.

### The results are reasonable, and they held up

- On unseen companies, the main system (embeddings, setting (a)) scored **macro-F1 0.604** and **micro-F1 0.837**, compared with 0.000 for the most-frequent baseline.
- Dev (0.591) and test (0.604) agree, so the result was not luck from tuning on dev.
- Labels with enough examples work well on test: ANALYST_RATING 0.90, QUARTERLY_RESULTS 0.84, OPERATIONS 0.83.

### The negative result is reported honestly

"External data did not help, and here is why: it has no 'no event' examples, covers only 4 of the 8 labels, and is written differently from our headlines" is a real finding. Professors value that more than a forced positive result.

### The error analysis is specific

Approval vs. review, acquisition vs. partnership, results vs. preview: these show the team understands *why* the model fails, not just how often.

## 2. What a professor would criticize

### The keyword rules tie with our best model on macro-F1 (say this openly)

Test results, produced by `run_test.py --baselines-only` (the keyword lists were fixed before the test run):

| System | Macro-F1 (95% range) | Micro-F1 (95% range) |
| --- | --- | --- |
| Most frequent | 0.000 | 0.000 |
| Keyword rules | 0.611 (0.374–0.699) | 0.667 (0.574–0.750) |
| **Embeddings (a), main system** | **0.604** (0.461–0.678) | **0.837** (0.756–0.909) |
| TF-IDF (a) | 0.424 (0.284–0.515) | 0.759 (0.657–0.854) |
| Human upper bound (mean of two annotators) | 0.922 | 0.933 |

Paired comparison, embeddings vs. keyword rules: macro-F1 difference −0.084 to +0.192 (a **tie**; embeddings ahead in 68% of resamples); micro-F1 difference +0.079 to +0.265 (embeddings better in **100%** of resamples).

How to say it in the paper:

- On macro-F1, the learned models do **not** beat hand-written rules. The rules fire on rare labels (PRODUCT_LAUNCH 1.00, EXECUTIVE_CHANGE 0.22 on test) where the models have almost no training examples.
- The embedding model wins clearly on micro-F1 (0.84 vs. 0.67): it is right on far more headlines overall, because the rules over-tag (e.g. QUARTERLY_RESULTS precision 0.57, EXECUTIVE_CHANGE precision 0.13).
- **The rules were drafted while looking at dev.** Words like "remodel", "hiring", "restart" and "offload" each appear once in dev and never in train. They were frozen before test, so the test score is fair, but they are not a blind baseline. Say this explicitly when explaining the tie.
- **Some triggers are very broad.** "release" also matches "press release" (no test errors from this). "ceo"/"cfo" fire on any executive comment (6 of 7 false EXECUTIVE_CHANGE tags on test are "CEO says…"). "buy" fires on "Buy" ratings and fund holdings reports (all 12 false MERGER_ACQUISITION tags contain "buy" or "stake").
- Takeaway: with 500 training headlines, learning beats rules on the common labels but not on the rare ones. The two approaches are complementary.

### Model selection used macro-F1, and dev scores are optimistic

- On dev, embeddings won on macro-F1 (0.591 vs 0.474) but lost on micro-F1 (0.704 vs 0.753). Most of the macro gap is 8 headlines in 3 rare labels (OPERATIONS, SHAREHOLDER_RETURN, PRODUCT_LAUNCH). The paper needs one sentence on why macro-F1 decided: it was agreed in advance as the main score because the research question covers all 8 event types, including rare ones. On test, embeddings won on both.
- `tune.py` tried 30 TF-IDF settings (and 5 embedding settings) on the same 200 dev headlines, so dev scores are a bit optimistic. Leading with the test numbers covers this.

### Small known issues

- A masking bug turns "$115 Target On Target" into "$115 COMPANY On COMPANY" (1 dev headline, no test headlines). Noted rather than fixed, so the reported results stay reproducible.
- Leakage was checked: no headline appears in more than one of external, train, dev and test.

### The data is very small

- There are 500 training headlines, and EXECUTIVE_CHANGE has 1 training example and 1 test example.
- On test, PRODUCT_LAUNCH and EXECUTIVE_CHANGE each make up 1/8 of macro-F1 based on **a single headline**. We keep macro-F1 over all 8 labels, as agreed, and discuss the rare labels as a limitation.
- The 95% range for the main system's macro-F1 is 0.46–0.68, so the exact number is not precise.

Say this openly in the paper rather than hiding it.

### The external-data experiment is narrower than it sounds

It tested *this* external data: no "no event" rows and only 4 labels covered. It does not show that external data cannot help in general. Word the conclusion that carefully, e.g. "adding event-only external data with partial label coverage did not help".

### No "seen companies" reference point

We show the model works on unseen companies, but not how much worse that is than on seen ones. This goes in future work (below).

## 3. How to make it stronger (without touching the frozen results)

| Fix | Effort | Status |
| --- | --- | --- |
| Write the limitations section openly: data size, rare labels (kept in macro-F1 over all 8), the external-data design | Low | To do |
| Report the keyword-rule baseline on test and state the macro-F1 tie openly | Low | Done (`run_test.py --baselines-only`, section 2 above) |
| Report inter-annotator agreement and the human upper bound | Medium | Done (κ 0.785; human macro-F1 0.922) |
| Add a README with the run order, pin package and model versions | Low | Done (`README.md`, `requirements.txt`, `embed_classifier.py`) |

**Future work** (mention in the paper, not done for this project):

- Cross-validation on train to estimate the gap between seen and unseen companies.
- Stronger models: a fine-tuned BERT or a zero-shot LLM.
- Combining rules and learned models, since rules help rare labels and the model helps common ones.
- More labeled examples of the rare labels and of the near-miss cases found in the error analysis.

## 4. Bottom line

The numbers are moderate because the data is tiny, not because the method is wrong. If the paper:

- leads with the careful design (company-disjoint split, masking, a single pre-agreed test run),
- reports the 95% ranges, not just the point scores,
- states openly that keyword rules tie with the best model on macro-F1 while the model wins on micro-F1, and
- is upfront about the limits (data size, rare labels, the external-data design),

a professor will see that the team understood what it was doing. We also compare against a measured human ceiling (0.92), not only baselines. That matters more than whether macro-F1 is 0.60 or 0.70.
