# Project Evaluation: How a Professor Would See It

Written after the single test run (2026-12-07). Numbers come from section 7b of `NLP_Project_Plain_English_Guide.md` and `results/test/summary_test.csv`.

**Short answer:** this is not a bad result. It is a solid course project. The scores are moderate, but the method is careful, and the method is usually what gets graded most.

## 1. What a professor would like

### The research design is careful (the strongest part)

- Train, dev and test use **different companies**, so the main question ("does it work on unseen companies?") is actually tested, not assumed.
- Company names are masked, so the model cannot just memorize "Merck means drugs".
- All settings were fixed on dev, the test plan was agreed in advance, and **test was used once**. Many student projects get this wrong.
- Results come with bootstrap 95% ranges and head-to-head (paired) comparisons, not just single numbers.

### The results are reasonable, and they held up

- On unseen companies, the main system (embeddings, setting (a)) scored **macro-F1 0.604** and **micro-F1 0.837**, compared with 0.000 for the most-frequent baseline.
- Dev (0.591) and test (0.604) agree, so the result was not luck from tuning on dev.
- Labels with enough examples work well on test: ANALYST_RATING 0.90, QUARTERLY_RESULTS 0.84, OPERATIONS 0.83.

### The negative result is reported honestly

"External data did not help, and here is why: it has no 'no event' examples, covers only 4 of the 8 labels, and is written differently from our headlines" is a real finding. Professors value that more than a forced positive result.

### The error analysis is specific

Approval vs. review, acquisition vs. partnership, results vs. preview: these show the team understands *why* the model fails, not just how often.

## 2. What a professor would criticize

### The data is very small (the biggest weakness)

- There are 500 training headlines, and EXECUTIVE_CHANGE has 1 training example and 1 test example.
- On test, PRODUCT_LAUNCH and EXECUTIVE_CHANGE each make up 1/8 of macro-F1 based on **a single headline**.
- The 95% range for the main system's macro-F1 is 0.46–0.68, so the exact number is not precise.

Say this openly in the paper rather than hiding it.

### Label quality is unmeasured

- Labels were mostly done by a single annotator (flagged early in the guide).
- 12.5% of dev headlines were marked "unsure", and model errors cluster on those headlines (32% of the embedding model's dev errors).
- A professor will ask: *how often would two people agree on these labels?* Without that, we cannot tell whether 0.60 is weak or close to the best any system could do.

### The external-data experiment is narrower than it sounds

It tested *this* external data: no "no event" rows and only 4 labels covered. It does not show that external data cannot help in general. Word the conclusion that carefully, e.g. "adding event-only external data with partial label coverage did not help".

### Missing comparisons

- **Keyword-rule baseline on test.** It was only reported on dev, where its score was optimistic because the rules were written while looking at dev.
- **No "seen companies" reference point.** We show the model works on unseen companies, but not how much worse that is than on seen ones.
- **Stronger models** (optional): a fine-tuned BERT or a zero-shot LLM. Someone might ask.

## 3. How to make it stronger (without touching the frozen results)

| Fix | Effort | Allowed after the test run? |
| --- | --- | --- |
| Write the limitations section openly: data size, 1-example labels, the external-data design | Low | Yes |
| Also report macro-F1 over only the labels with ≥3 test examples, **clearly marked as an extra, after-the-fact view** | Low | Yes, as long as the planned metric (macro-F1 over all 8 labels) stays the headline number |
| Run the keyword-rule baseline on test. The rules were fixed before test, so this is a frozen comparison, not tuning | Low | Yes, if the team agrees |
| Have a second person label ~50 train headlines and report agreement (Cohen's kappa) | Medium | Yes, it uses no test data |
| Cross-validation on train to estimate the seen-vs-unseen gap | Medium | Yes, uses train only |

## 4. Bottom line

The numbers are moderate because the data is tiny, not because the method is wrong. If the paper:

- leads with the careful design (company-disjoint split, masking, a single pre-agreed test run),
- reports the 95% ranges, not just the point scores, and
- is upfront about the limits (data size, label reliability, the external-data design),

a professor will see that the team understood what it was doing. That matters more than whether macro-F1 is 0.60 or 0.70.
