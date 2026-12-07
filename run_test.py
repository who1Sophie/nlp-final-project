"""THE TEST RUN. Run once, with the team, after the plan is agreed.

Trains every frozen model on its training data and predicts the test file.
Nothing here is tuned: the settings are exactly the ones fixed on dev
(TF-IDF: logreg C=0.1 both; embeddings: C=0.3).

  python run_test.py --test data/test.csv --train data/train.csv --external data/external_train.csv

Writes results/test/pred_<setting>[_embed]_test.csv (id,date,sentence,labels) for all six runs:
  main system:  embeddings, setting ours        -> pred_ours_embed_test.csv
  comparisons:  TF-IDF and embeddings x ours / external / ours_plus_external
Also writes the two tier-1 baselines (fixed before the test run, nothing learned from test):
  most frequent (from train)  -> pred_most_frequent_test.csv
  keyword rules               -> pred_keyword_rules_test.csv
If the test file contains gold labels, it also prints the scores with bootstrap 95% ranges.
If it has no labels (teammate scores it), it only writes the prediction files.

  --baselines-only   run just the two baselines (used after the 2026-12-07 model run,
                     so the six frozen models are not re-run on test)
"""
import argparse
import os
import numpy as np
import pandas as pd
from data import EVENT_LABELS, load_split, masked_texts, write_pred
from classifier import LinearEventClassifier
from embed_classifier import EmbedEventClassifier
from baselines import MostFrequent, KeywordRules
from score import show, bootstrap

# FROZEN on dev. Must match run_experiment.py. Do not change after seeing test.
TFIDF_MODEL, TFIDF_C, TFIDF_FEATURES = "logreg", 0.1, "both"
EMBED_C = 0.3
MAIN = ("ours", "embed")   # agreed main system: embeddings, setting (a)

ap = argparse.ArgumentParser()
ap.add_argument("--test", required=True)
ap.add_argument("--train", required=True)
ap.add_argument("--external", required=True)
ap.add_argument("--out", default="results/test")
ap.add_argument("--suffix", default="test", help="file name suffix (only change for a dry run)")
ap.add_argument("--baselines-only", action="store_true", help="only run the two baselines")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def load_eval(path):
    """Load the test file; works whether or not it has gold labels."""
    df = pd.read_csv(path)
    has_gold = all(l in df.columns for l in EVENT_LABELS) or "labels" in df.columns
    if has_gold:
        return (*load_split(path), True)
    text_col = "headline" if "headline" in df.columns else "sentence"
    out = pd.DataFrame({"id": df["id"], "date": df.get("date", ""), "headline": df[text_col],
                        "company": df.get("company", ""), "ticker": df.get("ticker", "")})
    return out, None, False


tr, Ytr = load_split(a.train)
ex, Yex = load_split(a.external)
te, Yte, has_gold = load_eval(a.test)
Xtr, Xex, Xte = masked_texts(tr), masked_texts(ex), masked_texts(te)
data = {
    "ours": (Xtr, Ytr),
    "external": (Xex, Yex),
    "ours_plus_external": (Xtr + Xex, np.vstack([Ytr, Yex])),
}
print(f"test file: {a.test} ({len(te)} rows, gold labels: {'yes' if has_gold else 'no'})")

rows = []


def report(path, model, setting, pred, tag=""):
    write_pred(path, te, pred)
    print(f"wrote {path}{tag}")
    if has_gold:
        s = show(f"{model} | setting={setting}{tag}", Yte, pred)
        ci = bootstrap(Yte, pred)
        rows.append({"model": model, "setting": setting,
                     "macro_f1": round(s["macro_f1_all8"], 3),
                     "macro_95%": "%.3f-%.3f" % ci["macro_f1"],
                     "macro_f1_supported": round(s["macro_f1_supported"], 3),
                     "micro_f1": round(s["micro_f1"], 3),
                     "micro_95%": "%.3f-%.3f" % ci["micro_f1"]})


# Tier-1 baselines (no tuning; keyword lists were fixed before the test run)
report(f"{a.out}/pred_most_frequent_{a.suffix}.csv", "most_frequent", "ours",
       MostFrequent().fit(Xtr, Ytr).predict(Xte))
report(f"{a.out}/pred_keyword_rules_{a.suffix}.csv", "keyword_rules", "none (hand-written)",
       KeywordRules().predict(Xte))

for model in ([] if a.baselines_only else ("embed", "tfidf")):
    for setting, (X, Y) in data.items():
        if model == "embed":
            clf, name, sfx = EmbedEventClassifier(EMBED_C), f"embed C={EMBED_C}", "_embed"
        else:
            clf = LinearEventClassifier(TFIDF_MODEL, TFIDF_C, TFIDF_FEATURES)
            name, sfx = f"{TFIDF_MODEL} C={TFIDF_C} {TFIDF_FEATURES}", ""
        pred = clf.fit(X, Y).predict(Xte)
        tag = "  <-- MAIN SYSTEM" if (setting, model) == MAIN else ""
        report(f"{a.out}/pred_{setting}{sfx}_{a.suffix}.csv", model, setting, pred, tag)

if rows:
    summary = pd.DataFrame(rows)
    print("\n=== summary with bootstrap 95% ranges ===")
    print(summary.to_string(index=False))
    out_csv = f"{a.out}/summary_{'baselines_' if a.baselines_only else ''}{a.suffix}.csv"
    summary.to_csv(out_csv, index=False)
    print("wrote", out_csv)
