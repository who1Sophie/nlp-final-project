"""Run everything.

  python run_dev.py --dev solo_dev_100_labeled.csv                    # smoke test (no train file yet)
  python run_dev.py --train train.csv --dev solo_dev_100_labeled.csv  # real dev experiment
  python run_dev.py --train train.csv --extra mapped_sentifm_edt.csv --dev dev.csv   # with external data

NEVER pass the test file here. The test set is run once, at the very end.
"""
import argparse
import numpy as np
from sklearn.model_selection import LeaveOneGroupOut
from data import load_split, masked_texts, EVENT_LABELS
from baselines import MostFrequent, KeywordRules
from classifier import LinearEventClassifier
from score import show


def leave_one_company_out(make_model, texts, Y, groups):
    """Dev-only smoke test: train on 4 companies, predict the 5th (mimics 'unseen company')."""
    pred = np.zeros_like(Y)
    for tr, te in LeaveOneGroupOut().split(texts, Y, groups):
        m = make_model().fit([texts[i] for i in tr], Y[tr])
        pred[te] = m.predict([texts[i] for i in te])
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", required=True)
    ap.add_argument("--train")
    ap.add_argument("--extra", help="mapped SentiFM/EDT data, used as extra TRAINING data only")
    args = ap.parse_args()

    dev_df, Y_dev = load_split(args.dev)
    X_dev = masked_texts(dev_df)
    print(f"dev: {len(dev_df)} headlines, companies = {sorted(dev_df.company.unique())}")

    # Tier 1 (nothing to train for the rules)
    show("Tier 1a: keyword rules", Y_dev, KeywordRules(use_wordnet=False).predict(X_dev))
    show("Tier 1b: keyword rules + WordNet", Y_dev, KeywordRules(use_wordnet=True).predict(X_dev))

    if args.train:
        tr_df, Y_tr = load_split(args.train)
        X_tr = masked_texts(tr_df)
        show("Tier 1c: most frequent", Y_dev, MostFrequent().fit(X_tr, Y_tr).predict(X_dev))
        for name, model in [("logreg", "logreg"), ("svm", "svm")]:
            m = LinearEventClassifier(model).fit(X_tr, Y_tr)
            show(f"Tier 2: {name}, our data only", Y_dev, m.predict(X_dev))
            if args.extra:
                ex_df, Y_ex = load_split(args.extra)
                X_all = X_tr + masked_texts(ex_df)
                m2 = LinearEventClassifier(model).fit(X_all, np.vstack([Y_tr, Y_ex]))
                show(f"Tier 2: {name}, + external data", Y_dev, m2.predict(X_dev))
    else:
        print("\n*** No --train file: running leave-one-company-out WITHIN dev. ***")
        print("*** This only checks that the code works. Do not report these numbers. ***")
        groups = dev_df.company.to_numpy()
        show("Tier 1c: most frequent (LOCO on dev)", Y_dev,
             leave_one_company_out(MostFrequent, X_dev, Y_dev, groups))
        for model in ["logreg", "svm"]:
            show(f"Tier 2: {model} (LOCO on dev)", Y_dev,
                 leave_one_company_out(lambda: LinearEventClassifier(model), X_dev, Y_dev, groups))


if __name__ == "__main__":
    main()
