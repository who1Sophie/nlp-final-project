"""Pick ONE model setting by macro-F1 on DEV (training on our train only).
Then use exactly that setting for all three experiments (ours / external / ours+external).

  python tune.py --train train.csv --dev dev.csv
  python tune.py --train train.csv --dev dev.csv --embed   # sentence-embedding model
"""
import argparse, itertools
import pandas as pd
from data import load_split, masked_texts
from classifier import LinearEventClassifier
from score import score

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True); ap.add_argument("--dev", required=True)
ap.add_argument("--embed", action="store_true", help="tune the sentence-embedding model instead")
a = ap.parse_args()
tr, Ytr = load_split(a.train); dv, Ydv = load_split(a.dev)
Xtr, Xdv = masked_texts(tr), masked_texts(dv)

rows = []
if a.embed:
    from embed_classifier import EmbedEventClassifier
    for C in [0.1, 0.3, 1, 3, 10]:
        pred = EmbedEventClassifier(C).fit(Xtr, Ytr).predict(Xdv)
        _, s = score(Ydv, pred)
        rows.append(dict(model="embed", C=C, macro_f1=s["macro_f1_all8"], micro_f1=s["micro_f1"]))
    print(pd.DataFrame(rows).sort_values("macro_f1", ascending=False).round(3).to_string(index=False))
    raise SystemExit
for model, C, feats in itertools.product(["logreg", "svm"], [0.1, 0.3, 1, 3, 10], ["both", "word", "char"]):
    pred = LinearEventClassifier(model, C, feats).fit(Xtr, Ytr).predict(Xdv)
    _, s = score(Ydv, pred)
    rows.append(dict(model=model, C=C, features=feats, macro_f1=s["macro_f1_all8"], micro_f1=s["micro_f1"]))
res = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
print(res.round(3).to_string(index=False))
