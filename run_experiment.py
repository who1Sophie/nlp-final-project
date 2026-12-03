"""One experiment = one setting, same model/settings every time.

  python run_experiment.py --setting ours --train train.csv --dev dev.csv
  python run_experiment.py --setting external --external ext.csv --train train.csv --dev dev.csv
  python run_experiment.py --setting ours_plus_external --external ext.csv --train train.csv --dev dev.csv

Writes pred_<setting>_dev.csv (id,date,sentence,labels). Never pass test.csv here.
"""
import argparse
import numpy as np
from data import load_split, masked_texts, write_pred
from classifier import LinearEventClassifier
from baselines import MostFrequent, KeywordRules
from score import show

# FROZEN after tuning on dev (see tune.py). Same for all three settings.
MODEL, C, FEATURES = "logreg", 0.1, "both"

ap = argparse.ArgumentParser()
ap.add_argument("--setting", required=True, choices=["ours", "external", "ours_plus_external"])
ap.add_argument("--train", required=True); ap.add_argument("--dev", required=True)
ap.add_argument("--external"); ap.add_argument("--baselines", action="store_true")
a = ap.parse_args()

tr, Ytr = load_split(a.train); dv, Ydv = load_split(a.dev)
Xtr, Xdv = masked_texts(tr), masked_texts(dv)

if a.baselines:
    show("most frequent (train)", Ydv, MostFrequent().fit(Xtr, Ytr).predict(Xdv))
    show("keyword rules", Ydv, KeywordRules().predict(Xdv))
    show("keyword rules + WordNet", Ydv, KeywordRules(use_wordnet=True).predict(Xdv))

parts_X, parts_Y = [], []
if a.setting in ("ours", "ours_plus_external"):
    parts_X += Xtr; parts_Y.append(Ytr)
if a.setting in ("external", "ours_plus_external"):
    ex, Yex = load_split(a.external)
    parts_X += masked_texts(ex); parts_Y.append(Yex)

model = LinearEventClassifier(MODEL, C, FEATURES).fit(parts_X, np.vstack(parts_Y))
pred = model.predict(Xdv)
show(f"{MODEL} C={C} {FEATURES} | setting={a.setting}", Ydv, pred)
out = f"pred_{a.setting}_dev.csv"
write_pred(out, dv, pred)
print("wrote", out, f"({len(pred)} rows)")
