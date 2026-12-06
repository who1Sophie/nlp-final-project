"""One experiment = one setting, same model/settings every time.

  python run_experiment.py --setting ours --train train.csv --dev dev.csv
  python run_experiment.py --setting external --external ext.csv --train train.csv --dev dev.csv
  python run_experiment.py --setting ours_plus_external --external ext.csv --train train.csv --dev dev.csv

Add --model embed to use the sentence-embedding model instead of TF-IDF.

Writes pred_<setting>_dev.csv (TF-IDF) or pred_<setting>_embed_dev.csv (embed),
columns id,date,sentence,labels. Never pass test.csv here.
"""
import argparse
import numpy as np
from data import load_split, masked_texts, write_pred
from classifier import LinearEventClassifier
from embed_classifier import EmbedEventClassifier
from baselines import MostFrequent, KeywordRules
from score import show

# FROZEN after tuning on dev (see tune.py). Same for all three settings.
MODEL, C, FEATURES = "logreg", 0.1, "both"
EMBED_C = 0.3   # FROZEN for --model embed (python tune.py --embed, best macro-F1 on dev)

ap = argparse.ArgumentParser()
ap.add_argument("--setting", required=True, choices=["ours", "external", "ours_plus_external"])
ap.add_argument("--train", required=True); ap.add_argument("--dev", required=True)
ap.add_argument("--external"); ap.add_argument("--baselines", action="store_true")
ap.add_argument("--model", choices=["tfidf", "embed"], default="tfidf")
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

if a.model == "embed":
    model, name, suffix = EmbedEventClassifier(EMBED_C), f"embed C={EMBED_C}", "_embed"
else:
    model, name, suffix = LinearEventClassifier(MODEL, C, FEATURES), f"{MODEL} C={C} {FEATURES}", ""
pred = model.fit(parts_X, np.vstack(parts_Y)).predict(Xdv)
show(f"{name} | setting={a.setting}", Ydv, pred)
out = f"pred_{a.setting}{suffix}_dev.csv"
write_pred(out, dv, pred)
print("wrote", out, f"({len(pred)} rows)")
