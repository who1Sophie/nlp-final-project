"""Scoring: per-label P/R/F1 + support, macro-F1, micro-F1, and bootstrap 95% ranges.

Score prediction files against the gold file (any number of files):
  python score.py data/dev.csv results/pred_ours_dev.csv results/pred_ours_embed_dev.csv

Compare two prediction files head-to-head (paired bootstrap):
  python score.py data/dev.csv results/pred_ours_dev.csv --compare results/pred_ours_embed_dev.csv
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, f1_score
from data import EVENT_LABELS


def score(Y_true, Y_pred):
    p, r, f, sup = precision_recall_fscore_support(
        Y_true, Y_pred, average=None, zero_division=0)
    table = pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": sup},
                         index=EVENT_LABELS)
    has_support = sup > 0
    summary = {
        # Labels with no gold examples have undefined F1, so we report both versions.
        "macro_f1_all8": f1_score(Y_true, Y_pred, average="macro", zero_division=0),
        "macro_f1_supported": f[has_support].mean() if has_support.any() else 0.0,
        "n_labels_with_support": int(has_support.sum()),
        "micro_f1": f1_score(Y_true, Y_pred, average="micro", zero_division=0),
    }
    return table, summary


def show(name, Y_true, Y_pred):
    table, s = score(Y_true, Y_pred)
    print(f"\n=== {name} ===")
    print(table.round(3).to_string())
    print(f"macro-F1 (all 8, zero-support=0): {s['macro_f1_all8']:.3f} | "
          f"macro-F1 (labels with support, n={s['n_labels_with_support']}): "
          f"{s['macro_f1_supported']:.3f} | micro-F1: {s['micro_f1']:.3f}")
    return s


def load_pred(path, ids):
    """Read a pred_*.csv (id,date,sentence,labels) as a 0/1 matrix in the order of `ids`."""
    df = pd.read_csv(path).set_index("id")
    missing = set(ids) - set(df.index)
    if missing:
        raise ValueError(f"{path} is missing {len(missing)} ids, e.g. {sorted(missing)[:5]}")
    labs = df.loc[list(ids), "labels"].fillna("NONE").astype(str)
    return np.array([[int(l in s.split(";")) for l in EVENT_LABELS] for s in labs])


def _macro(Yt, Yp):
    return f1_score(Yt, Yp, average="macro", zero_division=0)


def _micro(Yt, Yp):
    return f1_score(Yt, Yp, average="micro", zero_division=0)


def bootstrap(Y_true, Y_pred, Y_pred2=None, n=2000, seed=0):
    """Resample headlines with replacement n times.

    One model: returns {metric: (low, high)} 95% ranges for macro-F1 and micro-F1.
    Two models: returns {metric: (low, high, share_of_resamples_where_model2_wins)}
    for the difference model2 - model1.
    """
    rng = np.random.default_rng(seed)
    out = {"macro_f1": [], "micro_f1": []}
    for _ in range(n):
        i = rng.integers(0, len(Y_true), len(Y_true))
        for k, fn in (("macro_f1", _macro), ("micro_f1", _micro)):
            v = fn(Y_true[i], Y_pred[i])
            if Y_pred2 is not None:
                v = fn(Y_true[i], Y_pred2[i]) - v
            out[k].append(v)
    res = {}
    for k, v in out.items():
        v = np.array(v)
        lo, hi = np.percentile(v, [2.5, 97.5])
        res[k] = (lo, hi) if Y_pred2 is None else (lo, hi, float((v > 0).mean()))
    return res


if __name__ == "__main__":
    from data import load_split
    ap = argparse.ArgumentParser()
    ap.add_argument("gold", help="gold file, e.g. data/dev.csv")
    ap.add_argument("preds", nargs="+", help="one or more pred_*.csv files")
    ap.add_argument("--compare", help="a second pred file to compare against the first one in preds")
    ap.add_argument("--n", type=int, default=2000, help="bootstrap resamples")
    ap.add_argument("--quiet", action="store_true", help="skip the per-label tables")
    a = ap.parse_args()

    gold, Y = load_split(a.gold)
    ids = list(gold["id"])
    if a.compare:
        A, B = load_pred(a.preds[0], ids), load_pred(a.compare, ids)
        print(f"A = {a.preds[0]}\nB = {a.compare}")
        print(f"A: macro-F1 {_macro(Y, A):.3f}  micro-F1 {_micro(Y, A):.3f}")
        print(f"B: macro-F1 {_macro(Y, B):.3f}  micro-F1 {_micro(Y, B):.3f}")
        for k, (lo, hi, win) in bootstrap(Y, A, B, n=a.n).items():
            print(f"{k} B-A: 95% range [{lo:+.3f}, {hi:+.3f}]  B better in {win:.0%} of resamples")
    else:
        rows = []
        for path in a.preds:
            P = load_pred(path, ids)
            if not a.quiet:
                show(path, Y, P)
            ci = bootstrap(Y, P, n=a.n)
            rows.append({"file": path,
                         "macro_f1": round(_macro(Y, P), 3),
                         "macro_95%": f"{ci['macro_f1'][0]:.3f}-{ci['macro_f1'][1]:.3f}",
                         "micro_f1": round(_micro(Y, P), 3),
                         "micro_95%": f"{ci['micro_f1'][0]:.3f}-{ci['micro_f1'][1]:.3f}"})
        print("\n=== summary with bootstrap 95% ranges ===")
        print(pd.DataFrame(rows).to_string(index=False))
