"""Macro-F1 over the event types with at least MIN_SUPPORT gold headlines (Section 7.2).

On test, PRODUCT_LAUNCH and EXECUTIVE_CHANGE have one gold headline each, so each
of them moves eight-type macro-F1 by 0.125. This script re-scores the frozen test
predictions over the remaining six types. It trains nothing and changes no model.

  python score_six_labels.py
  python score_six_labels.py --gold data/test.csv \
      --a results/test/pred_keyword_rules_test.csv --b results/test/pred_ours_embed_test.csv
"""
import argparse
import numpy as np
from sklearn.metrics import f1_score
from data import EVENT_LABELS, load_split
from score import load_pred


def macro(Y, P, cols):
    return f1_score(Y[:, cols], P[:, cols], average="macro", zero_division=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="data/test.csv")
    ap.add_argument("--a", default="results/test/pred_keyword_rules_test.csv", help="system A (rules)")
    ap.add_argument("--b", default="results/test/pred_ours_embed_test.csv", help="system B (main system)")
    ap.add_argument("--min-support", type=int, default=3)
    ap.add_argument("--n", type=int, default=2000, help="bootstrap resamples")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    gold, Y = load_split(a.gold)
    ids = list(gold["id"])
    A, B = load_pred(a.a, ids), load_pred(a.b, ids)

    support = Y.sum(axis=0)
    cols = [i for i, s in enumerate(support) if s >= a.min_support]
    all8 = list(range(len(EVENT_LABELS)))
    print("Gold headlines per type:")
    for lab, s in zip(EVENT_LABELS, support):
        print(f"  {lab:20s} {int(s):3d}{'' if s >= a.min_support else '  (left out)'}")

    print(f"\n{'':6s} {'macro-F1 (8 types)':>20s} {'macro-F1 (' + str(len(cols)) + ' types)':>20s}")
    for name, P, path in (("A", A, a.a), ("B", B, a.b)):
        print(f"{name:6s} {macro(Y, P, all8):20.3f} {macro(Y, P, cols):20.3f}   {path}")

    # Paired bootstrap on the reduced label set: same resampled headlines for both systems.
    rng = np.random.default_rng(a.seed)
    diffs = []
    for _ in range(a.n):
        i = rng.integers(0, len(Y), len(Y))
        diffs.append(macro(Y[i], B[i], cols) - macro(Y[i], A[i], cols))
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"\nB - A over {len(cols)} types: 95% range [{lo:+.3f}, {hi:+.3f}], "
          f"B better in {(diffs > 0).mean():.1%} of {a.n} resamples")
