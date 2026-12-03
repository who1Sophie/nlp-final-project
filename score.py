"""Scoring: per-label P/R/F1 + support, macro-F1, micro-F1."""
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
