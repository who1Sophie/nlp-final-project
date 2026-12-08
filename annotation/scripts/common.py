"""Shared helpers: label list, CSV loading, Cohen's kappa, F1."""
import csv

EVENTS = ["PRODUCT_LAUNCH", "QUARTERLY_RESULTS", "LEGAL", "EXECUTIVE_CHANGE",
          "MERGER_ACQUISITION", "ANALYST_RATING", "SHAREHOLDER_RETURN", "OPERATIONS"]
ALL = EVENTS + ["NONE"]

SECTOR = {  # one company per sector in dev and test, two in train
    "AAPL": "Technology", "ORCL": "Technology", "NVDA": "Technology", "INTC": "Technology",
    "JPM": "Finance", "C": "Finance", "BAC": "Finance", "MS": "Finance",
    "XOM": "Energy", "SLB": "Energy", "COP": "Energy", "BP": "Energy",
    "JNJ": "Healthcare", "PFE": "Healthcare", "MRK": "Healthcare", "UNH": "Healthcare",
    "HD": "Retail & consumer", "AMZN": "Retail & consumer", "TGT": "Retail & consumer",
    "SBUX": "Retail & consumer",
}


def load(path, key="id"):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {r[key]: r for r in rows}, rows


def vec(row, labels=EVENTS):
    return [int(row[l]) for l in labels]


def kappa(a, b):
    """Cohen's kappa for two binary lists. None if undefined (both raters constant and equal)."""
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe == 1:
        return None
    return (po - pe) / (1 - pe)


def prf(gold, pred):
    tp = sum(g and p for g, p in zip(gold, pred))
    fp = sum((not g) and p for g, p in zip(gold, pred))
    fn = sum(g and (not p) for g, p in zip(gold, pred))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return tp, fp, fn, prec, rec, f1


def score(gold_rows, pred_rows, labels=EVENTS):
    """Per-label P/R/F1, macro-F1 over labels with support>0 in gold, micro-F1.
    gold_rows and pred_rows are aligned lists of dicts."""
    per, TP, FP, FN = {}, 0, 0, 0
    for l in labels:
        g = [int(r[l]) for r in gold_rows]
        p = [int(r[l]) for r in pred_rows]
        tp, fp, fn, pr, rc, f1 = prf(g, p)
        per[l] = dict(support=sum(g), tp=tp, fp=fp, fn=fn, p=pr, r=rc, f1=f1)
        TP += tp; FP += fp; FN += fn
    scored = [l for l in labels if per[l]["support"] > 0]
    macro = sum(per[l]["f1"] for l in scored) / len(scored)
    micro = 2 * TP / (2 * TP + FP + FN) if TP else 0.0
    exact = sum(vec(g, labels) == vec(p, labels) for g, p in zip(gold_rows, pred_rows)) / len(gold_rows)
    return dict(per=per, macro=macro, micro=micro, exact=exact, scored=scored)
