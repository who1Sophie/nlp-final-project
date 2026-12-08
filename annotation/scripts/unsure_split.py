import sys
import numpy as np
import pandas as pd

LABELS = ["PRODUCT_LAUNCH", "QUARTERLY_RESULTS", "LEGAL", "EXECUTIVE_CHANGE",
          "MERGER_ACQUISITION", "ANALYST_RATING", "SHAREHOLDER_RETURN", "OPERATIONS"]
TEST_TICKERS = {"INTC", "SBUX", "MS", "BP", "UNH"}

def kappa(x, y):
    x, y = np.asarray(x), np.asarray(y)
    po = (x == y).mean()
    px, py = x.mean(), y.mean()
    pe = px * py + (1 - px) * (1 - py)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)

a = pd.read_csv(sys.argv[1]).set_index("id")
b = pd.read_csv(sys.argv[2]).set_index("id").loc[a.index]

flagged = (a["unsure"] == 1) | (b["unsure"] == 1)
test = a["ticker"].isin(TEST_TICKERS)

def report(name, mask):
    A, B = a.loc[mask], b.loc[mask]
    n = int(mask.sum())
    exact = int((A[LABELS + ["NONE"]].values == B[LABELS + ["NONE"]].values).all(axis=1).sum())
    print(f"\n=== {name}: n={n}, exact match {exact}/{n} ({exact/n:.0%}) ===")
    print(f"{'label':<20}{'A':>4}{'B':>4}{'dis':>5}{'kappa':>8}")
    ks = []
    for L in LABELS:
        k = kappa(A[L], B[L])
        ks.append(k)
        shown = "undef" if np.isnan(k) else f"{k:.2f}"
        print(f"{L:<20}{A[L].sum():>4}{B[L].sum():>4}{(A[L] != B[L]).sum():>5}{shown:>8}")
    defined = [k for k in ks if not np.isnan(k)]
    pooled = kappa(A[LABELS].values.ravel(), B[LABELS].values.ravel())
    print(f"mean kappa ({len(defined)} defined labels): {np.mean(defined):.3f}")
    print(f"pooled kappa: {pooled:.3f}")

report("All 150", flagged | ~flagged)
report("Flagged (either unsure)", flagged)
report("Unflagged (neither unsure)", ~flagged)
report("Test, flagged", test & flagged)
report("Test, unflagged", test & ~flagged)

print(f"\nUnsure rate: A {int(a['unsure'].sum())}, B {int(b['unsure'].sum())}, "
      f"both {int(((a['unsure'] == 1) & (b['unsure'] == 1)).sum())}")
print(f"Disagreements inside flagged rows: "
      f"{int((a.loc[flagged, LABELS] != b.loc[flagged, LABELS]).any(axis=1).sum())} of "
      f"{int((a[LABELS] != b[LABELS]).any(axis=1).sum())}")