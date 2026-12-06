"""Error analysis: which dev headlines a model gets wrong, and how.

  python error_analysis.py --gold data/dev.csv --pred results/pred_ours_embed_dev.csv \
      --other results/pred_ours_dev.csv --out results/errors

Writes to --out:
  errors_<name>.csv      every dev headline the model got wrong, with an error type
  label_errors_<name>.csv  per label: false positives (FP) and false negatives (FN), with headlines
  disagreements.csv      headlines where --pred and --other disagree, and which one was right
Prints a short summary.

Error types (one per headline):
  false_event   gold is NONE, model predicted an event
  missed_event  gold has an event, model predicted NONE
  wrong_label   both have events but the label sets differ (includes partly right multi-label rows)
"""
import argparse
import os
import pandas as pd
from data import EVENT_LABELS, load_split, masked_texts
from score import load_pred


def labels_str(row):
    return ";".join(l for l, v in zip(EVENT_LABELS, row) if v) or "NONE"


def error_type(g, p):
    if (g == p).all():
        return "correct"
    if g.sum() == 0:
        return "false_event"
    if p.sum() == 0:
        return "missed_event"
    return "wrong_label"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True, help="model to analyse")
    ap.add_argument("--other", help="second model, for the disagreement table")
    ap.add_argument("--out", default="results/errors")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    gold, Y = load_split(a.gold)
    raw = pd.read_csv(a.gold)
    ids = list(gold["id"])
    masked = masked_texts(gold)
    name = os.path.basename(a.pred).replace("pred_", "").replace("_dev.csv", "")

    P = load_pred(a.pred, ids)
    df = pd.DataFrame({
        "id": ids, "company": gold["company"], "headline": gold["headline"],
        "masked_headline": masked,
        "gold": [labels_str(r) for r in Y], "pred": [labels_str(r) for r in P],
        "error_type": [error_type(g, p) for g, p in zip(Y, P)],
        "annotator_unsure": raw["unsure"] if "unsure" in raw else "",
        "annotator_notes": raw["notes"] if "notes" in raw else "",
    })
    errs = df[df.error_type != "correct"].sort_values(["error_type", "gold", "pred"])
    errs.to_csv(f"{a.out}/errors_{name}.csv", index=False)

    rows = []
    for j, lab in enumerate(EVENT_LABELS):
        for kind, mask in (("FP", (P[:, j] == 1) & (Y[:, j] == 0)),
                           ("FN", (P[:, j] == 0) & (Y[:, j] == 1))):
            for i in mask.nonzero()[0]:
                rows.append({"label": lab, "kind": kind, "id": ids[i],
                             "gold": df.gold[i], "pred": df.pred[i], "headline": df.headline[i],
                             "annotator_unsure": df.annotator_unsure[i]})
    lab_err = pd.DataFrame(rows)
    lab_err.to_csv(f"{a.out}/label_errors_{name}.csv", index=False)

    print(f"=== {a.pred}: {len(errs)} of {len(df)} dev headlines wrong ===")
    print(df.error_type.value_counts().to_string())
    print("\nPer label (FP = predicted but wrong, FN = missed):")
    counts = lab_err.groupby(["label", "kind"]).size().unstack(fill_value=0) if len(lab_err) else pd.DataFrame()
    print(counts.reindex(EVENT_LABELS, fill_value=0).to_string())
    if "unsure" in raw:
        u = errs.annotator_unsure.fillna(0).astype(int)
        print(f"\nWrong headlines the annotator marked unsure: {u.sum()} of {len(errs)} "
              f"(unsure in all of dev: {int(raw.unsure.fillna(0).sum())} of {len(raw)})")

    if a.other:
        O = load_pred(a.other, ids)
        other = os.path.basename(a.other).replace("pred_", "").replace("_dev.csv", "")
        right_p = (P == Y).all(1)
        right_o = (O == Y).all(1)
        dis = pd.DataFrame({
            "id": ids, "headline": gold["headline"], "gold": df.gold,
            f"pred_{name}": df.pred, f"pred_{other}": [labels_str(r) for r in O],
            "who_was_right": ["both wrong" if not (x or y) else name if x else other
                              for x, y in zip(right_p, right_o)],
        })[(P != O).any(1)].sort_values("who_was_right")
        dis.to_csv(f"{a.out}/disagreements.csv", index=False)
        print(f"\nDisagreements between {name} and {other}: {len(dis)} headlines")
        print(dis.who_was_right.value_counts().to_string())
    print(f"\nFiles written to {a.out}/")


if __name__ == "__main__":
    main()
