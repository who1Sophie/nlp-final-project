"""
Extend the first sample with 400 more headlines, using sample_headlines.py's own code.

Usage:  python extend_sample.py annotation_pool.csv raw_analyst_ratings.csv raw_partner_headlines.csv
Needs:  sample_headlines.py in the same folder (its filters, seed and dedupe are reused as is)
Writes: solo_extra_400.csv   ids 401-800, blank label columns, same columns as solo_train_120.csv

How it works
  sample_headlines.py shuffles each company's usable headlines with seed 42 and takes the
  first 20. Re-running that exact step on the same archive gives the same order, so the
  first 20 are your existing headlines and the next ones are new. This script checks that
  the first 20 match annotation_pool.csv before taking anything, then takes the next
  EXTRA[split] per company. Test companies are skipped so the test set stays the 100
  double-annotated headlines.
"""
import sys
import pandas as pd
import sample_headlines as sh

EXTRA = {"train": 30, "dev": 20}   # 10 train x 30 + 5 dev x 20 = 400
FIRST_NEW_ID = 401
LABELS = ["PRODUCT_LAUNCH", "QUARTERLY_RESULTS", "LEGAL", "EXECUTIVE_CHANGE",
          "MERGER_ACQUISITION", "ANALYST_RATING", "SHAREHOLDER_RETURN",
          "OPERATIONS", "NONE"]


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    pool = pd.read_csv(sys.argv[1])
    pool["split"] = pool["split"].str.strip().str.lower()
    df = sh.load(sys.argv[2:])

    rows, problems = [], []
    print(f"Seed {sh.SEED}, near-dup threshold {sh.NEAR_DUP}; reusing sample_headlines.py filters.")
    for ticker, first in pool.groupby("ticker", sort=True):
        split = first["split"].iloc[0]
        if split == "test":
            continue
        sub = df[df["stock"] == ticker]
        about = sub[sub["headline"].map(sh.mentions(ticker)).astype(bool)]
        ranked = sh.dedupe(about.sample(frac=1, random_state=sh.SEED))["headline"].tolist()

        # sanity check: the first 20 must be exactly the headlines already sampled
        old = set(first["headline"].str.replace("&amp;", "&").str.strip())
        if set(ranked[:sh.PER_COMPANY]) != old:
            problems.append(ticker)
            print(f"{ticker:5} first {sh.PER_COMPANY} do NOT match annotation_pool.csv -> skipped")
            continue

        new = [h for h in ranked[sh.PER_COMPANY:] if h not in old][:EXTRA[split]]
        dates = about.drop_duplicates("headline").set_index("headline")["date"]
        flag = "" if len(new) == EXTRA[split] else f"   <-- SHORT by {EXTRA[split] - len(new)}"
        print(f"{ticker:5} {sh.NAMES[ticker][0]:18} {split:5} usable {len(ranked):5}  new {len(new)}/{EXTRA[split]}{flag}")
        for h in new:
            rows.append({"ticker": ticker, "company": sh.NAMES[ticker][0],
                         "date": str(dates[h])[:10], "headline": h})

    if problems:
        sys.exit(f"Stopped: {problems} did not reproduce the first sample. Use the same raw files, "
                 "in the same order, as when you made annotation_pool.csv.")
    out = pd.DataFrame(rows).sample(frac=1, random_state=sh.SEED).reset_index(drop=True)
    out.insert(0, "id", range(FIRST_NEW_ID, FIRST_NEW_ID + len(out)))
    for c in LABELS + ["unsure", "notes"]:
        out[c] = ""
    out.to_csv("solo_extra_400.csv", index=False)
    print(f"\nWrote solo_extra_400.csv: {len(out)} headlines, ids {FIRST_NEW_ID}-{FIRST_NEW_ID + len(out) - 1}")


if __name__ == "__main__":
    main()
