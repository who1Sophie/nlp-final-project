"""
Top up solo_extra_400.csv to 400 headlines, using sample_headlines.py's own filters.

Usage:  python top_up.py annotation_pool.csv solo_extra_400.csv raw_analyst_ratings.csv raw_partner_headlines.csv
Needs:  sample_headlines.py in the same folder
Writes: solo_extra_400_full.csv  = your solo_extra_400.csv (labels kept, if you started)
                                   + the new rows at the end (blank labels, ids from 789)

Where the 14 come from (edit NEED to change):
  - 12 replace Target's shortfall: only 8 of 20 Target headlines say "Target Corp", so the
    other 4 dev companies give 3 more each. Target's filter is left unchanged.
  - 2 replace the removed duplicates: 1 JPMorgan (#618), 1 Apple (#782).
For each company it walks the same seed-42 order as sample_headlines.py / extend_sample.py,
and skips any headline already used by ANY company (first 400 or this batch), so a roundup
filed under two tickers can't come back in.
"""
import re
import sys
import pandas as pd
import sample_headlines as sh

NEED = {"NVDA": 3, "BAC": 3, "COP": 3, "MRK": 3, "JPM": 1, "AAPL": 1}
TEST = {"INTC", "SBUX", "MS", "BP", "UNH"}
LABELS = ["PRODUCT_LAUNCH", "QUARTERLY_RESULTS", "LEGAL", "EXECUTIVE_CHANGE",
          "MERGER_ACQUISITION", "ANALYST_RATING", "SHAREHOLDER_RETURN",
          "OPERATIONS", "NONE"]
OUT = "solo_extra_400_full.csv"


def key(h):
    """Same text regardless of punctuation, case or word order."""
    return " ".join(sorted(set(re.sub(r"[^a-z0-9 ]", " ", str(h).replace("&amp;", "&").lower()).split())))


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    pool = pd.read_csv(sys.argv[1])
    extra = pd.read_csv(sys.argv[2], dtype=str, keep_default_na=False)
    df = sh.load(sys.argv[3:])
    assert not set(NEED) & TEST

    used = {key(h) for h in pool["headline"]} | {key(h) for h in extra["headline"]}
    next_id = int(extra["id"].astype(int).max()) + 1
    new_rows = []
    for ticker, n in NEED.items():
        sub = df[df["stock"] == ticker]
        about = sub[sub["headline"].map(sh.mentions(ticker)).astype(bool)]
        ranked = sh.dedupe(about.sample(frac=1, random_state=sh.SEED))
        got = 0
        for _, r in ranked.iterrows():
            k = key(r["headline"])
            if k in used:
                continue
            used.add(k)
            new_rows.append({"id": str(next_id), "ticker": ticker, "company": sh.NAMES[ticker][0],
                             "date": str(r["date"])[:10], "headline": r["headline"]})
            next_id += 1
            got += 1
            if got == n:
                break
        flag = "" if got == n else f"   <-- SHORT by {n - got}"
        print(f"{ticker:5} {sh.NAMES[ticker][0]:18} added {got}/{n}{flag}")

    add = pd.DataFrame(new_rows)
    for c in LABELS + ["unsure", "notes"]:
        add[c] = ""
    full = pd.concat([extra, add[extra.columns]], ignore_index=True)
    full.to_csv(OUT, index=False)
    print(f"\nWrote {OUT}: {len(extra)} existing + {len(add)} new = {len(full)} rows "
          f"(new ids {new_rows[0]['id']}-{new_rows[-1]['id']})" if new_rows else "nothing added")


if __name__ == "__main__":
    main()
