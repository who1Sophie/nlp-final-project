"""
Split the 400 sampled headlines into the full-round labeling files.

Usage:  python make_round_files.py all_400.csv pilot_final.csv
Needs:  the master sheet with columns id, ticker, company, split (train/dev/test), date, headline
Writes: double_150.csv     100 test + 50 train (5 per train company), both annotators
        solo_dev_100.csv   all 100 dev, Enkhriimaa only
        solo_train_120.csv remaining 120 train, Enkhriimaa only
The 30 pilot rows are left out (they already have final labels).
Rows are shuffled so test and train are mixed; the split column is hidden
so annotators can't tell which rows are test. Fixed seed = same files every run.
"""
import sys
import pandas as pd

LABELS = ["PRODUCT_LAUNCH", "QUARTERLY_RESULTS", "LEGAL", "EXECUTIVE_CHANGE",
          "MERGER_ACQUISITION", "ANALYST_RATING", "SHAREHOLDER_RETURN",
          "OPERATIONS", "NONE"]
KEEP = ["id", "ticker", "company", "date", "headline"]
SEED = 42


def blank(d):
    d = d[KEEP].copy()
    for l in LABELS:
        d[l] = ""
    d["unsure"] = ""
    d["notes"] = ""
    return d


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    full = pd.read_csv(sys.argv[1])
    pilot_ids = set(pd.read_csv(sys.argv[2]).id)
    full["split"] = full["split"].str.strip().str.lower()

    if full.id.duplicated().any():
        sys.exit(f"Duplicate ids: {sorted(full.id[full.id.duplicated()])}")
    missing = pilot_ids - set(full.id)
    if missing:
        sys.exit(f"Pilot ids not in the master sheet: {sorted(missing)}")

    test = full[full.split == "test"]
    dev = full[full.split == "dev"]
    train = full[(full.split == "train") & ~full.id.isin(pilot_ids)]
    print(f"test {len(test)}, dev {len(dev)}, train after removing {len(pilot_ids)} pilot rows {len(train)}")

    # 50 train rows for double labeling: 5 per company, so every company is represented
    per_co = 50 // train.company.nunique()
    sizes = train.company.value_counts()
    train_double = pd.concat([train[train.company == c].sample(n=min(per_co, sizes[c]), random_state=SEED)
                              for c in sorted(sizes.index)])
    short = 50 - len(train_double)
    if short > 0:  # uneven companies: top up at random from what's left
        rest = train[~train.id.isin(train_double.id)]
        train_double = pd.concat([train_double, rest.sample(n=short, random_state=SEED)])
    train_solo = train[~train.id.isin(train_double.id)]

    double = pd.concat([test, train_double]).sample(frac=1, random_state=SEED)
    files = {"double_150.csv": double,
             "solo_dev_100.csv": dev.sample(frac=1, random_state=SEED),
             "solo_train_120.csv": train_solo.sample(frac=1, random_state=SEED)}
    for name, d in files.items():
        blank(d).to_csv(name, index=False)
        print(f"wrote {name}: {len(d)} rows")

    # key file for you only: which double_150 rows are test vs train
    double[["id", "company", "split"]].to_csv("double_150_key.csv", index=False)
    print("wrote double_150_key.csv (keep this yourself; don't send it to Syed)")

    used = set(double.id) | set(dev.id) | set(train_solo.id) | pilot_ids
    assert used == set(full.id) and len(used) == len(full), "some rows were lost or repeated"
    print("check: every headline is in exactly one file (or the pilot)")


if __name__ == "__main__":
    main()
