"""
Sample headlines for annotation from the Benzinga headline archive (Kaggle:
"Massive Stock News Analysis DB for NLP Backtests").

Usage:  python sample_headlines.py raw_analyst_ratings.csv raw_partner_headlines.csv
Output: annotation_pool.csv  - one row per headline, shuffled, with empty 0/1 label columns
        company_choices.txt  - which company filled each slot and why (keep it for the paper)
Needs:  pip install pandas

What it does
  1. Keeps only headlines that actually name the company (name or ticker). The archive
     files market roundups ("38 Stocks Moving...") under every stock they mention,
     so without this about half the rows are not about the company at all.
     This filters on the company, not on event words, so it does not bias toward
     any event type.
  2. Removes exact and near-duplicate headlines (same story, different outlet).
  3. Each sector has 4 slots (2 train, 1 dev, 1 test). Each slot lists a first-choice
     company and backups. The first company with enough headlines fills the slot.
     Availability is the only reason a backup is used, so the split stays fixed
     in advance and is not chosen by how hard a company looks.
  4. Samples PER_COMPANY headlines per company at random (fixed seed) and shuffles.
"""
import sys, re
import pandas as pd

PER_COMPANY = 20
SEED = 42          # fixed so the sample is reproducible (report it in the paper)
NEAR_DUP = 0.8     # word-overlap (Jaccard) at or above this = same story, keep only one

# ticker -> (display name, regex of names that count as a mention)
NAMES = {
    # technology
    "AAPL": ("Apple", r"Apple"), "MSFT": ("Microsoft", r"Microsoft"),
    "NVDA": ("Nvidia", r"Nvidia"), "INTC": ("Intel", r"Intel(?!l)"),
    "AMD": ("AMD", r"Advanced Micro Devices"), "ORCL": ("Oracle", r"Oracle"),
    "CSCO": ("Cisco", r"Cisco"), "QCOM": ("Qualcomm", r"Qualcomm"),
    "IBM": ("IBM", r"International Business Machines"),
    # retail & consumer
    "AMZN": ("Amazon", r"Amazon"), "WMT": ("Walmart", r"Wal-?mart|Sam's Club"),
    "COST": ("Costco", r"Costco"), "SBUX": ("Starbucks", r"Starbucks"),
    "TGT": ("Target", r"Target Corp"), "HD": ("Home Depot", r"Home Depot"),
    "MCD": ("McDonald's", r"McDonald"), "NKE": ("Nike", r"Nike"),
    "LOW": ("Lowe's", r"Lowe's"), "KR": ("Kroger", r"Kroger"),
    # finance
    "JPM": ("JPMorgan Chase", r"JPMorgan|JP Morgan|J\.P\. Morgan"),
    "GS": ("Goldman Sachs", r"Goldman"), "BAC": ("Bank of America", r"Bank of America|BofA"),
    "MS": ("Morgan Stanley", r"Morgan Stanley"), "C": ("Citigroup", r"Citigroup|Citi\b"),
    "WFC": ("Wells Fargo", r"Wells Fargo"), "AXP": ("American Express", r"American Express|Amex"),
    # energy
    "XOM": ("ExxonMobil", r"Exxon"), "CVX": ("Chevron", r"Chevron"),
    "COP": ("ConocoPhillips", r"Conoco"), "BP": ("BP", r"(?!)"),
    "SLB": ("Schlumberger", r"Schlumberger"), "OXY": ("Occidental", r"Occidental"),
    "EOG": ("EOG Resources", r"(?!)"), "HAL": ("Halliburton", r"Halliburton"),
    # healthcare
    "PFE": ("Pfizer", r"Pfizer"), "JNJ": ("Johnson & Johnson", r"Johnson &(amp;)? Johnson|J&J|Janssen"),
    "MRK": ("Merck", r"Merck(?! KGaA)"), "UNH": ("UnitedHealth Group", r"UnitedHealth"),
    "ABBV": ("AbbVie", r"AbbVie"), "BMY": ("Bristol-Myers Squibb", r"Bristol-Myers"),
    "AMGN": ("Amgen", r"Amgen"), "LLY": ("Eli Lilly", r"Lilly"),
}

# sector -> list of (split, [first choice, backups...]); fixed BEFORE looking at headlines
SLOTS = {
    "Technology": [("train", ["AAPL"]), ("train", ["MSFT", "ORCL", "CSCO", "QCOM", "IBM"]),
                   ("dev", ["NVDA", "AMD"]), ("test", ["INTC", "QCOM", "CSCO"])],
    "Retail & consumer": [("train", ["AMZN"]), ("train", ["WMT", "HD", "MCD", "NKE", "LOW"]),
                          ("dev", ["COST", "TGT", "KR", "LOW"]), ("test", ["SBUX", "MCD", "NKE"])],
    "Finance": [("train", ["JPM"]), ("train", ["GS", "C", "WFC", "AXP"]),
                ("dev", ["BAC", "WFC", "C"]), ("test", ["MS", "AXP", "WFC"])],
    "Energy": [("train", ["XOM"]), ("train", ["CVX", "SLB", "OXY", "HAL"]),
               ("dev", ["COP", "OXY", "EOG"]), ("test", ["BP", "HAL", "SLB"])],
    "Healthcare": [("train", ["PFE"]), ("train", ["JNJ", "ABBV", "BMY"]),
                   ("dev", ["MRK", "AMGN", "LLY"]), ("test", ["UNH", "ABBV", "BMY"])],
}
LABELS = ["PRODUCT_LAUNCH", "QUARTERLY_RESULTS", "LEGAL", "EXECUTIVE_CHANGE",
          "MERGER_ACQUISITION", "ANALYST_RATING", "SHAREHOLDER_RETURN",
          "SUPPLY_CHAIN", "NONE"]


def load(paths):
    frames = []
    for p in paths:
        df = pd.read_csv(p)
        df.columns = [c.strip().lower() for c in df.columns]
        df = df.rename(columns={"title": "headline", "ticker": "stock"})
        missing = {"headline", "stock", "date"} - set(df.columns)
        if missing:
            sys.exit(f"{p} is missing columns {missing}; found {list(df.columns)}")
        frames.append(df[["headline", "stock", "date"]])
    df = pd.concat(frames, ignore_index=True)
    df["stock"] = df["stock"].astype(str).str.strip().str.upper()
    df["headline"] = df["headline"].astype(str).str.replace("&amp;", "&").str.strip()
    return df[df["stock"].isin(NAMES) & (df["headline"] != "")]


RATING_VERB = re.compile(r"\b(Maintains|Upgrades?|Downgrades?|Initiates|Reiterates|Assumes|Resumes)\b")


def mentions(ticker):
    """True if the headline is about this company: it names the company, and the company
    is not just the bank issuing a rating on someone else ("Morgan Stanley Upgrades Apple")."""
    name_re = re.compile(r"\b(" + NAMES[ticker][1] + r")", re.I)
    tick_re = re.compile(r"(?<![A-Za-z])" + re.escape(ticker) + r"(?![A-Za-z])")  # case-sensitive

    def check(h):
        hits = [m.start() for m in name_re.finditer(h)] + [m.start() for m in tick_re.finditer(h)]
        if not hits:
            return False
        verb = RATING_VERB.search(h)
        if verb and all(p < verb.start() for p in hits):
            return False  # company only appears as the analyst firm
        return True
    return check


def words(h):
    return set(re.sub(r"[^a-z0-9 ]", " ", h.lower()).split())


def dedupe(sub):
    sub = sub.assign(key=sub["headline"].map(lambda h: " ".join(sorted(words(h)))))
    sub = sub.drop_duplicates(subset="key")
    kept, kept_sets = [], []
    for idx, h in sub["headline"].items():
        w = words(h)
        if any(len(w & k) / max(len(w | k), 1) >= NEAR_DUP for k in kept_sets):
            continue
        kept.append(idx)
        kept_sets.append(w)
    return sub.loc[kept]


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    df = load(sys.argv[1:])

    pools, counts = {}, {}
    for t in NAMES:
        sub = df[df["stock"] == t]
        about = sub[sub["headline"].map(mentions(t)).astype(bool)] if len(sub) else sub
        pools[t] = dedupe(about.sample(frac=1, random_state=SEED))
        counts[t] = (len(sub), len(pools[t]))

    rows, log, used, unfilled = [], [], set(), []
    for sector, slots in SLOTS.items():
        for split, choices in slots:
            pick = next((t for t in choices if t not in used and counts[t][1] >= PER_COMPANY), None)
            tried = ", ".join(f"{t} {counts[t][1]}" for t in choices)
            if pick is None:
                unfilled.append(f"{sector}/{split}")
                log.append(f"{sector:18} {split:5} -> NONE FILLED  (usable headlines: {tried})")
                continue
            used.add(pick)
            note = "" if pick == choices[0] else f"  (replaces {choices[0]}: only {counts[choices[0]][1]} usable)"
            log.append(f"{sector:18} {split:5} -> {pick:5} {NAMES[pick][0]}{note}")
            for _, r in pools[pick].head(PER_COMPANY).iterrows():
                rows.append({"ticker": pick, "company": NAMES[pick][0], "sector": sector,
                             "split": split, "date": str(r["date"])[:10], "headline": r["headline"]})

    out = pd.DataFrame(rows).sample(frac=1, random_state=SEED).reset_index(drop=True)
    out.insert(0, "id", range(1, len(out) + 1))
    for lab in LABELS:
        out[lab] = ""
    out["unsure"] = ""
    out["notes"] = ""
    out.to_csv("annotation_pool.csv", index=False)

    header = (f"Seed {SEED}, {PER_COMPANY} per company, near-dup threshold {NEAR_DUP}.\n"
              f"'usable' = unique headlines that name the company.\n")
    with open("company_choices.txt", "w") as f:
        f.write(header + "\n".join(log) + "\n")
    print(header + "\n".join(log))
    print(f"\nWrote annotation_pool.csv: {len(out)} headlines "
          f"({', '.join(f'{s} {n}' for s, n in out['split'].value_counts().items())})")
    if unfilled:
        print("No company had enough headlines for:", ", ".join(unfilled),
              "-> add more backup tickers to SLOTS for that sector")


if __name__ == "__main__":
    main()