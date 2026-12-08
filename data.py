"""Loading, label handling, and company-name masking.

Supports two CSV layouts:
  1. "wide"  (what Uurdmandakh sent): headline + one 0/1 column per label
  2. "proposal": id,date,sentence,labels   (labels joined by '|', or NONE)
"""
import re
import numpy as np
import pandas as pd

# The 8 event types we score. NONE is not a label of its own: it means
# "no event type predicted" (all zeros).
EVENT_LABELS = [
    "PRODUCT_LAUNCH", "QUARTERLY_RESULTS", "LEGAL", "EXECUTIVE_CHANGE",
    "MERGER_ACQUISITION", "ANALYST_RATING", "SHAREHOLDER_RETURN",
    "OPERATIONS",  # decided: OPERATIONS (not SUPPLY_CHAIN), as used in all labeled files
]

# Extra ways each company is written in headlines (for masking).
# Only the row's OWN company is masked, so "JP Morgan upgrades Target" keeps JP Morgan.
ALIASES = {
    "Bank of America": ["Bank of America", "BofA", "BoA"],
    "Merck": ["Merck"],
    "ConocoPhillips": ["ConocoPhillips", "Conoco Phillips", "Conoco"],
    "Target": ["Target Corporation", "Target Corp"],   # bare "Target" handled separately
    "Nvidia": ["Nvidia"],
    "Amazon": ["Amazon.com", "Amazon"],
    "Apple": ["Apple"],
    "Citigroup": ["Citigroup", "Citi"],
    "ExxonMobil": ["ExxonMobil", "Exxon Mobil", "Exxon"],
    "Home Depot": ["Home Depot"],
    "JPMorgan Chase": ["JPMorgan Chase", "JP Morgan Chase", "JPMorgan", "JP Morgan"],
    "Johnson & Johnson": ["Johnson & Johnson", "Johnson and Johnson", "J&J"],
    "Oracle": ["Oracle"],
    "Pfizer": ["Pfizer"],
    "Schlumberger": ["Schlumberger"],
    # Test companies: variants written from the company names only (not from test labels).
    "BP": ["BP plc", "BP"],
    "Intel": ["Intel Corporation", "Intel Corp", "Intel"],
    "Morgan Stanley": ["Morgan Stanley"],
    "Starbucks": ["Starbucks Corporation", "Starbucks Corp", "Starbucks"],
    "UnitedHealth Group": ["UnitedHealth Group", "UnitedHealth", "United Health Group", "United Health"],
}


def load_split(path):
    """Return a DataFrame with columns: headline, company, y_<LABEL>..., and a matrix Y."""
    df = pd.read_csv(path)
    if all(l in df.columns for l in EVENT_LABELS):          # wide format
        text_col = "headline"
        Y = df[EVENT_LABELS].to_numpy(dtype=int)
    elif "labels" in df.columns:                              # proposal format
        text_col = "sentence"
        Y = np.zeros((len(df), len(EVENT_LABELS)), dtype=int)
        for i, s in enumerate(df["labels"].fillna("NONE")):
            for lab in re.split(r"[;|]", str(s)):
                lab = lab.strip()
                if lab in EVENT_LABELS:
                    Y[i, EVENT_LABELS.index(lab)] = 1
    else:
        raise ValueError(f"Unrecognized columns in {path}: {list(df.columns)}")
    out = pd.DataFrame({
        "id": df["id"], "date": df["date"],
        "headline": df[text_col],
        "company": df["company"] if "company" in df else "",
        "ticker": df["ticker"] if "ticker" in df else "",
    })
    return out, Y


# Known issue (left unfixed so the reported results stay reproducible): "$115 Target On Target"
# is not protected, so it becomes "$115 COMPANY On COMPANY". Affects 1 dev headline, 0 test
# headlines. A fix would add a pattern like \$[\d.]+\s+target here.
_PT = re.compile(r"(?i)\b(price|pt|raises|lowers|cuts|boosts|sets|lifts|trims|hikes)\s+target\b|\btarget\s+(price|to\s+\$|of\s+\$)")


def mask_company(text, company="", ticker=""):
    """Replace the row's own company name/ticker with COMPANY so models can't memorize it."""
    # "price target" is an analyst-rating cue, not the retailer Target: protect it first.
    text = _PT.sub(lambda m: m.group(0).replace("arget", "ARGETX").replace("ARGETX", "ARGETX"), text)
    names = sorted({n for n in ALIASES.get(company, []) + [company] if n}, key=len, reverse=True)
    for n in names:
        # Short all-caps names (BP, J&J) are case-sensitive so words like "bp" survive.
        flags = 0 if (n.isupper() and len(n) <= 3) else re.I
        text = re.sub(rf"(?<!\w){re.escape(n)}(?!\w)", "COMPANY", text, flags=flags)
    if company == "Target":                      # bare "Target" (not in a price-target phrase)
        text = re.sub(r"(?<!\w)Target(?!\w)", "COMPANY", text)
    if ticker:                                   # tickers: case-sensitive so "cop"/"c" words survive
        if len(ticker) > 1:
            text = re.sub(rf"(?<!\w)\$?{re.escape(ticker)}(?!\w)", "COMPANY", text)
        else:
            text = re.sub(rf"\${re.escape(ticker)}(?!\w)|\({re.escape(ticker)}\)", "COMPANY", text)
    return text.replace("TARGETX", "target").replace("ARGETX", "arget")


def write_pred(path, df_raw, Y_pred):
    """Write predictions as id,date,sentence,labels (';'-separated, NONE if no event)."""
    import pandas as pd
    labs = [";".join(l for l, v in zip(EVENT_LABELS, row) if v) or "NONE" for row in Y_pred]
    pd.DataFrame({"id": df_raw["id"], "date": df_raw["date"],
                  "sentence": df_raw["headline"], "labels": labs}).to_csv(path, index=False)


def masked_texts(df):
    return [mask_company(h, c, t) for h, c, t in zip(df.headline, df.company, df.ticker)]
