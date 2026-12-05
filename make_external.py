"""Convert SentiFM (and optionally EDT) into our CSV format -> external_train.csv

  python make_external.py --sentifm experiment_data.json [--edt-dir EDT/Event_detection] --out external_train.csv

Output columns: id,date,sentence,labels,source
  - labels: our label names joined by ';' (same as train.csv)
  - no company column: the 7 SentiFM company names are already replaced with COMPANY here
  - source: sentifm / edt (for counting in the paper; Sophie's loader ignores it)

Design decisions (write these in the paper):
  1. Only POSITIVE sentences are kept. SentiFM/EDT "no event" sentences are dropped, because
     their schemas have no LEGAL, PRODUCT_LAUNCH, EXECUTIVE_CHANGE or OPERATIONS type: a lawsuit
     sentence there is "no event", and training on it as NONE would teach the model lawsuits are NONE.
  2. Source types with no match in our 8 labels are dropped. A sentence whose only types are
     unmapped is dropped entirely (otherwise it would become a fake NONE row).
  3. External data is training data only. It never goes into dev or test.
"""
import argparse, json, re, csv
from collections import Counter
from pathlib import Path

# ---- Mapping: source type -> our label (None = drop). Syed owns this table; edit here. ----
SENTIFM_MAP = {
    "MergerAcquisition": "MERGER_ACQUISITION",
    "QuarterlyResults": "QUARTERLY_RESULTS",
    "BuyRating": "ANALYST_RATING",
    "TargetPrice": "ANALYST_RATING",
    "Dividend": "SHAREHOLDER_RETURN",
    "ShareRepurchase": "SHAREHOLDER_RETURN",
    "Profit": None,       # decided: dropped (see --profit-as-results to include)
    "SalesVolume": None,  # decided: dropped
    "Turnover": None,     # trading volume of the share, not revenue -> no match
    "Debt": None,
}
EDT_MAP = {
    "A": "MERGER_ACQUISITION",        # Acquisition
    "SR": "SHAREHOLDER_RETURN",       # Stock Repurchase
    "RD": "SHAREHOLDER_RETURN",       # Regular Dividend
    "DI": "SHAREHOLDER_RETURN",       # Dividend Increase
    "SD": "SHAREHOLDER_RETURN",       # Special Dividend
    "DC": "SHAREHOLDER_RETURN",       # Dividend Cut (decided: counted)
    "CT": None, "NC": None, "GC": None, "SS": None, "RSS": None,  # no match in our 8
    # (GC = guidance change; it is in the data although the README lists "GI")
}

# SentiFM covers 7 companies; mask them like Sophie's mask_company does for ours.
SENTIFM_COMPANIES = ["British Land", "BHP Billiton", "BHP", "Barclays", "Unilever",
                     "Tesco", "Vodafone", "BASF"]
_CO = re.compile(r"(?<!\w)(" + "|".join(map(re.escape, SENTIFM_COMPANIES)) + r")(?!\w)", re.I)


def detok(s):
    """SentiFM text is tokenized ("bank 's", "( FT )"); undo the obvious cases."""
    s = re.sub(r"\s+([.,;:!?%)\]])", r"\1", s)
    s = re.sub(r"([(\[$])\s+", r"\1", s)
    s = re.sub(r"\s+('s|n't|'re|'ll|'ve|'d)\b", r"\1", s)
    s = s.replace("pound(s)", "£").replace("` ", "'").replace(" '", "'")
    return re.sub(r"\s+", " ", s).strip()


def sentifm_rows(path, profit_as_results, stats):
    d = json.load(open(path))
    sents = d["holdin_instances"] + d["holdout_instances"]
    labs = d["holdin_labels"] + d["holdout_labels"]
    idx = d["meta_holdin_indices"] + d["meta_holdout_indices"]
    m = dict(SENTIFM_MAP)
    if profit_as_results:
        m["Profit"] = m["SalesVolume"] = "QUARTERLY_RESULTS"
    for s, l, i in zip(sents, labs, idx):
        if l == -1:
            stats["sentifm: no event (dropped)"] += 1
            continue
        ours = sorted({m[t] for t in l if m.get(t)})
        if not ours:
            stats["sentifm: only unmapped types (dropped)"] += 1
            continue
        stats["sentifm: kept"] += 1
        yield dict(id=f"sentifm_{i}", date="", sentence=_CO.sub("COMPANY", detok(s)),
                   labels=";".join(ours), source="sentifm")


_MON = re.compile(r"^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?$")
_EXCH = re.compile(r"\(\s*(?:NYSE(?: American| MKT)?|NASDAQ|Nasdaq(?:GS|GM|CM)?|TSX(?:-V)?|OTCQX|OTCQB|AMEX)\b")
_SUFFIX = {"Inc", "Inc.", "Corp", "Corp.", "Corporation", "Ltd", "Ltd.", "LLC", "Co", "Co.",
           "Company", "plc", "PLC", "Limited", "Holdings", "Group", "N.V.", "S.A.", "L.P.", ",", "."}


def _edt_title(toks):
    """Press releases start: TITLE [SUBTITLE] CITY , Mon . DD , YYYY / / body...
    Return the title tokens (everything before the dateline), or None if no dateline."""
    j = next((i for i in range(len(toks) - 1) if toks[i] == "/" and toks[i + 1] == "/"), None)
    if j is None:
        return None
    m = next((i for i in range(j - 1, max(j - 12, -1), -1) if _MON.match(toks[i])), None)
    if m is None:
        return None
    k = m - 1
    while k >= 0 and toks[k] == ",":
        k -= 1
    # state abbreviation like "Calif." / "Wash." after the city
    if k >= 1 and re.match(r"^[A-Z][a-z]{1,5}\.$", toks[k]) and toks[k - 1] == ",":
        k -= 2
    # country after the city, e.g. "XIAMEN , China" / "CORK , Ireland"
    elif k >= 2 and toks[k][:1].isupper() and toks[k - 1] == "," and toks[k - 2].isupper():
        k -= 2
    while k >= 0 and (toks[k].isupper() or toks[k] in {".", "-"}) and not toks[k].isdigit():
        k -= 1
    return toks[:k + 1] if k >= 0 else None


def _edt_company(body):
    """Company name = capitalized words right before '(NYSE: ...)' / '(Nasdaq: ...)' in the body."""
    m = _EXCH.search(body)
    if not m:
        return []
    words = body[:m.start()].split()[-8:]
    name = []
    for w in reversed(words):
        if w[:1].isupper() or w[:1].isdigit() or w in {"&", ",", ".", "of", "and"}:
            name.insert(0, w)
        else:
            break
    while name and name[0] in {",", ".", "&", "of", "and"}:
        name.pop(0)
    core = list(name)
    while core and core[-1] in _SUFFIX:
        core.pop()
    cands = [" ".join(name), " ".join(core)]
    if len(core) >= 2:
        cands.append(" ".join(core[:2]))
    if core and len(core[0]) > 3:
        cands.append(core[0])
    return [c for c in cands if c]


def edt_rows(edt_dir, stats, max_words=25):
    """EDT Event_detection/{train,dev}.txt: one 'token<TAB>tag' per line (tags like I-SR, O),
    articles separated by a blank line. Event labels are per article.
    We use the article TITLE as the 'sentence' (closest to our headlines) and give it the
    article's mapped event types. Articles with no event, no mapped event, no findable title,
    or a title over max_words (title + subtitle run together) are dropped."""
    for split in ("train", "dev"):
        f = Path(edt_dir) / f"{split}.txt"
        if not f.exists():
            continue
        for doc_i, doc in enumerate(re.split(r"\n\t?\n", f.read_text(encoding="utf-8").strip())):
            toks, tags = [], []
            for line in doc.split("\n"):
                if "\t" in line:
                    t, g = line.rsplit("\t", 1)
                    toks.append(t); tags.append(re.sub(r"^[BI]-", "", g.strip()))
            types = {g for g in tags if g != "O"}
            if not types:
                stats["edt: article with no event (dropped)"] += 1
                continue
            ours = sorted({EDT_MAP[t] for t in types if EDT_MAP.get(t)})
            if not ours:
                stats["edt: only unmapped types (dropped)"] += 1
                continue
            title = _edt_title(toks)
            if not title:
                stats["edt: no title/dateline found (dropped)"] += 1
                continue
            text = detok(" ".join(title))
            if len(text.split()) > max_words:
                stats[f"edt: title over {max_words} words (dropped)"] += 1
                continue
            for name in _edt_company(detok(" ".join(toks[len(title):]))):
                new = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", "COMPANY", text)
                if new != text:
                    text = new
                    stats["edt: company name masked"] += 1
                    break
            stats["edt: kept"] += 1
            yield dict(id=f"edt_{split}_{doc_i}", date="", sentence=text,
                       labels=";".join(ours), source="edt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentifm", required=True, help="sentifmdetect/static/experiment_data.json")
    ap.add_argument("--edt-dir", help="folder with EDT Event_detection/train.txt and dev.txt")
    ap.add_argument("--profit-as-results", action="store_true",
                    help="also map SentiFM Profit and SalesVolume to QUARTERLY_RESULTS")
    ap.add_argument("--out", default="external_train.csv")
    a = ap.parse_args()

    rows, seen, stats = [], set(), Counter()
    gens = [sentifm_rows(a.sentifm, a.profit_as_results, stats)]
    if a.edt_dir:
        gens.append(edt_rows(a.edt_dir, stats))
    for g in gens:
        for r in g:
            key = r["sentence"].lower()
            if key in seen:
                stats["duplicate sentence (dropped)"] += 1
                continue
            seen.add(key); rows.append(r)

    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "date", "sentence", "labels", "source"])
        w.writeheader(); w.writerows(rows)

    print(f"wrote {a.out}: {len(rows)} rows")
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v}")
    per = Counter((r["source"], l) for r in rows for l in r["labels"].split(";"))
    print("rows per label:")
    for (src, lab), v in sorted(per.items()):
        print(f"  {src:8s} {lab:20s} {v}")


if __name__ == "__main__":
    main()
