"""Tier 1 baselines: most-frequent-class and keyword rules (+ WordNet synonyms)."""
import re
import numpy as np
from data import EVENT_LABELS

# Draft trigger lists -- edit these! (stems are matched as word prefixes)
TRIGGERS = {
    "PRODUCT_LAUNCH": ["launch", "unveil", "introduce", "release", "debut", "rolls out"],
    "QUARTERLY_RESULTS": ["earnings", "eps", "revenue", "quarter", "q1", "q2", "q3", "q4",
                          "guidance", "profit", "sales", "results"],
    "LEGAL": ["sue", "lawsuit", "settle", "fine", "court", "probe", "investigat", "litigation"],
    "EXECUTIVE_CHANGE": ["ceo", "cfo", "chief executive", "appoint", "resign", "steps down",
                         "names new", "chairman"],
    "MERGER_ACQUISITION": ["acquire", "acquisition", "merge", "merger", "buy", "takeover",
                           "stake", "divest", "offload"],
    "ANALYST_RATING": ["upgrade", "downgrade", "maintain", "price target", "raises pt",
                       "initiate", "overweight", "underweight", "outperform", "rating"],
    "SHAREHOLDER_RETURN": ["buyback", "repurchase", "dividend"],
    "OPERATIONS": ["store", "plant", "facility", "production", "supply", "contract",
                   "order", "factory", "remodel", "hiring", "restart"],
}


def wordnet_expand(words):
    """Add single-word WordNet synonyms. Only single words are expanded."""
    from nltk.corpus import wordnet as wn
    out = set(words)
    for w in words:
        if " " in w or len(w) < 4:
            continue
        for syn in wn.synsets(w):
            for lemma in syn.lemmas():
                name = lemma.name().lower()
                if "_" not in name:
                    out.add(name)
    return sorted(out)


class MostFrequent:
    """Gives every headline the most common training label set (usually NONE = all zeros)."""
    def fit(self, texts, Y):
        rows, counts = np.unique(Y, axis=0, return_counts=True)
        self.row_ = rows[counts.argmax()]
        return self

    def predict(self, texts):
        return np.tile(self.row_, (len(texts), 1))


class KeywordRules:
    def __init__(self, triggers=TRIGGERS, use_wordnet=False):
        self.use_wordnet = use_wordnet
        self.patterns = {}
        for lab, words in triggers.items():
            words = wordnet_expand(words) if use_wordnet else words
            # word-start match so "upgrade" also catches "upgrades"
            self.patterns[lab] = re.compile(
                r"(?<!\w)(" + "|".join(re.escape(w) for w in words) + r")", re.I)

    def fit(self, texts=None, Y=None):
        return self                    # rules, nothing to learn

    def predict(self, texts):
        Y = np.zeros((len(texts), len(EVENT_LABELS)), dtype=int)
        for i, t in enumerate(texts):
            for j, lab in enumerate(EVENT_LABELS):
                if self.patterns[lab].search(t):
                    Y[i, j] = 1
        return Y
