"""Tier 3 (light): pretrained sentence embeddings + one-vs-rest logistic regression.

A small pretrained language model (all-MiniLM-L6-v2) turns each masked headline
into 384 numbers that capture its meaning. Then one yes/no logistic regression per
label is trained on those numbers, exactly like the TF-IDF model. The language model
itself is NOT fine-tuned, so this runs on a laptop CPU in about a minute.

Same interface as LinearEventClassifier: .fit(texts, Y) and .predict(texts).
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Exact model version used for all reported results (Hugging Face commit).
EMBED_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
_encoder = None
_cache = {}


def embed(texts):
    """Return an (n, 384) array; caches each sentence so repeated runs are fast."""
    global _encoder
    missing = [t for t in dict.fromkeys(texts) if t not in _cache]
    if missing:
        if _encoder is None:
            from sentence_transformers import SentenceTransformer
            _encoder = SentenceTransformer(EMBED_MODEL, revision=EMBED_REVISION, device="cpu")
        vecs = _encoder.encode(missing, batch_size=64, normalize_embeddings=True,
                               show_progress_bar=False)
        _cache.update(zip(missing, vecs))
    return np.vstack([_cache[t] for t in texts])


class EmbedEventClassifier:
    def __init__(self, C=1.0):
        self.C = C

    def fit(self, texts, Y):
        X = embed(texts)
        self.clfs_ = []
        for j in range(Y.shape[1]):
            if len(np.unique(Y[:, j])) < 2:       # label absent (or always present) in train
                self.clfs_.append(int(Y[0, j]))   # constant predictor
            else:
                self.clfs_.append(LogisticRegression(C=self.C, class_weight="balanced",
                                                     max_iter=2000).fit(X, Y[:, j]))
        return self

    def predict(self, texts):
        X = embed(texts)
        cols = [np.full(X.shape[0], c) if isinstance(c, int) else c.predict(X) for c in self.clfs_]
        return np.column_stack(cols).astype(int)
