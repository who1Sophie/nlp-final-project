"""Tier 2: one-vs-rest linear classifier over TF-IDF word + char n-grams."""
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC


class LinearEventClassifier:
    def __init__(self, model="logreg", C=1.0, features="both"):
        self.model, self.C, self.features = model, C, features   # features: both | word | char

    def _new_clf(self):
        if self.model == "svm":
            return LinearSVC(C=self.C, class_weight="balanced")
        return LogisticRegression(C=self.C, class_weight="balanced", max_iter=1000)

    def fit(self, texts, Y):
        self.word_ = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=1)
        self.char_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2)
        X = self._features(texts, fit=True)
        self.clfs_ = []
        for j in range(Y.shape[1]):
            if len(np.unique(Y[:, j])) < 2:       # label absent (or always present) in train
                self.clfs_.append(int(Y[0, j]))   # constant predictor
            else:
                self.clfs_.append(self._new_clf().fit(X, Y[:, j]))
        return self

    def _features(self, texts, fit=False):
        parts = []
        if self.features in ("both", "word"):
            parts.append(self.word_.fit_transform(texts) if fit else self.word_.transform(texts))
        if self.features in ("both", "char"):
            parts.append(self.char_.fit_transform(texts) if fit else self.char_.transform(texts))
        return hstack(parts).tocsr()

    def predict(self, texts):
        X = self._features(texts)
        cols = []
        for clf in self.clfs_:
            cols.append(np.full(X.shape[0], clf) if isinstance(clf, int) else clf.predict(X))
        return np.column_stack(cols).astype(int)
