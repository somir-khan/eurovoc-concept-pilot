"""Full-vocabulary dense, lexical, and hybrid scores."""
from collections import Counter, defaultdict
import re

import numpy as np

from .graph import normalize


def rank(scores):
    scores = np.asarray(scores)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite retrieval score")
    return np.argsort(-scores, kind="stable", axis=-1)


def dense(windows, concepts, representation="max"):
    if len(windows) == 0:
        raise ValueError("A document must have at least one embedding")
    if representation == "max":
        return (windows @ concepts.T).max(axis=0)
    if representation == "centroid":
        return normalize(windows.mean(axis=0)) @ concepts.T
    if representation == "prefix":
        if len(windows) != 1:
            raise ValueError("Prefix must contain exactly one document vector")
        return windows[0] @ concepts.T
    raise ValueError(representation)


def tokens(text):
    return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)


class BM25:
    """Robertson-style positive IDF; label-text index, window query max."""
    def __init__(self, texts, k1=1.2, b=0.75):
        self.n = len(texts)
        self.k1, self.b = k1, b
        counts = [Counter(tokens(t)) for t in texts]
        self.lengths = np.asarray([sum(c.values()) for c in counts], dtype=np.float64)
        average = self.lengths.mean()
        self.norm = k1 * (1 - b + b * self.lengths / (average or 1))
        self.postings = defaultdict(list)
        for i, c in enumerate(counts):
            for term, frequency in c.items():
                self.postings[term].append((i, frequency))
        self.weighted = {}
        for term, postings in self.postings.items():
            ix = np.asarray([i for i, _ in postings])
            tf = np.asarray([f for _, f in postings])
            idf = np.log1p((self.n - len(ix) + .5) / (len(ix) + .5))
            self.weighted[term] = (ix, idf * tf * (k1 + 1) / (tf + self.norm[ix]))

    def score(self, windows):
        best = np.zeros(self.n, dtype=np.float32)
        for window in windows:
            score = np.zeros(self.n, dtype=np.float64)
            # Query terms count once, fixed before experimentation.
            for term in set(tokens(window)):
                if term in self.weighted:
                    ix, weights = self.weighted[term]
                    score[ix] += weights
            best = np.maximum(best, score)
        return best.astype(np.float32)


def rrf(dense_scores, lexical_scores, lexical_weight=1, constant=60):
    """Fuse full dense ranks with lexical matches only; no credit for no match."""
    out = np.zeros_like(dense_scores, dtype=np.float64)
    dense_order = rank(dense_scores)
    out[dense_order] += 1 / (constant + 1 + np.arange(len(dense_order)))
    lexical_order = rank(lexical_scores)
    lexical_order = lexical_order[np.asarray(lexical_scores)[lexical_order] > 0]
    out[lexical_order] += lexical_weight / (constant + 1 + np.arange(len(lexical_order)))
    return out.astype(np.float32)


def counterfactual(original, modified, target, budget=200):
    """Each rank excludes the target itself from competitors; exact ID ties."""
    n = len(original)
    indices = np.arange(n)
    def position(value, competitors):
        mask = indices != target
        before = (competitors > value) | ((competitors == value) & (indices < target))
        return int(np.count_nonzero(mask & before)) + 1
    ranks = {
        "original": position(original[target], original),
        "own": position(modified[target], original),
        "competition": position(original[target], modified),
        "complete": position(modified[target], modified),
    }
    other = indices[indices != target]
    k = min(budget, n - 1) - 1
    threshold0 = np.sort(original[other])[::-1][k]
    threshold1 = np.sort(modified[other])[::-1][k]
    return {**{f"rank_{key}": value for key, value in ranks.items()},
            "score_delta": float(modified[target] - original[target]),
            "threshold_delta": float(threshold1 - threshold0),
            "margin_before": float(original[target] - threshold0),
            "margin_after": float(modified[target] - threshold1)}
