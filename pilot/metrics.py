"""Paired uncertainty over documents and stratified concepts; fractions internally."""
from collections import Counter

import numpy as np

from .scoring import rank


class Evidence:
    def __init__(self, documents, ids, frequencies, graph):
        self.documents = documents
        self.ids = ids
        self.lookup = {c: i for i, c in enumerate(ids)}
        self.frequency = np.asarray([frequencies[c] for c in ids])
        self.leaf = np.asarray([graph["nodes"][c]["leaf"] for c in ids])
        pairs = [(d, self.lookup[c]) for d, doc in enumerate(documents) for c in doc["gold"]]
        self.doc = np.asarray([d for d, _ in pairs], dtype=np.int32)
        self.label = np.asarray([c for _, c in pairs], dtype=np.int32)
        self.n = len(documents)

    def mask(self, band="all", position="all", cohort=None):
        f = self.frequency[self.label]
        result = {"all": np.ones(len(f), dtype=bool), "pooled_tail": f <= 50,
                  "frequent": f > 50, "few_shot": (f > 0) & (f <= 50), "zero_shot": f == 0}[band]
        if position != "all":
            result &= self.leaf[self.label] == (position == "leaf")
        if cohort is not None:
            result &= np.isin(self.label, [self.lookup[c] for c in cohort])
        return result

    def hits(self, scores, k=200):
        top = np.asarray([rank(row)[:k] for row in scores])
        return (top[self.doc] == self.label[:, None]).any(axis=1).astype(np.float64)

    def estimate(self, hits, mask, macro=False, weights=None):
        if not np.any(mask):
            return None
        w = np.ones(len(self.doc)) if weights is None else np.asarray(weights)[self.doc]
        if not macro:
            den = w[mask].sum()
            return float((w[mask] * hits[mask]).sum() / den) if den else None
        den = np.bincount(self.label[mask], weights=w[mask], minlength=len(self.ids))
        num = np.bincount(self.label[mask], weights=w[mask] * hits[mask], minlength=len(self.ids))
        present = den > 0
        return float(np.mean(num[present] / den[present])) if present.any() else None

    def contrast(self, terms, reps=5000, seed=20261201):
        """Terms: (coefficient, occurrence_hits, occurrence_mask, macro)."""
        def evaluate(weights=None):
            vals = [self.estimate(h, m, macro, weights) for _, h, m, macro in terms]
            if any(v is None for v in vals):
                return None
            return float(sum(t[0] * v for t, v in zip(terms, vals)))
        point = evaluate()
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(reps):
            weights = np.bincount(rng.integers(0, self.n, self.n), minlength=self.n)
            value = evaluate(weights)
            if value is not None:
                draws.append(value)
        low, high = np.quantile(draws, [.025, .975]) if draws else [None, None]
        return {"difference_pp": point * 100 if point is not None else None,
                "document_ci_pp": [float(low) * 100, float(high) * 100] if draws else [None, None],
                "bootstrap_valid": len(draws), "bootstrap_requested": reps}

    def label_contrast(self, terms, strata, reps=5000, seed=20261201):
        selected = sorted({int(i) for _, _, m, _ in terms for i in self.label[m]})
        per_term = []
        for _, hits, mask, macro in terms:
            if not macro:
                raise ValueError("Label resampling requires a macro estimand")
            den = np.bincount(self.label[mask], minlength=len(self.ids))
            num = np.bincount(self.label[mask], weights=hits[mask], minlength=len(self.ids))
            per_term.append(np.divide(num, den, out=np.full(len(self.ids), np.nan), where=den > 0))
        groups = {}
        for i in selected:
            groups.setdefault(strata[self.ids[i]], []).append(i)
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(reps):
            sample = np.concatenate([rng.choice(v, len(v), replace=True) for v in groups.values()])
            # C terms share the same supported cohort.
            draws.append(sum(t[0] * np.nanmean(values[sample]) for t, values in zip(terms, per_term)))
        return {"concept_ci_pp": (np.quantile(draws, [.025, .975]) * 100).tolist(),
                "scope": "stratified composition sensitivity; not an additional gate"}

    def summary(self, hits, cohort=None, document_mask=None):
        out = []
        for band in ("all", "frequent", "pooled_tail", "few_shot", "zero_shot"):
            for position in ("all", "leaf", "non_leaf"):
                mask = self.mask(band, position, cohort)
                if document_mask is not None:
                    mask &= np.asarray(document_mask)[self.doc]
                out.append({"band": band, "position": position, "positives": int(mask.sum()),
                            "concepts": len(set(self.label[mask])), "documents": len(set(self.doc[mask])),
                            "hits": float(hits[mask].sum()),
                            "micro_recall": self.estimate(hits, mask),
                            "macro_recall": self.estimate(hits, mask, True)})
        return out
