"""C cohorts, nested support draws, overlap and shared affine calibration."""
from collections import Counter
import itertools

import numpy as np

from .representations import primary as primary_recipe

from .data import ordering
from .embeddings import document_vectors
from .graph import normalize
from .io import freeze, protect_before_dev, read, root, rows, save, selection, write_rows


def nested_draw(pool, concept, seed, levels=(0, 1, 5, 10)):
    if len(pool) < max(levels):
        raise ValueError("Support pool is too small")
    ordered = sorted(pool, key=lambda d: ordering(d, seed, "support:" + concept))
    return {str(k): ordered[:k] for k in levels}


def overlap(draws):
    report = {}
    for k in (1, 5, 10):
        sets = [set(d[str(k)]) for d in draws]
        report[str(k)] = {"unique_sets": len({tuple(sorted(s)) for s in sets}),
                          "pairwise_overlap": [len(a & b) for a, b in itertools.combinations(sets, 2)],
                          "independent_replicates": False}
    return report


def stratified_sample(candidates, graph, size, seed=20261201):
    size = min(size, len(candidates))
    groups = {False: [], True: []}
    for c in candidates:
        groups[graph["nodes"][c]["leaf"]].append(c)
    nonleaf = min(len(groups[False]), round(size * len(groups[False]) / max(1, len(candidates))))
    leaf = size - nonleaf
    if leaf > len(groups[True]):
        nonleaf += leaf - len(groups[True])
        leaf = len(groups[True])
    chosen = []
    for flag, number in [(False, nonleaf), (True, leaf)]:
        chosen += sorted(groups[flag], key=lambda c: ordering(c, seed, "cohort"))[:number]
    return sorted(chosen)


def precision_estimate(cfg, prospective_groups):
    """Training-only zero-support proxy; not a power calculation for unknown I_C."""
    if not (root(cfg) / "selections/r.json").exists():
        return {"status": "pending_training_selection", "scope": "no precision estimate available from counts alone"}
    from .stages import context, dense_matrix, structural_matrix
    docs, data, graph, ev = context(cfg, "query")
    p = primary_recipe(cfg)
    base = dense_matrix(cfg, "query", p["encoder"], p["representation"], p["kind"])
    h0 = ev.hits(base)
    selected = selection(cfg, "a")["selected"] if (root(cfg) / "selections/a.json").exists() else None
    changed = structural_matrix(cfg, "query", selected) if selected else None
    h1 = ev.hits(changed) if changed is not None else None
    result = {"status": "training_proxy_computed", "scope": "zero-support macro uncertainty; not I_C power or a gate", "cohorts": {}}
    for name, groups in prospective_groups.items():
        chosen = groups["few_shot"]
        mask = ev.mask("few_shot", cohort=chosen)
        observed = set(ev.label[mask])
        item = {"requested_concepts": len(chosen), "query_supported_concepts": len(observed),
                "query_positives": int(mask.sum()),
                "baseline_macro": ev.contrast([(1, h0, mask, True)], cfg["bootstrap_repetitions"], cfg["bootstrap_seed"])}
        if h1 is not None:
            item["graph_minus_text_macro"] = ev.contrast(
                [(1, h1, mask, True), (-1, h0, mask, True)], cfg["bootstrap_repetitions"], cfg["bootstrap_seed"])
        item["limitation"] = "query-absent prospective concepts are not measured; support-dependent interaction variance is unknown"
        result["cohorts"][name] = item
    return result


def prepare_cohort(cfg, per_band, rationale, estimate_only=False):
    """Explicit operator-specified cost/precision choice; never uses C outcomes."""
    if not rationale or per_band < 1:
        raise ValueError("Specify per-band size and the pre-outcome cost/precision rationale")
    if not estimate_only and (root(cfg) / "selections/cohort.json").exists():
        raise ValueError("Cohort already frozen")
    data = read(root(cfg) / "data/concepts.json")
    graph = read(root(cfg) / "data/graph.json")
    index = read(root(cfg) / "data/fit_index.json")
    dev = list(rows(root(cfg) / "data/dev.jsonl.gz"))
    query = list(rows(root(cfg) / "data/query.jsonl.gz"))
    freq = data["frequencies"]
    dev_count = Counter(c for d in dev for c in d["gold"])
    query_count = Counter(c for d in query for c in d["gold"])
    sets = {}
    for population, counts, minimum in [("dev", dev_count, 3), ("query", query_count, 1)]:
        groups = {"few_shot": [], "frequent": []}
        for c in data["ids"]:
            if len(index.get(c, [])) >= 10 and counts[c] >= minimum:
                groups["few_shot" if freq[c] <= 50 else "frequent"].append(c)
        size = min(per_band, len(groups["few_shot"]), len(groups["frequent"]))
        if size == 0:
            raise ValueError(f"No adequately supported {population} calibration/cohort group")
        sets[population] = {band: stratified_sample(cs, graph, size) for band, cs in groups.items()}
    cohorts = {p: sorted(set(itertools.chain.from_iterable(groups.values()))) for p, groups in sets.items()}
    draws, report, required = {}, {}, set()
    for c in sorted(set(cohorts["query"] + cohorts["dev"])):
        draws[c] = {str(seed): nested_draw(index[c], c, seed) for seed in cfg["support_seeds"]}
        report[c] = {"fit_pool": len(index[c]), "train_documents": freq[c],
                     "leaf": graph["nodes"][c]["leaf"],
                     "overlap": overlap(list(draws[c].values()))}
        for seed in cfg["support_seeds"]:
            required.update(draws[c][str(seed)]["10"])
    fit_docs = [d for d in rows(root(cfg) / "data/fit.jsonl.gz") if d["id"] in required]
    support_tokens = sum(d["content_tokens"] for d in fit_docs)
    volume = {"unique_documents": len(fit_docs), "source_tokens": support_tokens,
              "windows64": sum(max(1, (d["content_tokens"] + 63) // 64) for d in fit_docs),
              "windows256": sum(max(1, (d["content_tokens"] + 255) // 256) for d in fit_docs),
              "primary_kind": "u256"}
    coverage = {p: {"few_shot_concepts": len(g["few_shot"]), "frequent_concepts": len(g["frequent"]),
                    "few_shot_nonleaves": sum(not graph["nodes"][c]["leaf"] for c in g["few_shot"]),
                    "few_shot_eval_positives": sum((dev_count if p == "dev" else query_count)[c] for c in g["few_shot"])}
                for p, g in sets.items()}
    estimate = {"per_band_requested": per_band, "coverage": coverage, "volume": volume,
                "training_precision": precision_estimate(cfg, sets)}
    if estimate_only:
        return estimate
    freeze(cfg, "cohort", {"groups": sets, "cohorts": cohorts, "per_band_requested": per_band,
                           "rationale": rationale, "encoding_volume": volume,
                           "training_precision": estimate["training_precision"],
                           "selection_uses": "counts, source length, seed; no C outcomes"})
    save(root(cfg) / "supports/draws.json", draws)
    save(root(cfg) / "supports/overlap.json", report)
    write_rows(root(cfg) / "data/support.jsonl.gz", fit_docs)
    save(root(cfg) / "reports/cohort_cost.json", volume)
    return estimate


def prototypes(cfg, cohort, seed, k):
    if k == 0:
        raise ValueError("There is no prototype at zero support")
    primary = primary_recipe(cfg)
    draws = read(root(cfg) / "supports/draws.json")
    docs = {d["id"]: d for d in rows(root(cfg) / "data/support.jsonl.gz")}
    means = {}
    for c in cohort:
        for i in draws[c][str(seed)][str(k)]:
            if i not in means:
                means[i] = normalize(document_vectors(cfg, primary["encoder"], primary["kind"], docs[i]).mean(axis=0))
    return np.asarray([normalize(np.mean([means[i] for i in draws[c][str(seed)][str(k)]], axis=0)) for c in cohort])


def affine_fit(text_blocks, prototype_blocks):
    """Equal weight per positive support level; matching pair samples."""
    if len(text_blocks) != len(prototype_blocks) or not text_blocks:
        raise ValueError("Matching nonempty calibration levels required")
    def moments(blocks):
        if any(len(x) == 0 or not np.isfinite(x).all() for x in blocks):
            raise ValueError("Empty/nonfinite calibration pair set")
        mean = np.mean([np.mean(b, dtype=np.float64) for b in blocks])
        second = np.mean([np.mean(np.square(b, dtype=np.float64)) for b in blocks])
        return float(mean), float(np.sqrt(max(0, second - mean * mean)))
    mt, st = moments(text_blocks)
    mp, sp = moments(prototype_blocks)
    if st <= 0 or sp <= 0:
        raise ValueError("Degenerate calibration: C is unresolved, no invented fallback")
    return {"slope": st / sp, "intercept": mt - (st / sp) * mp,
            "text_mean": mt, "text_sd": st, "prototype_mean": mp, "prototype_sd": sp,
            "levels": [1, 5, 10], "equal_level_weight": True, "population": "training_pseudo_queries"}


def combine(text, graph, prototype_calibrated, columns, weight=.5):
    td, tgd = np.array(text, copy=True), np.array(graph, copy=True)
    residual = weight * (prototype_calibrated - text[columns])
    td[columns] += residual
    tgd[columns] += residual
    return td, tgd


def quantiles(values):
    a = np.asarray(values)
    return {"n": int(a.size), "mean": float(a.mean()) if a.size else None,
            "sd": float(a.std()) if a.size else None,
            "quantiles": np.quantile(a, [0, .1, .5, .9, 1]).tolist() if a.size else [],
            "positive_fraction": float(np.mean(a > 0)) if a.size else None}
