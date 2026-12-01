"""Document-level C: real interaction primary, paired null secondary."""
from collections import defaultdict
import hashlib

import numpy as np

from .representations import primary as primary_recipe

from .embeddings import document_vectors
from .io import digest, freeze, npz, read, root, save, selection, sha, csvout
from .scoring import dense, rank, rrf
from .stages import context, dense_matrix, lexical_matrix, matrix, structural_matrix
from .support import affine_fit, combine, prototypes, quantiles


def graph_scores(cfg, population, null=False):
    setting = selection(cfg, "a")["selected"]
    if setting is None:
        from .text_controls import scores
        return scores(cfg, population, "parent", null)
    return structural_matrix(cfg, population, setting, null)


def prototype_scores(cfg, population, cohort, seed, k):
    primary = primary_recipe(cfg)
    docs, _, _, _ = context(cfg, population)
    v = prototypes(cfg, cohort, seed, k)
    return matrix(cfg, f"{population}.prototype.{seed}.{k}", docs, len(cohort),
                  lambda _, d: dense(document_vectors(cfg, primary["encoder"], primary["kind"], d), v, primary["representation"]),
                  {"cohort": cohort, "seed": seed, "k": k, "primary": primary,
                   "vectors_sha256": hashlib.sha256(v.tobytes()).hexdigest()})


def fit_calibration(cfg):
    if (root(cfg) / "C_DEV_STARTED.json").exists():
        raise ValueError("Calibration cannot change after C dev scoring")
    docs, data, _, ev = context(cfg, "query")
    cohort = selection(cfg, "cohort")["cohorts"]["query"]
    cols = np.asarray([ev.lookup[c] for c in cohort])
    primary = primary_recipe(cfg)
    t = dense_matrix(cfg, "query", primary["encoder"], primary["representation"], primary["kind"])
    g = graph_scores(cfg, "query")
    nongold = np.asarray([[c not in d["gold"] for c in cohort] for d in docs])
    text_blocks, prototype_blocks, distributions = [], [], []
    for k in (1, 5, 10):
        blocks = [prototype_scores(cfg, "query", cohort, seed, k)[nongold] for seed in cfg["support_seeds"]]
        p = np.concatenate(blocks)
        text = np.tile(np.asarray(t[:, cols])[nongold], len(cfg["support_seeds"]))
        text_blocks.append(text)
        prototype_blocks.append(p)
        distributions.append({"k": k, "text": quantiles(text), "prototype": quantiles(p),
                              "graph": quantiles(np.asarray(g[:, cols])[nongold])})
    fitted = affine_fit(text_blocks, prototype_blocks)
    fitted["pair_sampling"] = "all nongold pseudo-query/cohort pairs; equal support-level weight"
    fitted["fit_support_source"] = "training_fit_partition_only"
    fitted["query_ids"] = [d["id"] for d in docs]
    freeze(cfg, "calibration", fitted)
    for report, p in zip(distributions, prototype_blocks):
        report["calibrated_prototype"] = quantiles(fitted["slope"] * p + fitted["intercept"])
    save(root(cfg) / "reports/c_training_score_distributions.json", distributions)
    return fitted


def permutation(cfg, cohort, seed):
    """One recorded support-label permutation reused at every support size."""
    info = read(root(cfg) / "supports/overlap.json")
    support_draws = read(root(cfg) / "supports/draws.json")
    from .io import rows
    lengths = {d["id"]: d["content_tokens"] for d in rows(root(cfg) / "data/support.jsonl.gz")}
    groups = defaultdict(list)
    for i, c in enumerate(cohort):
        n = info[c]["fit_pool"]
        pool_bin = "10-19" if n < 20 else "20-49" if n < 50 else "50+"
        mean_length = np.mean([lengths[d] for d in support_draws[c][str(seed)]["10"]])
        length_bin = int(np.log2(max(1, mean_length)))
        groups[(info[c]["train_documents"] > 50, pool_bin, length_bin)].append(i)
    rng = np.random.default_rng(cfg["null_seed"])
    mapping = np.arange(len(cohort))
    for values in groups.values():
        ordered = rng.permutation(values)
        if len(ordered) > 1:
            mapping[ordered] = np.roll(ordered, 1)
    return mapping


def _hit_row(scores, doc, ev, k=200):
    top = rank(scores)[:k]
    return [float(ev.lookup[c] in top) for c in doc["gold"]], top


def lock_dev_identity(cfg, cohort, calibration):
    """Do not overwrite the identity of a previously started C evaluation."""
    from .io import protocol_digest
    path = root(cfg) / "C_DEV_STARTED.json"
    identity = {"calibration": digest(calibration), "cohort": cohort,
                "primary_estimand": "real few-shot I_C", "config_digest": protocol_digest(cfg),
                "primary": primary_recipe(cfg), "structural_selection": selection(cfg, "a"),
                "supports_sha256": sha(root(cfg) / "supports/draws.json")}
    if path.exists():
        if read(path) != identity:
            raise ValueError("C dev identity changed: calibration, supports, cohort, or settings differ")
    else:
        save(path, identity)


def run(cfg, population="dev"):
    primary = primary_recipe(cfg)
    cohort = selection(cfg, "cohort")["cohorts"][population]
    cal = selection(cfg, "calibration")
    if population == "dev":
        lock_dev_identity(cfg, cohort, cal)
    docs, data, graph, ev = context(cfg, population)
    cols = np.asarray([ev.lookup[c] for c in cohort])
    original = dense_matrix(cfg, population, primary["encoder"], primary["representation"], primary["kind"])
    real, null = graph_scores(cfg, population), graph_scores(cfg, population, True)
    lexical = lexical_matrix(cfg, population)
    a = selection(cfg, "a")
    fusion = lambda x, i: rrf(x, lexical[i], a["lexical_weight"], cfg["rrf_constant"])
    common_hits = {}
    for name, scores in [("T", original), ("TG", real), ("TG_null", null)]:
        hits, ranks = [], []
        for i, d in enumerate(docs):
            h, top = _hit_row(fusion(scores[i], i), d, ev)
            hits.extend(h)
            ranks.append(top)
        common_hits[name] = np.asarray(hits)
        npz(root(cfg) / f"c/{population}/{name}.npz", gold_hits=common_hits[name],
            candidates200=np.asarray(ranks), document_ids=np.asarray([d["id"] for d in docs]))
    runs, score_reports = [], []
    gold_mask = np.asarray([[c in d["gold"] for c in cohort] for d in docs])
    for seed in cfg["support_seeds"]:
        mapping = permutation(cfg, cohort, seed)
        save(root(cfg) / f"c/{population}/shuffle_{seed}.json",
             {"mapping": {c: cohort[mapping[i]] for i, c in enumerate(cohort)},
              "unshuffled_singletons": int(np.sum(mapping == np.arange(len(cohort))))})
        store = dict(common_hits)
        for k in (1, 5, 10):
            p = prototype_scores(cfg, population, cohort, seed, k)
            calibrated = cal["slope"] * p + cal["intercept"]
            conditions = {"TD": [], "TGD": [], "TD_raw": [], "TGD_raw": [], "TD_shuffle": []}
            if k == 10:
                conditions["TGD_null"] = []
            rankings = {name: [] for name in conditions}
            for i, d in enumerate(docs):
                td, tgd = combine(original[i], real[i], calibrated[i], cols)
                raw_td, raw_tgd = combine(original[i], real[i], p[i], cols)
                shuffled, _ = combine(original[i], real[i], calibrated[i, mapping], cols)
                values = {"TD": td, "TGD": tgd, "TD_raw": raw_td, "TGD_raw": raw_tgd, "TD_shuffle": shuffled}
                if k == 10:
                    _, values["TGD_null"] = combine(original[i], null[i], calibrated[i], cols)
                for name, scores in values.items():
                    h, top = _hit_row(fusion(scores, i), d, ev)
                    conditions[name].extend(h)
                    rankings[name].append(top)
            for name, h in conditions.items():
                store[f"{name}_{k}"] = np.asarray(h)
                npz(root(cfg) / f"c/{population}/{name}.{seed}.{k}.npz", gold_hits=np.asarray(h),
                    candidates200=np.asarray(rankings[name]), document_ids=np.asarray([d["id"] for d in docs]))
            for pair_group, mask in [("gold", gold_mask), ("nongold", ~gold_mask)]:
                score_reports.append({"seed": seed, "k": k, "pairs": pair_group,
                                      "raw_prototype": quantiles(p[mask]), "calibrated_prototype": quantiles(calibrated[mask]),
                                      "text": quantiles(np.asarray(original[:, cols])[mask])})
        runs.append(store)
    save(root(cfg) / f"reports/c_{population}_score_distributions.json", score_reports)
    # Mean occurrence hits gives equal support-draw weighting, not independent replicates.
    mean_hits = {name: np.mean([r[name] for r in runs], axis=0) for name in runs[0]}
    few = ev.mask("few_shot", cohort=cohort)
    def terms(h, null_graph=False):
        return [(1, h["TG_null" if null_graph else "TG"], few, True), (-1, h["T"], few, True),
                (-1, h["TGD_null_10" if null_graph else "TGD_10"], few, True), (1, h["TD_10"], few, True)]
    real_terms, null_terms = terms(mean_hits), terms(mean_hits, True)
    delta_terms = real_terms + [(-coef, h, mask, macro) for coef, h, mask, macro in null_terms]
    strata = {c: str(graph["nodes"][c]["leaf"]) for c in cohort}
    result = {}
    for name, t in [("real", real_terms), ("null", null_terms), ("real_minus_null", delta_terms)]:
        result[name] = ev.contrast(t, cfg["bootstrap_repetitions"], cfg["bootstrap_seed"])
        result[name].update(ev.label_contrast(t, strata, cfg["bootstrap_repetitions"], cfg["bootstrap_seed"]))
    endpoint_pairs = [("real_0", "TG", "T"), ("real_10", "TGD_10", "TD_10"),
                      ("null_0", "TG_null", "T"), ("null_10", "TGD_null_10", "TD_10"),
                      ("real_minus_null_0", "TG", "TG_null"), ("real_minus_null_10", "TGD_10", "TGD_null_10")]
    result["endpoints"] = {name: ev.contrast([(1, mean_hits[left], few, True), (-1, mean_hits[right], few, True)],
                                           cfg["bootstrap_repetitions"], cfg["bootstrap_seed"])
                           for name, left, right in endpoint_pairs}
    result["by_support_draw"] = [ev.contrast(terms(h), cfg["bootstrap_repetitions"], cfg["bootstrap_seed"]) for h in runs]
    raw_terms = [(1, mean_hits["TG"], few, True), (-1, mean_hits["T"], few, True),
                 (-1, mean_hits["TGD_raw_10"], few, True), (1, mean_hits["TD_raw_10"], few, True)]
    result["uncalibrated_sensitivity"] = ev.contrast(raw_terms, cfg["bootstrap_repetitions"], cfg["bootstrap_seed"])
    result["shuffled_support_vs_text_10"] = ev.contrast(
        [(1, mean_hits["TD_shuffle_10"], few, True), (-1, mean_hits["T"], few, True)],
        cfg["bootstrap_repetitions"], cfg["bootstrap_seed"])
    lo, hi = result["real"]["document_ci_pp"]
    result["primary_criterion"] = abs(result["real"]["difference_pp"]) >= cfg["interaction_c_pp"] and (lo > 0 or hi < 0)
    result["secondary_comparative_criterion"] = result["real_minus_null"]["document_ci_pp"][0] > 0 or result["real_minus_null"]["document_ci_pp"][1] < 0
    result["scope"] = "real few-shot I_C primary; support sets/configuration conditional; null secondary, no same-sign gate"
    save(root(cfg) / f"reports/c_{population}_interactions.json", result)
    curves = []
    for name, hits in mean_hits.items():
        curves += [{"condition": name, **row} for row in ev.summary(hits, cohort)]
    csvout(root(cfg) / f"reports/c_{population}_curves.csv", curves)
    # Document/label-sensitive score-change summaries, stratified before intervention.
    residuals = defaultdict(list)
    for i, d in enumerate(docs):
        baseline_order = rank(original[i])
        positions = np.empty(len(data["ids"]), dtype=int)
        positions[baseline_order] = np.arange(1, len(data["ids"]) + 1)
        for j, c in enumerate(cohort):
            bucket = "top200" if positions[cols[j]] <= 200 else "201-500" if positions[cols[j]] <= 500 else "501+"
            status = "gold" if c in d["gold"] else "nongold"
            residuals[("real", bucket, status)].append(real[i, cols[j]] - original[i, cols[j]])
            residuals[("null", bucket, status)].append(null[i, cols[j]] - original[i, cols[j]])
    save(root(cfg) / f"reports/c_{population}_graph_residuals.json",
         [{"arm": arm, "rank_stratum": bucket, "pairs": status, **quantiles(v)}
          for (arm, bucket, status), v in residuals.items()])
    return result
