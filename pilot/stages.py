"""Resumable training-selected R/A/B experiments and historical reproduction."""
import gzip
import hashlib
from pathlib import Path

import numpy as np

from .embeddings import concept_vectors, document_vectors, source_tokenizer, windows
from .graph import index_neighbours, normalize, pool_vectors, propagate
from .io import digest, freeze, mark_dev, npz, protect_before_dev, read, require_prepared, root, rows, save, selection, sha, csvout, REPO, protocol_digest
from .metrics import Evidence
from .representations import primary as primary_recipe, references, AMENDED_PRIMARY
from .scoring import BM25, counterfactual, dense, rank, rrf


def context(cfg, population):
    require_prepared(cfg)
    data = read(root(cfg) / "data/concepts.json")
    graph = read(root(cfg) / "data/graph.json")
    docs = list(rows(root(cfg) / "data" / f"{population}.jsonl.gz"))
    return docs, data, graph, Evidence(docs, data["ids"], data["frequencies"], graph)


def matrix(cfg, key, docs, columns, producer, recipe):
    folder = root(cfg) / "scores"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{key}.npy"
    implementation = {p.name: sha(p) for p in sorted((REPO / "pilot").glob("*.py"))}
    identity = digest({"recipe": recipe, "implementation": implementation,
                       "documents": [(d["id"], d["text_sha256"]) for d in docs],
                       "columns": columns})
    meta = path.with_suffix(".json")
    if path.exists():
        if read(meta)["identity"] != identity:
            raise ValueError(f"Stale score matrix {key}")
        return np.load(path, mmap_mode="r", allow_pickle=False)
    temp = path.with_suffix(".partial.npy")
    progress = path.with_suffix(".progress.json")
    start = 0
    shape = (len(docs), columns)
    if temp.exists() and progress.exists():
        state = read(progress)
        if state["identity"] != identity:
            raise ValueError(f"Interrupted matrix {key} has a different identity")
        scores = np.lib.format.open_memmap(temp, mode="r+", dtype=np.float32, shape=shape)
        start = state["rows"]
    else:
        scores = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=shape)
    for number in range(start, len(docs)):
        value = np.asarray(producer(number, docs[number]), dtype=np.float32)
        if value.shape != (columns,) or not np.isfinite(value).all():
            raise ValueError(f"Invalid score row {key}/{number}")
        scores[number] = value
        if number % 100 == 0:
            scores.flush()
            save(progress, {"identity": identity, "rows": number + 1})
            print(f"scores {key}: {number + 1}/{len(docs)}", flush=True)
    scores.flush()
    del scores
    temp.replace(path)
    save(meta, {"identity": identity, "recipe": recipe, "documents": [d["id"] for d in docs], "shape": shape})
    return np.load(path, mmap_mode="r", allow_pickle=False)


def dense_matrix(cfg, population, encoder, representation="max", kind="u64", vectors=None, arm="original"):
    docs, data, _, _ = context(cfg, population)
    vectors = concept_vectors(cfg, encoder) if vectors is None else vectors
    recipe = {"encoder": encoder, "representation": representation, "kind": kind,
              "concept_vectors": hashlib.sha256(np.ascontiguousarray(vectors).tobytes()).hexdigest(),
              "arm": arm, "operation": "dense_v1"}
    return matrix(cfg, f"{population}.{encoder}.{kind}.{representation}.{arm}", docs, len(data["ids"]),
                  lambda _, d: dense(document_vectors(cfg, encoder, kind, d), vectors, representation), recipe)


def lexical_matrix(cfg, population):
    docs, data, _, _ = context(cfg, population)
    index = BM25([data["texts"][i] for i in data["ids"]], cfg["bm25"]["k1"], cfg["bm25"]["b"])
    tok = source_tokenizer(cfg)
    return matrix(cfg, f"{population}.lexical", docs, len(data["ids"]),
                  lambda _, d: index.score(windows(d["text"], tok, 64)),
                  {"bm25": cfg["bm25"], "texts": digest(data["texts"]), "window": 64})


def summary(cfg, name, evidence, scores, length_strata=False):
    results = []
    for k in cfg["budgets"]:
        hits = evidence.hits(scores, k)
        results.extend({"arm": name, "budget": k, "length_stratum": "all", **row} for row in evidence.summary(hits))
        if length_strata:
            lengths = np.asarray([d["content_tokens"] for d in evidence.documents])
            groups = {"source_tokens_le512": lengths <= 512,
                      "source_tokens_513_1023": (lengths > 512) & (lengths < 1024),
                      "source_tokens_ge1024": lengths >= 1024}
            for group, mask in groups.items():
                results.extend({"arm": name, "budget": k, "length_stratum": group, **row}
                               for row in evidence.summary(hits, document_mask=mask))
    return results


def _measure(ev, scores, macro=False, band="pooled_tail"):
    return ev.estimate(ev.hits(scores), ev.mask(band), macro)


def _paired(cfg, ev, a, b, macro=False, band="pooled_tail"):
    mask = ev.mask(band)
    return ev.contrast([(1, ev.hits(a), mask, macro), (-1, ev.hits(b), mask, macro)],
                       cfg["bootstrap_repetitions"], cfg["bootstrap_seed"])


def reproduce(cfg):
    require_prepared(cfg)
    source = Path(cfg["source_root"]) / "p1_eurovoc48/inputs"
    manifest = read(source / "manifest.json")
    for name in ("dev_windows.jsonl.gz", "concept_reader_text_en.jsonl", "label_frequencies.csv", "concepts_en.jsonl"):
        if sha(source / name) != manifest["input_hashes"][name]:
            raise ValueError(f"Historical input hash mismatch: {name}")
    docs = list(rows(source / "dev_windows.jsonl.gz"))
    data = read(root(cfg) / "data/concepts.json")
    graph = read(root(cfg) / "data/graph.json")
    old = Path(cfg["source_root"]) / "p1_results/results/e5/embeddings"
    with np.load(old / "concepts.npz", allow_pickle=False) as z:
        cv = z["vectors"]
    if cv.shape != (len(data["ids"]), 768):
        raise ValueError("Unexpected historical concept matrix")
    ev = Evidence(docs, data["ids"], data["frequencies"], graph)
    hits = []
    for j, doc in enumerate(docs):
        with np.load(old / f"u64_{doc['id']}.npz", allow_pickle=False) as z:
            v = z["vectors"]
        if v.shape[0] != len(doc["windows"]["64"]):
            raise ValueError("Historical window alignment mismatch")
        scores = dense(v, cv)
        top = set(rank(scores)[:200])
        hits.extend(float(ev.lookup[c] in top) for c in doc["gold"])
        if j % 100 == 0:
            print(f"reproduction {j + 1}/{len(docs)}", flush=True)
    hits = np.asarray(hits)
    mask = ev.mask("pooled_tail")
    outcome = {"documents": len(docs), "tail_hits": int(hits[mask].sum()), "tail_positives": int(mask.sum()),
               "tail_recall": ev.estimate(hits, mask), "frequent_recall": ev.estimate(hits, ev.mask("frequent")),
               "source": "read-only historical e5 u64 cache", "test_opened": False}
    outcome["passed"] = (outcome["tail_hits"], outcome["tail_positives"]) == (396, 1124)
    save(root(cfg) / "reports/reproduction.json", outcome)
    csvout(root(cfg) / "reports/reproduction_metrics.csv", ev.summary(hits))
    if not outcome["passed"]:
        raise ValueError(f"Baseline reproduction failed: {outcome}")
    return outcome


def stage_r(cfg, population="query", sensitivities=True):
    if population not in {"query", "dev"}:
        raise ValueError("R requires query or dev population")
    if cfg.get("stage_r_primary") != AMENDED_PRIMARY:
        raise ValueError("Use the amended configuration with explicit MPNet u256 max primary")
    if population == "query":
        protect_before_dev(cfg)
        finalized = read(root(cfg) / "data/query_finalization.json")
        if finalized["query_sha256"] != sha(root(cfg) / "data/query.jsonl.gz"):
            raise ValueError("Pseudo-query population changed after finalization")
    else:
        selection(cfg, "r")
        mark_dev(cfg)
    docs, data, graph, ev = context(cfg, population)
    candidates = []
    metrics = []
    arrays = {}
    for encoder in ("e5", "mpnet"):
        for rep in ("max", "centroid"):
            key = f"{encoder}.{rep}"
            arrays[key] = dense_matrix(cfg, population, encoder, rep)
            score = _measure(ev, arrays[key])
            if score is None:
                raise ValueError("No tuning tail positives")
            candidates.append({"id": key, "encoder": encoder, "representation": rep, "kind": "u64", "tail_micro": score,
                               "frequent_micro": _measure(ev, arrays[key], band="frequent")})
            metrics += summary(cfg, key, ev, arrays[key], length_strata=True)
    ordered = sorted(candidates, key=lambda v: (-v["tail_micro"], v["id"]))
    promoted = dense_matrix(cfg, population, "mpnet", "max", "u256")
    metrics += summary(cfg, AMENDED_PRIMARY["id"], ev, promoted, length_strata=True)
    if population == "query":
        report = _paired(cfg, ev, arrays[ordered[0]["id"]], arrays[ordered[1]["id"]])
        report["interpretation"] = "post-selection diagnostic; not a superiority claim or performance gate"
        report["comparison"] = f"original R64 main-grid winner {ordered[0]['id']} minus {ordered[1]['id']}"
        save(root(cfg) / "reports/r_selection_uncertainty.json", report)
        if sensitivities:
            reports = []
            for encoder in ("e5", "mpnet"):
                for kind, rep in [("u256", "max"), ("prefix", "prefix")]:
                    scores = dense_matrix(cfg, population, encoder, rep, kind)
                    from .embeddings import audit_summary
                    audit = audit_summary(cfg, encoder, population, kind) if kind == "prefix" else None
                    reports.append({"encoder": encoder, "kind": kind, "tail_micro": _measure(ev, scores), "encoding_audit": audit,
                                    "scope": "training-only sensitivity; does not silently replace primary"})
            save(root(cfg) / "reports/r_training_sensitivities.json", reports)
        amendment_comparisons = []
        prefix = dense_matrix(cfg, population, "mpnet", "prefix", "prefix") if sensitivities else None
        for name, scores in [("mpnet.u64.max", arrays["mpnet.max"]), ("mpnet.prefix", prefix)]:
            if scores is not None:
                for band in ("pooled_tail", "frequent"):
                    amendment_comparisons.append({"comparison": f"mpnet.u256.max minus {name}", "band": band,
                        "interpretation": "post-selection training diagnostic; no new performance gate",
                        **_paired(cfg, ev, promoted, scores, band=band)})
        save(root(cfg) / "reports/r_amendment_comparisons.json", amendment_comparisons)
        save(root(cfg) / "reports/r_proposal.json",
             {"primary": dict(AMENDED_PRIMARY),
              "rule": "documented_training_only_r256_amendment_fixed_before_dev", "ranking": ordered,
              "ranking_scope": "original four R64 references; amended primary fixed separately",
              "amendment": "design/R256_AMENDMENT.md",
              "query_ids": [d["id"] for d in docs], "config_digest": protocol_digest(cfg),
              "implementation_digest": digest({p.name: sha(p) for p in sorted((REPO / "pilot").glob("*.py"))}),
              "query_sha256": sha(root(cfg) / "data/query.jsonl.gz"), "sensitivities_complete": sensitivities,
              "status": "proposal only; finalize-r after reviewing training sensitivities"})
    csvout(root(cfg) / f"reports/r_{population}.csv", metrics)
    return ordered


def finalize_r(cfg, reason):
    protect_before_dev(cfg)
    proposed = read(root(cfg) / "reports/r_proposal.json")
    if not reason.strip():
        raise ValueError("Record the training representation/sensitivity review")
    if proposed["primary"] != cfg.get("stage_r_primary"):
        raise ValueError("R proposal does not match the amended primary recipe")
    if proposed["config_digest"] != protocol_digest(cfg) or proposed["query_sha256"] != sha(root(cfg) / "data/query.jsonl.gz"):
        raise ValueError("Stage R proposal input identity changed")
    if proposed["implementation_digest"] != digest({p.name: sha(p) for p in sorted((REPO / "pilot").glob("*.py"))}):
        raise ValueError("Code changed after Stage R proposal; recompute under the intended code revision")
    if not proposed["sensitivities_complete"]:
        raise ValueError("Complete training sensitivities before finalizing R")
    freeze(cfg, "r", {k: proposed[k] for k in ("primary", "rule", "ranking", "query_ids")}
           | {"training_sensitivity_review": reason,
              "amendment": proposed["amendment"], "ranking_scope": proposed["ranking_scope"],
              "sensitivities_digest": digest(read(root(cfg) / "reports/r_training_sensitivities.json"))})
    return selection(cfg, "r")


def structural_matrix(cfg, population, setting, null=False):
    primary = primary_recipe(cfg)
    encoder, rep = primary["encoder"], primary["representation"]
    docs, data, graph, _ = context(cfg, population)
    ns = index_neighbours(graph, setting["relation"], null, cfg["null_seed"])
    name = f"{setting['family']}.{setting['relation']}.{setting['weight']:g}" + (".null" if null else "")
    if setting["family"] == "vector":
        cv = pool_vectors(concept_vectors(cfg, encoder), ns, setting["weight"])
        return dense_matrix(cfg, population, encoder, rep, primary["kind"], vectors=cv, arm=name)
    if setting["family"] != "score":
        raise ValueError("Unsupported structural family")
    base = dense_matrix(cfg, population, encoder, rep, primary["kind"])
    return matrix(cfg, f"{population}.{encoder}.{primary['kind']}.{rep}.{name}", docs, len(data["ids"]),
                  lambda i, _: propagate(base[i], ns, setting["weight"]),
                  {"setting": setting, "graph": digest(graph), "null": null, "primary": primary})


def stage_a(cfg, population="query"):
    primary = primary_recipe(cfg)
    if population == "query":
        protect_before_dev(cfg)
    else:
        selection(cfg, "a")
        mark_dev(cfg)
    docs, data, graph, ev = context(cfg, population)
    original = dense_matrix(cfg, population, primary["encoder"], primary["representation"], primary["kind"])
    lexical = lexical_matrix(cfg, population)
    variants, metrics, arrays = [], [], {}
    for family in ("vector", "score"):
        for relation in cfg["relations"]:
            for weight in cfg["blend_weights"]:
                setting = {"family": family, "relation": relation, "weight": weight}
                name = f"{family}.{relation}.{weight:g}"
                scores = structural_matrix(cfg, population, setting)
                arrays[name] = scores
                tail = _measure(ev, scores)
                loss = 100 * (_measure(ev, original, band="frequent") - _measure(ev, scores, band="frequent"))
                variants.append({"id": name, "setting": setting, "tail_micro": tail,
                                 "tail_macro": _measure(ev, scores, True), "frequent_loss_pp": loss,
                                 "eligible": loss <= cfg["frequent_loss_pp"]})
                metrics += summary(cfg, name, ev, scores)
    if population == "query":
        ordered = sorted(variants, key=lambda v: (-v["tail_micro"], v["setting"]["weight"], v["id"]))
        eligible = [v for v in ordered if v["eligible"]]
        hybrids = []
        for weight in cfg["lexical_weights"]:
            hybrid = np.asarray([rrf(d, l, weight, cfg["rrf_constant"]) for d, l in zip(original, lexical)])
            hybrids.append({"weight": weight, "tail_micro": _measure(ev, hybrid)})
        fusion = sorted(hybrids, key=lambda v: (-v["tail_micro"], v["weight"]))[0]["weight"]
        selected = eligible[0] if eligible else None
        freeze(cfg, "a", {"selected": selected["setting"] if selected else None,
                          "selected_id": selected["id"] if selected else None, "lexical_weight": fusion,
                          "best_ineligible": next((v for v in ordered if not v["eligible"]), None), "ranking": ordered})
        if len(eligible) > 1:
            diagnostic = _paired(cfg, ev, arrays[eligible[0]["id"]], arrays[eligible[1]["id"]])
            diagnostic["interpretation"] = "post-selection diagnostic, among eligible variants"
            save(root(cfg) / "reports/a_selection_uncertainty.json", diagnostic)
        b_options = [v for v in variants if v["setting"]["family"] == "vector" and v["setting"]["relation"] in {"parent", "sibling", "related"}]
        b_order = sorted(b_options, key=lambda v: (-v["tail_macro"], v["setting"]["weight"], v["setting"]["relation"]))
        freeze(cfg, "b", {"setting": b_order[0]["setting"], "rule": "training_complete_intervention_macro_tail_at200", "ranking": b_order})
        bdiag = _paired(cfg, ev, arrays[b_order[0]["id"]], arrays[b_order[1]["id"]], True)
        bdiag["interpretation"] = "post-selection diagnostic; B did not select largest interaction"
        save(root(cfg) / "reports/b_selection_uncertainty.json", bdiag)
    chosen = selection(cfg, "a")
    selected_scores = structural_matrix(cfg, population, chosen["selected"]) if chosen["selected"] else original
    hybrid0 = matrix(cfg, f"{population}.A2", docs, len(data["ids"]),
                     lambda i, _: rrf(original[i], lexical[i], chosen["lexical_weight"], cfg["rrf_constant"]),
                     {"a": chosen, "primary": primary, "arm": "A2"})
    hybrid1 = matrix(cfg, f"{population}.A5", docs, len(data["ids"]),
                     lambda i, _: rrf(selected_scores[i], lexical[i], chosen["lexical_weight"], cfg["rrf_constant"]),
                     {"a": chosen, "primary": primary, "arm": "A5"})
    for name, scores in [("A0", original), ("A1", lexical), ("A2", hybrid0), ("A5", hybrid1)]:
        metrics += summary(cfg, name, ev, scores)
    csvout(root(cfg) / f"reports/a_{population}.csv", metrics)
    if population == "dev":
        tail, frequent = _paired(cfg, ev, hybrid1, hybrid0), _paired(cfg, ev, hybrid1, hybrid0, band="frequent")
        clear_gain = tail["difference_pp"] >= cfg["direction1_gain_pp"] and tail["document_ci_pp"][0] > 0
        report = {"primary": "A5-A2 full-dev micro tail recall@200", "tail": tail, "frequent": frequent,
                  "retrieval_criterion": clear_gain, "frequent_point_guardrail": frequent["difference_pp"] >= -cfg["frequent_loss_pp"],
                  "interpretation": "B qualifies mechanism; point guardrail is not noninferiority"}
        save(root(cfg) / "reports/direction1_retrieval.json", report)
        comparisons = []
        frozen = {r["id"]: dense_matrix(cfg, population, r["encoder"], r["representation"], r["kind"])
                  for r in references()}
        for comparator, scores in {"A0": original, **frozen}.items():
            for target, changed in [("selected_structural", selected_scores), ("A5", hybrid1)]:
                for band in ("pooled_tail", "frequent"):
                    comparisons.append({"target": target, "comparator": comparator, "band": band,
                                        "metric": "micro recall@200", "status": "secondary descriptive contrast",
                                        **_paired(cfg, ev, changed, scores, band=band)})
        save(root(cfg) / "reports/a_dev_secondary_comparisons.json", comparisons)
    return chosen


def stage_b(cfg, population="dev"):
    if population == "dev":
        mark_dev(cfg)
    docs, data, graph, ev = context(cfg, population)
    primary = primary_recipe(cfg)
    setting = selection(cfg, "b")["setting"]
    base = dense_matrix(cfg, population, primary["encoder"], primary["representation"], primary["kind"])
    changed = structural_matrix(cfg, population, setting)
    evidence_rows, own, before = [], [], []
    for di, doc in enumerate(docs):
        for c in doc["gold"]:
            i = ev.lookup[c]
            item = counterfactual(base[di], changed[di], i)
            evidence_rows.append({"document": doc["id"], "concept": c, "leaf": graph["nodes"][c]["leaf"],
                                  "train_documents": data["frequencies"][c], **item})
            own.append(float(item["rank_own"] <= 200))
            before.append(float(item["rank_original"] <= 200))
    own, before = np.asarray(own), np.asarray(before)
    leaf, nonleaf = ev.mask("pooled_tail", "leaf"), ev.mask("pooled_tail", "non_leaf")
    terms = [(1, own, leaf, True), (-1, before, leaf, True), (-1, own, nonleaf, True), (1, before, nonleaf, True)]
    result = ev.contrast(terms, cfg["bootstrap_repetitions"], cfg["bootstrap_seed"])
    result.update({"setting": setting, "two_sided": True, "own_change_is_counterfactual": True,
                   "leaf_delta_pp": 100 * (ev.estimate(own, leaf, True) - ev.estimate(before, leaf, True)),
                   "nonleaf_delta_pp": 100 * (ev.estimate(own, nonleaf, True) - ev.estimate(before, nonleaf, True))})
    result["frequency_strata"] = {}
    for band in ("few_shot", "zero_shot"):
        lmask, nmask = ev.mask(band, "leaf"), ev.mask(band, "non_leaf")
        stratified = [(1, own, lmask, True), (-1, before, lmask, True),
                      (-1, own, nmask, True), (1, before, nmask, True)]
        value = ev.contrast(stratified, cfg["bootstrap_repetitions"], cfg["bootstrap_seed"])
        value.update(leaf_positives=int(lmask.sum()), nonleaf_positives=int(nmask.sum()),
                     scope="descriptive; sparse or absent strata may be inconclusive")
        result["frequency_strata"][band] = value
    csvout(root(cfg) / f"reports/b_{population}_gold_ranks.csv", evidence_rows)
    save(root(cfg) / f"reports/b_{population}_interaction.json", result)
    # Children propagation is an invariant control irrespective of selected B relation.
    children = index_neighbours(graph, "child")
    leaves = np.asarray([graph["nodes"][c]["leaf"] for c in data["ids"]])
    for row in base:
        if not np.array_equal(row[leaves], propagate(row, children, .25)[leaves]):
            raise AssertionError("Children propagation changed leaf scores")
    if population == "dev":
        cases = []
        cells = []
        for is_leaf in (False, True):
            for gained in (False, True):
                candidates = [r for r in evidence_rows if r["leaf"] == is_leaf and
                              ((r["rank_original"] > 200 and r["rank_complete"] <= 200) if gained else
                               (r["rank_original"] <= 200 and r["rank_complete"] > 200))]
                from .data import ordering
                candidates.sort(key=lambda r: ordering(r["document"] + ":" + r["concept"], 20261201, "cases"))
                cases += [{**r, "recovered": gained, "annotation": "", "status": "requires human qualitative review"} for r in candidates[:6]]
                cells.append({"leaf": is_leaf, "recovered": gained, "available": len(candidates),
                              "requested": 6, "exported": min(6, len(candidates)),
                              "undersized": len(candidates) < 6})
        csvout(root(cfg) / "reports/b_cases_24.csv", cases)
        save(root(cfg) / "reports/b_case_cells.json", cells)
    return result
