"""Fresh own/neighbour text controls with matching unrelated construction."""
import numpy as np

from .representations import primary as primary_recipe

from .embeddings import FrozenEncoder, document_vectors
from .graph import index_neighbours
from .io import digest, npz, read, root, rows, save, selection
from .metrics import Evidence
from .scoring import counterfactual
from .stages import context, dense_matrix


def fit_text(text, tokenizer, prefix, limit, maximum):
    """Check the decoded text's actual formatted length before any model batch."""
    original = tokenizer(text, add_special_tokens=False)["input_ids"]
    kept = min(len(original), limit)
    while kept >= 0:
        result = tokenizer.decode(original[:kept], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        content_length = len(tokenizer(result, add_special_tokens=False)["input_ids"])
        formatted_length = len(tokenizer(prefix + result, add_special_tokens=True)["input_ids"])
        if content_length <= limit and formatted_length <= maximum:
            return result, {"original_tokens": len(original), "retained_tokens": content_length,
                            "formatted_tokens": formatted_length, "truncated": kept < len(original),
                            "roundtrip_trimmed": min(len(original), limit) - kept}
        kept -= max(1, content_length - limit, formatted_length - maximum)
    raise ValueError("Input formatting alone exceeds encoder capacity")


def control_path(cfg, relation, null=False):
    return root(cfg) / "controls" / (relation + (".null" if null else "") + ".npz")


def encode_controls(cfg, device="cuda", batch=32, offline=True):
    primary = primary_recipe(cfg)
    encoder = primary["encoder"]
    runtime = FrozenEncoder(cfg, encoder, device, batch, offline)
    data = read(root(cfg) / "data/concepts.json")
    graph = read(root(cfg) / "data/graph.json")
    relations = [("own", False)] + [(r, False) for r in ("parent", "child", "sibling", "related")]
    # One B control, plus the parent fallback control only if C needs that family.
    relations += [(selection(cfg, "b")["setting"]["relation"], True)]
    if selection(cfg, "a")["selected"] is None and ("parent", True) not in relations:
        relations.append(("parent", True))
    limit = min(480, runtime.spec["max_length"] - runtime.tok.num_special_tokens_to_add(False)
                - len(runtime.tok(runtime.spec["prefix"], add_special_tokens=False)["input_ids"]))
    lengths = {c: len(t.split()) for c, t in data["texts"].items()}
    for relation, null in relations:
        path = control_path(cfg, relation, null)
        ns = index_neighbours(graph, relation, null, cfg["null_seed"]) if relation != "own" else None
        texts, audit = [], []
        for i, c in enumerate(data["ids"]):
            text = data["texts"][c]
            selected = []
            if ns is not None:
                neighbours = ns[i].tolist()
                if null:
                    # Match approximate text length to real neighbour text, without gold labels.
                    real = graph["neighbours"][relation][c][:8]
                    available = set(data["ids"]) - set(graph["neighbours"]["all"][c]) - {c}
                    for actual in real:
                        target_length = lengths[actual]
                        from .data import ordering
                        closest = min(abs(lengths[j] - target_length) for j in available)
                        pool = [j for j in available if abs(lengths[j] - target_length) == closest]
                        chosen = min(pool, key=lambda j: ordering(j, cfg["null_seed"], c + actual))
                        selected.append(chosen)
                        available.remove(chosen)
                else:
                    selected = [data["ids"][j] for j in neighbours[:8]]
                # Neighbour fields intentionally exclude definitions/scope notes.
                neighbour_texts = []
                for j in selected:
                    value = data["texts"][j]
                    value = value.split("definition:")[0].split("scopeNote:")[0]
                    neighbour_texts.append(value)
                if neighbour_texts:
                    text += f"\n{relation}: " + " ; ".join(neighbour_texts)
            text, fitted = fit_text(text, runtime.tok, runtime.spec["prefix"], limit, runtime.spec["max_length"])
            texts.append(text)
            audit.append({"concept": c, "neighbours": selected, **fitted})
        identity = digest({"encoder": encoder, "spec": runtime.spec, "texts": texts})
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                if str(z["identity"]) != identity:
                    raise ValueError("Changed text-control recipe")
            continue
        vectors, encoding_audit = runtime.encode(texts)
        npz(path, vectors=vectors, ids=np.asarray(data["ids"]), identity=np.asarray(identity))
        save(path.with_suffix(".json"), {"relation": relation, "null": null, "encoder": encoder,
                                       "text_budget": limit, "records": audit, "encoding": encoding_audit})


def vectors(cfg, relation, null=False):
    with np.load(control_path(cfg, relation, null), allow_pickle=False) as z:
        if z["ids"].tolist() != read(root(cfg) / "data/concepts.json")["ids"]:
            raise ValueError("Text control ID order mismatch")
        return z["vectors"]


def scores(cfg, population, relation, null=False):
    primary = primary_recipe(cfg)
    return dense_matrix(cfg, population, primary["encoder"], primary["representation"], primary["kind"],
                        vectors=vectors(cfg, relation, null), arm="text." + relation + (".null" if null else ""))


def report(cfg, population="dev"):
    docs, data, graph, ev = context(cfg, population)
    base = scores(cfg, population, "own")
    relation = selection(cfg, "b")["setting"]["relation"]
    result = {}
    contrast_terms = {}
    from .stages import summary
    from .io import csvout
    summaries = []
    for r in ("own", "parent", "child", "sibling", "related"):
        summaries += summary(cfg, "text." + r, ev, scores(cfg, population, r))
    csvout(root(cfg) / f"reports/b_{population}_text_variants.csv", summaries)
    for name, changed in [("real", scores(cfg, population, relation)), ("null", scores(cfg, population, relation, True))]:
        before, own = [], []
        for j, d in enumerate(docs):
            for c in d["gold"]:
                cf = counterfactual(base[j], changed[j], ev.lookup[c])
                before.append(float(cf["rank_original"] <= 200))
                own.append(float(cf["rank_own"] <= 200))
        before, own = np.asarray(before), np.asarray(own)
        leaf, other = ev.mask("pooled_tail", "leaf"), ev.mask("pooled_tail", "non_leaf")
        terms = [(1, own, leaf, True), (-1, before, leaf, True), (-1, own, other, True), (1, before, other, True)]
        contrast_terms[name] = terms
        result[name] = ev.contrast(terms, cfg["bootstrap_repetitions"], cfg["bootstrap_seed"])
    difference = contrast_terms["real"] + [(-c, h, m, macro) for c, h, m, macro in contrast_terms["null"]]
    result["real_minus_unrelated"] = ev.contrast(difference, cfg["bootstrap_repetitions"], cfg["bootstrap_seed"])
    save(root(cfg) / f"reports/b_{population}_fresh_text.json", result)
    return result
