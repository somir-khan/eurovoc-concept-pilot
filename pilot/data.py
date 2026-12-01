"""Training/dev preparation. Test archive members are never opened."""
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import shutil
import unicodedata
import zipfile

from .graph import build
from .io import config, csvout, digest, protocol_digest, read, root, rows, save, sha, write_rows


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalized_hash(text):
    return text_hash(" ".join(unicodedata.normalize("NFKC", text).casefold().split()))


def ordering(identifier, seed, purpose):
    return hashlib.sha256(f"{seed}:{purpose}:{identifier}".encode()).hexdigest()


def archive_records(path, member):
    if member not in {"train.jsonl", "dev.jsonl"}:
        raise ValueError("Only training and development members are permitted")
    with zipfile.ZipFile(path) as z:
        with z.open(member) as raw:
            for line in io.TextIOWrapper(raw, encoding="utf-8-sig"):
                row = json.loads(line)
                text = "\n".join([row["header"], row["recitals"]] + row["main_body"])
                yield {"id": str(row["celex_id"]), "text": text,
                       "gold": sorted(set(map(str, row["eurovoc_concepts"]))),
                       "text_sha256": text_hash(text)}


def concepts(cfg):
    base = Path(cfg["source_root"]) / "p1_eurovoc48" / "inputs"
    metadata = {r["concept_id"]: r for r in rows(base / "concepts_en.jsonl")}
    texts = {r["concept_id"]: r["text"] for r in rows(base / "concept_reader_text_en.jsonl")}
    with (base / "label_frequencies.csv").open(encoding="utf-8-sig") as f:
        freq = {r["concept_id"]: int(r["train_documents"]) for r in csv.DictReader(f)}
    if set(metadata) != set(texts) or set(freq) != set(texts) or len(freq) != 7201:
        raise ValueError("Concept/text/frequency universe mismatch")
    return metadata, texts, freq


def support_summary(documents, freq, graph):
    counts = Counter(c for d in documents for c in d["gold"])
    result = {}
    for band, predicate in {"frequent": lambda n: n > 50, "few_shot": lambda n: 1 <= n <= 50,
                            "zero_shot": lambda n: n == 0, "pooled_tail": lambda n: n <= 50}.items():
        relevant = {c: n for c, n in counts.items() if predicate(freq[c])}
        result[band] = {"positives": sum(relevant.values()), "concepts": len(relevant),
                        "leaf_positives": sum(n for c, n in relevant.items() if graph["nodes"][c]["leaf"]),
                        "per_concept": relevant}
    return result


def prepare(cfg):
    dest = root(cfg) / "data"
    if (dest / "manifest.json").exists():
        if read(dest / "manifest.json")["config_digest"] != protocol_digest(cfg):
            raise ValueError("Prepared data belongs to another config")
        return read(dest / "manifest.json")
    source = Path(cfg["source_root"])
    metadata, texts, freq = concepts(cfg)
    graph = build(metadata)
    archive = source / "data/p0_sources/dataset.zip"
    dev = sorted(archive_records(archive, "dev.jsonl"), key=lambda d: d["id"])
    train = sorted(archive_records(archive, "train.jsonl"), key=lambda d: d["id"])
    if len(dev) != 6000 or len(train) != 45000:
        raise ValueError("Unexpected original train/dev population")
    if len({d['id'] for d in dev + train}) != 51000:
        raise ValueError("Duplicate document IDs across source populations")
    if any(set(d["gold"]) - set(freq) for d in dev + train):
        raise ValueError("Unknown document label")
    audit_path = source / "outputs/p0_rev8_v3_2026-11-16/document_audit.csv"
    with audit_path.open(encoding="utf-8-sig") as f:
        audit = {(r["split"], r["celex_id"]): r for r in csv.DictReader(f)}
    for split, docs in [("dev", dev), ("train", train)]:
        for d in docs:
            a = audit[split, d["id"]]
            if d["text_sha256"] != a["text_sha256"] or d["gold"] != sorted(a["concept_ids"].split("|")):
                raise ValueError(f"Source audit mismatch: {d['id']}")
            d["content_tokens"] = int(a["content_tokens"])
    baseline_ids = [d["id"] for d in dev if audit["dev", d["id"]]["eligible_u64_k4"] == "1"]
    if len(baseline_ids) != 982:
        raise ValueError("Historical reproduction subset changed")
    dev_hashes = {normalized_hash(d["text"]) for d in dev}
    seen = set()
    fit, query_pool, exclusions = [], [], []
    for d in train:
        h = normalized_hash(d["text"])
        reason = "matches_dev" if h in dev_hashes else "duplicate_training_text" if h in seen else None
        if reason:
            exclusions.append({"id": d["id"], "reason": reason, "normalized_sha256": h})
            continue
        seen.add(h)
        d["normalized_sha256"] = h
        target = query_pool if int(ordering(d["id"], cfg["split_seed"], "split"), 16) % 5 == 0 else fit
        target.append(d)
    query_pool.sort(key=lambda d: ordering(d["id"], cfg["split_seed"], "query_order"))
    query = query_pool[:cfg["query_limit"]]
    fit_index = defaultdict(list)
    for d in fit:
        for c in d["gold"]:
            fit_index[c].append(d["id"])
    for name, records in [("dev", dev), ("fit", fit), ("query_pool", query_pool), ("query", query)]:
        write_rows(dest / f"{name}.jsonl.gz", records)
    save(dest / "concepts.json", {"ids": sorted(freq), "texts": texts, "frequencies": freq})
    save(dest / "concept_metadata.json", metadata)
    shutil.copyfile(source / "p1_eurovoc48/inputs/source_tokenizer.json", dest / "source_tokenizer.json")
    save(dest / "graph.json", graph)
    save(dest / "fit_index.json", fit_index)
    save(dest / "baseline_ids.json", baseline_ids)
    csvout(dest / "training_exclusions.csv", exclusions)
    save(dest / "query_support.json", support_summary(query, freq, graph))
    save(dest / "dev_support.json", support_summary(dev, freq, graph))
    files = [archive, audit_path, source / "p1_eurovoc48/models.lock.json", Path(cfg["plan"])]
    files += list((source / "p1_eurovoc48/inputs").glob("*.jsonl"))
    files += [source / "p1_eurovoc48/inputs/label_frequencies.csv", source / "p1_eurovoc48/inputs/source_tokenizer.json"]
    commit = subprocess.check_output(["git", "-C", str(source / "p1_eurovoc48"), "rev-parse", "HEAD"], text=True).strip()
    save(dest / "models.lock.json", {k: v for k, v in read(source / "p1_eurovoc48/models.lock.json").items() if k in {"e5", "mpnet"}})
    manifest = {"config_digest": protocol_digest(cfg), "plan_sha256": sha(cfg["plan"]), "paper1_commit": commit,
                "source_hashes": {str(p): sha(p) for p in files}, "opened_archive_members": ["train.jsonl", "dev.jsonl"],
                "test_opened": False, "dev_documents": len(dev), "original_train": len(train),
                "fit_documents": len(fit), "query_pool_documents": len(query_pool), "query_documents": len(query),
                "training_exclusions": len(exclusions), "normalization": "NFKC_casefold_whitespace_v1",
                "query_limit_finalized": False, "graph_summary": graph["summary"]}
    save(dest / "manifest.json", manifest)
    return manifest


def finalize_queries(cfg, reason):
    from .io import protect_before_dev, require_prepared
    require_prepared(cfg)
    protect_before_dev(cfg)
    path = root(cfg) / "data/query_finalization.json"
    selected = list(rows(root(cfg) / "data/query.jsonl.gz"))
    value = {"reason": reason, "query_ids": [d["id"] for d in selected],
             "query_sha256": sha(root(cfg) / "data/query.jsonl.gz"), "before_retrieval": True}
    if path.exists() and read(path) != value:
        raise ValueError("Pseudo-query population is already finalized")
    if not reason:
        raise ValueError("Record the count/cost rationale")
    save(path, value)
    manifest_path = root(cfg) / "data/manifest.json"
    manifest = read(manifest_path)
    manifest.update(query_limit_finalized=True, query_documents=len(selected), query_finalization_sha256=sha(path))
    save(manifest_path, manifest)
    return value


def extend_queries(cfg, limit, reason):
    from .io import protect_before_dev, require_prepared
    require_prepared(cfg)
    protect_before_dev(cfg)
    if (root(cfg) / "data/query_finalization.json").exists():
        raise ValueError("Pseudo-query population already finalized")
    if list((root(cfg) / "scores").glob("*query*")) or (root(cfg) / "selections/r.json").exists():
        raise ValueError("Query extension must precede any retrieval comparisons")
    record = root(cfg) / "data/query_extension.json"
    if record.exists():
        raise ValueError("Only one query extension is permitted")
    pool = list(rows(root(cfg) / "data/query_pool.jsonl.gz"))
    current = list(rows(root(cfg) / "data/query.jsonl.gz"))
    if not reason or not len(current) < limit <= len(pool):
        raise ValueError("Need reason and a larger available query count")
    selected = pool[:limit]
    write_rows(root(cfg) / "data/query.jsonl.gz", selected)
    graph = read(root(cfg) / "data/graph.json")
    freq = read(root(cfg) / "data/concepts.json")["frequencies"]
    save(root(cfg) / "data/query_support.json", support_summary(selected, freq, graph))
    save(record, {"previous": len(current), "final": limit, "reason": reason,
                  "ids": [d["id"] for d in selected], "decided_before_retrieval": True})
