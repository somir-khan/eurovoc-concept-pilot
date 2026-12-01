"""Pinned frozen inference and authenticated embedding caches."""
import os
from pathlib import Path
import time

import numpy as np

from .data import ordering, text_hash
from .graph import normalize
from .io import digest, npz, read, root, rows, save, sha


def input_audit(lengths, maximum, shorten):
    retained = [min(n, maximum) if shorten else n for n in lengths]
    return {"texts": len(lengths), "shortened": sum(a > b for a, b in zip(lengths, retained)),
            "max_input_tokens": maximum, "original_input_tokens": lengths,
            "retained_input_tokens": retained,
            "retained_input_fraction": [b / a if a else 1.0 for a, b in zip(lengths, retained)],
            "token_count_scope": "encoder-native input tokens including prefix and special tokens"}


def windows(text, tokenizer, size=64):
    encoded = tokenizer.encode(text, add_special_tokens=False)
    n = len(encoded.ids)
    if n == 0:
        raise ValueError("Empty tokenized document")
    starts = [0] if n <= size else list(range(0, n - size + 1, size))
    if n > size and starts[-1] != n - size:
        starts.append(n - size)
    return [text[encoded.offsets[a][0]:encoded.offsets[min(a + size, n) - 1][1]] for a in starts]


def source_tokenizer(cfg):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(root(cfg) / "data/source_tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    return tok


def model_spec(cfg, encoder):
    return read(root(cfg) / "data/models.lock.json")[encoder]


class FrozenEncoder:
    def __init__(self, cfg, key, device="cuda", batch_size=32, offline=True):
        import torch
        from transformers import AutoModel, AutoTokenizer
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("A GPU is required for full inference. Cached CPU stages remain available.")
        self.torch, self.device, self.batch = torch, device, batch_size
        self.spec = model_spec(cfg, key)
        torch.set_num_threads(min(8, int(os.environ.get("SLURM_CPUS_PER_TASK", 8))))
        torch.manual_seed(20261117)
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.tok = AutoTokenizer.from_pretrained(self.spec["repo"], revision=self.spec["revision"],
                                               trust_remote_code=False, local_files_only=offline)
        self.model = AutoModel.from_pretrained(self.spec["repo"], revision=self.spec["revision"],
                                              trust_remote_code=False, local_files_only=offline,
                                              use_safetensors=True, attn_implementation="eager").to(device).eval()

    def inspect(self, texts, shorten=False):
        lengths = [len(x) for x in self.tok([self.spec["prefix"] + t for t in texts], truncation=False)["input_ids"]]
        if not shorten and max(lengths, default=0) > self.spec["max_length"]:
            raise ValueError("Window overflow; configuration invalid, no silent truncation")
        return input_audit(lengths, self.spec["max_length"], shorten)

    def encode(self, texts, shorten=False):
        formatted = [self.spec["prefix"] + t for t in texts]
        audit = self.inspect(texts, shorten)
        output = []
        for start in range(0, len(texts), self.batch):
            b = self.tok(formatted[start:start + self.batch], padding=True, truncation=shorten,
                         max_length=self.spec["max_length"], return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                hidden = self.model(**b).last_hidden_state
                mask = b["attention_mask"].unsqueeze(-1)
                vectors = (hidden * mask).sum(1) / mask.sum(1)
                vectors = self.torch.nn.functional.normalize(vectors, p=2, dim=1)
            output.append(vectors.cpu().numpy().astype(np.float32))
        return np.concatenate(output), audit


def cache_path(cfg, encoder, kind, document=None):
    path = root(cfg) / "embeddings" / encoder / kind
    return path / f"{document}.npz" if document else path.with_suffix(".npz")


def document_vectors(cfg, encoder, kind, document):
    path = cache_path(cfg, encoder, kind, document["id"])
    with np.load(path, allow_pickle=False) as z:
        if str(z["text_sha256"]) != document["text_sha256"] or str(z["model_digest"]) != digest(model_spec(cfg, encoder)):
            raise ValueError(f"Stale embedding cache: {path}")
        return z["vectors"]


def concept_vectors(cfg, encoder):
    path = cache_path(cfg, encoder, "concepts")
    with np.load(path, allow_pickle=False) as z:
        data = read(root(cfg) / "data/concepts.json")
        if z["ids"].tolist() != data["ids"] or str(z["texts_digest"]) != digest(data["texts"]):
            raise ValueError("Concept cache text or ID mismatch")
        if str(z["model_digest"]) != digest(model_spec(cfg, encoder)):
            raise ValueError("Concept model mismatch")
        return z["vectors"]


def encode(cfg, encoder, population, kind="u64", device="cuda", batch=32, offline=True, fresh_ids=None):
    from .io import require_prepared
    require_prepared(cfg)
    runtime = FrozenEncoder(cfg, encoder, device, batch, offline)
    tok = source_tokenizer(cfg)
    data = read(root(cfg) / "data/concepts.json")
    cp = cache_path(cfg, encoder, "concepts")
    if not cp.exists():
        vectors, audit = runtime.encode([data["texts"][i] for i in data["ids"]], shorten=True)
        npz(cp, vectors=vectors, ids=np.asarray(data["ids"]), texts_digest=np.asarray(digest(data["texts"])),
            model_digest=np.asarray(digest(runtime.spec)))
        save(cp.with_suffix(".audit.json"), audit)
    documents = list(rows(root(cfg) / "data" / f"{population}.jsonl.gz"))
    if population == "support" and not (root(cfg) / "selections/cohort.json").exists():
        raise ValueError("Support encoding requires a frozen cohort and supports")
    if fresh_ids is not None:
        documents = [d for d in documents if d["id"] in set(fresh_ids)]
    total = len(documents)
    for number, d in enumerate(documents):
        path = cache_path(cfg, encoder, kind, d["id"])
        texts = [d["text"]] if kind == "prefix" else windows(d["text"], tok, int(kind[1:]))
        if path.exists():
            document_vectors(cfg, encoder, kind, d)
            if not path.with_suffix(".audit.json").exists():
                save(path.with_suffix(".audit.json"), runtime.inspect(texts, kind == "prefix"))
            continue
        vectors, audit = runtime.encode(texts, shorten=kind == "prefix")
        npz(path, vectors=vectors, text_sha256=np.asarray(d["text_sha256"]),
            model_digest=np.asarray(digest(runtime.spec)))
        save(path.with_suffix(".audit.json"), audit)
        if number % 100 == 0:
            print(f"{encoder}/{population}/{kind}: {number + 1}/{total}", flush=True)
    if kind == "prefix" and fresh_ids is None:
        save(root(cfg) / f"reports/{encoder}_{population}_prefix_audit.json", audit_summary(cfg, encoder, population, kind))


def audit_summary(cfg, encoder, population, kind="prefix"):
    documents = list(rows(root(cfg) / "data" / f"{population}.jsonl.gz"))
    values = []
    for d in documents:
        path = cache_path(cfg, encoder, kind, d["id"]).with_suffix(".audit.json")
        if not path.exists():
            raise ValueError(f"Missing input audit for {d['id']}; rerun encode to backfill without new inference")
        audit = read(path)
        values.append({"id": d["id"], "source_tokens": d["content_tokens"], "shortened": audit["shortened"],
                       "original_input_tokens": sum(audit["original_input_tokens"]),
                       "retained_input_tokens": sum(audit["retained_input_tokens"]),
                       "retained_fraction": float(np.mean(audit["retained_input_fraction"]))})
    return {"encoder": encoder, "population": population, "kind": kind, "documents": len(values),
            "truncated_documents": sum(v["shortened"] > 0 for v in values),
            "mean_retained_fraction": float(np.mean([v["retained_fraction"] for v in values])),
            "scope": "native input tokens, includes formatting", "per_document": values}


def drift(cfg, encoder, sample_size=12):
    """Must compare fresh, same-input vectors before any old-cache import."""
    ids = read(root(cfg) / "data/baseline_ids.json")
    ids = sorted(ids, key=lambda i: ordering(i, 20261201, "drift"))[:sample_size]
    docs = {d["id"]: d for d in rows(root(cfg) / "data/dev.jsonl.gz")}
    old = Path(cfg["source_root"]) / f"p1_results/results/{encoder}/embeddings"
    with np.load(old / "concepts.npz", allow_pickle=False) as z:
        old_concepts = z["vectors"]
    new_concepts = concept_vectors(cfg, encoder)
    concept_delta = float(np.max(np.abs(old_concepts - new_concepts)))
    results = []
    for i in ids:
        with np.load(old / f"u64_{i}.npz", allow_pickle=False) as z:
            before = z["vectors"]
        after = document_vectors(cfg, encoder, "u64", docs[i])
        from .scoring import dense, rank
        before_scores, after_scores = dense(before, old_concepts), dense(after, new_concepts)
        old_top, new_top = set(rank(before_scores)[:200]), set(rank(after_scores)[:200])
        results.append({"id": i, "max_absolute_delta": float(np.max(np.abs(before - after))),
                        "min_cosine": float(np.min((normalize(before) * normalize(after)).sum(axis=1))),
                        "max_score_delta": float(np.max(np.abs(before_scores - after_scores))),
                        "candidate_entries": len(new_top - old_top), "candidate_exits": len(old_top - new_top)})
    # Predeclared numerical diagnostic thresholds, not performance gates.
    passed = concept_delta <= 1e-4 and all(r["max_absolute_delta"] <= 1e-4 and r["min_cosine"] >= .99999 for r in results)
    report = {"encoder": encoder, "sample": results, "compatible": passed,
              "concept_max_absolute_delta": concept_delta,
              "thresholds": {"max_absolute_delta": 1e-4, "min_cosine": .99999},
              "fresh_concept_vectors_required": True}
    save(root(cfg) / f"reports/drift_{encoder}.json", report)
    return report


def import_legacy(cfg, encoder):
    if not read(root(cfg) / f"reports/drift_{encoder}.json")["compatible"]:
        raise ValueError("Legacy import requires a passing fresh-overlap drift check")
    old = Path(cfg["source_root"]) / f"p1_results/results/{encoder}/embeddings"
    ids = set(read(root(cfg) / "data/baseline_ids.json"))
    for d in rows(root(cfg) / "data/dev.jsonl.gz"):
        if d["id"] not in ids:
            continue
        path = cache_path(cfg, encoder, "u64", d["id"])
        if path.exists():
            continue
        with np.load(old / f"u64_{d['id']}.npz", allow_pickle=False) as z:
            vectors = z["vectors"]
        npz(path, vectors=vectors, text_sha256=np.asarray(d["text_sha256"]),
            model_digest=np.asarray(digest(model_spec(cfg, encoder))), legacy_sha256=np.asarray(sha(old / f"u64_{d['id']}.npz")))
