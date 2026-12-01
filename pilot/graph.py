"""DAG-aware typed neighbourhoods; no tree conversion."""
from collections import deque
import hashlib

import numpy as np


def identifier(uri):
    return str(uri).rsplit("/", 1)[-1]


def build(metadata):
    ids = sorted(metadata)
    universe = set(ids)
    parent = {i: set() for i in ids}
    child = {i: set() for i in ids}
    related = {i: set() for i in ids}
    for i, record in metadata.items():
        for p in map(identifier, record.get("broader", [])):
            if p not in universe or p == i:
                raise ValueError(f"Invalid broader edge {i} -> {p}")
            parent[i].add(p)
            child[p].add(i)
        for j in map(identifier, record.get("related", [])):
            if j not in universe or j == i:
                raise ValueError(f"Invalid related edge {i} -> {j}")
            related[i].add(j)
            related[j].add(i)
    degree = {i: len(parent[i]) for i in ids}
    queue = deque(i for i in ids if degree[i] == 0)
    depth = {i: 0 for i in ids}
    visited = 0
    while queue:
        i = queue.popleft()
        visited += 1
        for j in sorted(child[i]):
            depth[j] = max(depth[j], depth[i] + 1)
            degree[j] -= 1
            if degree[j] == 0:
                queue.append(j)
    if visited != len(ids):
        raise ValueError("Broader graph contains a cycle")
    sibling = {i: set().union(*(child[p] for p in parent[i])) - {i} for i in ids}
    types = {"parent": parent, "child": child, "sibling": sibling, "related": related}
    types["all"] = {i: set().union(*(t[i] for t in types.values())) for i in ids}
    nodes = {i: {"leaf": not bool(child[i]), "depth": depth[i],
                 "parents": len(parent[i]), "children": len(child[i]),
                 "siblings": len(sibling[i]), "related": len(related[i])} for i in ids}
    return {"ids": ids, "neighbours": {r: {i: sorted(v) for i, v in t.items()} for r, t in types.items()},
            "nodes": nodes, "summary": {"concepts": len(ids), "broader_edges": sum(map(len, parent.values())),
            "leaves": sum(not child[i] for i in ids), "roots": sum(not parent[i] for i in ids),
            "multi_parent": sum(len(parent[i]) > 1 for i in ids), "longest_chain_levels": max(depth.values()) + 1,
            "related_policy": "symmetric union; inverses inferred"}}


def index_neighbours(graph, relation, null=False, seed=20261201):
    ids = graph["ids"]
    lookup = {c: i for i, c in enumerate(ids)}
    out = []
    for c in ids:
        ns = graph["neighbours"][relation][c]
        if null and ns:
            excluded = set(graph["neighbours"]["all"][c]) | {c}
            available = [i for i in ids if i not in excluded]
            if len(available) < len(ns):
                raise ValueError("Cannot build count-matched unrelated neighbourhood")
            state = int(hashlib.sha256(f"{seed}:{relation}:{c}".encode()).hexdigest()[:16], 16)
            rng = np.random.default_rng(state)
            ns = sorted(rng.choice(available, len(ns), replace=False).tolist())
        out.append(np.asarray([lookup[i] for i in ns], dtype=np.int32))
    return out


def normalize(v):
    v = np.asarray(v, dtype=np.float32)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(norm <= 0) or not np.isfinite(v).all():
        raise ValueError("Zero/nonfinite embedding")
    return v / norm


def pool_vectors(vectors, neighbours, weight):
    out = vectors.copy()
    for i, ns in enumerate(neighbours):
        if len(ns):
            out[i] = (1 - weight) * vectors[i] + weight * vectors[ns].mean(axis=0)
    return normalize(out)


def propagate(scores, neighbours, weight):
    out = np.asarray(scores).copy()
    for i, ns in enumerate(neighbours):
        if len(ns):
            out[i] = (1 - weight) * scores[i] + weight * scores[ns].mean()
    return out
