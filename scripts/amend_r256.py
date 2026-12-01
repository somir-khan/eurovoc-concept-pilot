"""Create a separate pre-dev R256 run, preserving and reusing the R64 run."""
import argparse
import json
import os
from pathlib import Path
import shutil

import numpy as np

from pilot.io import REPO, config, digest, protocol_digest, read, rows, save, sha
from pilot.representations import AMENDED_PRIMARY


def amend(repo, old_root, new_root, activate=False):
    repo, old_root, new_root = map(lambda p: Path(p).resolve(), (repo, old_root, new_root))
    cfg = config(repo / "config.json")
    local = repo / "local.json"
    previous_cfg = config(local) if local.exists() else dict(cfg)
    cfg.update(source_root=previous_cfg["source_root"], artifacts=str(new_root),
               plan=str(repo / "design/PILOT_PLAN.md"))
    if cfg.get("stage_r_primary") != AMENDED_PRIMARY:
        raise ValueError("Checkout the reviewed R256 amendment first")
    if new_root.exists() or new_root.is_relative_to(old_root) or old_root.is_relative_to(new_root):
        raise ValueError("Use a new, separate artifact directory; no existing run is overwritten")
    if new_root.is_relative_to((Path(cfg["source_root"]) / "p1_eurovoc48").resolve()):
        raise ValueError("The amended run must be outside Paper 1")
    if any((old_root / n).exists() for n in ("DEV_SCORING_STARTED.json", "C_DEV_STARTED.json")):
        raise ValueError("Cannot amend after development scoring")
    if list((old_root / "selections").glob("*.json")):
        raise ValueError("Amend before freezing R/A/B/C selections")
    if any(p.name.startswith("dev.") for p in (old_root / "scores").glob("*")):
        raise ValueError("Cannot amend a run with development score artifacts")
    old_manifest = read(old_root / "data/manifest.json")
    old_protocol = {k: v for k, v in cfg.items() if k != "stage_r_primary"}
    if old_manifest["config_digest"] != protocol_digest(old_protocol):
        raise ValueError("Only the declared R256 primary may change; old protocol differs")
    query = old_root / "data/query.jsonl.gz"
    final = read(old_root / "data/query_finalization.json")
    if final["query_sha256"] != sha(query):
        raise ValueError("Finalized pseudo-query population changed")
    # Authenticate reusable vectors against unchanged text, ID order and pinned models.
    concepts = read(old_root / "data/concepts.json")
    models = read(old_root / "data/models.lock.json")
    hashes = {d["id"]: d["text_sha256"] for name in ("query", "dev", "fit")
              for d in rows(old_root / f"data/{name}.jsonl.gz")}
    embedding_files = sorted(p for p in (old_root / "embeddings").rglob("*") if p.is_file())
    for p in embedding_files:
        rel = p.relative_to(old_root / "embeddings")
        if p.suffix != ".npz" and not p.name.endswith(".audit.json"):
            raise ValueError(f"Unexpected or interrupted embedding cache: {rel}")
        if p.suffix != ".npz":
            continue
        if rel.parts[0] not in models:
            raise ValueError(f"Unknown encoder cache: {rel}")
        with np.load(p, allow_pickle=False) as z:
            if str(z["model_digest"]) != digest(models[rel.parts[0]]):
                raise ValueError(f"Stale model cache: {rel}")
            if len(rel.parts) == 2 and p.name == "concepts.npz":
                if z["ids"].tolist() != concepts["ids"] or str(z["texts_digest"]) != digest(concepts["texts"]):
                    raise ValueError(f"Stale concept cache: {rel}")
            elif len(rel.parts) == 3 and rel.parts[1] in {"u64", "u256", "prefix"}:
                if p.stem not in hashes or str(z["text_sha256"]) != hashes[p.stem]:
                    raise ValueError(f"Stale document cache: {rel}")
            else:
                raise ValueError(f"Unexpected embedding path: {rel}")
    # Copies for mutable data/metadata; immutable .npz bytes can share disk blocks.
    shutil.copytree(old_root / "data", new_root / "data")
    archive = new_root / "amendments/pre_r256"
    archive.mkdir(parents=True)
    if local.exists():
        shutil.copy2(local, archive / "local.json")
    if (old_root / "reports").exists():
        shutil.copytree(old_root / "reports", archive / "reports")
    copied, linked = 0, 0
    for p in embedding_files:
        target = new_root / "embeddings" / p.relative_to(old_root / "embeddings")
        target.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix == ".npz":
            try:
                os.link(p, target)
                linked += 1
                continue
            except OSError:
                pass
        shutil.copy2(p, target)
        copied += 1
    for name in ("reproduction.json", "environment.json"):
        source = old_root / "reports" / name
        if source.exists():
            (new_root / "reports").mkdir(exist_ok=True)
            shutil.copy2(source, new_root / "reports" / name)
    amendment = {"id": "r256_training_amendment_2026_12_01", "primary": AMENDED_PRIMARY,
                 "old_artifacts": str(old_root), "previous_manifest_sha256": sha(old_root / "data/manifest.json"),
                 "previous_config_digest": old_manifest["config_digest"], "config_digest": protocol_digest(cfg),
                 "previous_plan_sha256": old_manifest.get("plan_sha256"),
                 "plan_sha256": sha(cfg["plan"]), "query_sha256": sha(query),
                 "query_finalization_sha256": sha(old_root / "data/query_finalization.json"),
                 "embedding_npz_hardlinked": linked, "embedding_files_copied": copied,
                 "score_matrices_reused": False, "old_run_preserved": True,
                 "evidence": "design/R256_AMENDMENT.md; training outputs supplied by user, not independent local inference"}
    manifest = dict(old_manifest)
    manifest.update(config_digest=protocol_digest(cfg), plan_sha256=sha(cfg["plan"]),
                    protocol_amendment=amendment["id"])
    manifest["source_hashes"] = {k: v for k, v in old_manifest.get("source_hashes", {}).items()
                                 if v != old_manifest.get("plan_sha256")}
    manifest["source_hashes"][str(Path(cfg["plan"]))] = sha(cfg["plan"])
    save(new_root / "data/manifest.json", manifest)
    save(new_root / "data/r256_amendment.json", amendment)
    save(new_root / "amendments/pre_r256/manifest.json", old_manifest)
    save(new_root / "run_config.json", cfg)
    if activate:
        save(local, cfg)
    return {**amendment, "artifacts": str(new_root), "activated_local_config": activate}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-artifacts", type=Path, required=True)
    parser.add_argument("--to-artifacts", type=Path, required=True)
    parser.add_argument("--activate", action="store_true", help="Back up and replace ignored local.json")
    args = parser.parse_args()
    print(json.dumps(amend(REPO, args.from_artifacts, args.to_artifacts, args.activate), indent=2))
