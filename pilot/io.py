"""Atomic artifacts and protocol identities."""
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def protocol_digest(cfg):
    """Machine-specific input/output paths are not experimental settings."""
    return digest({k: v for k, v in cfg.items() if k not in {"source_root", "artifacts", "plan"}})


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    with temp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    temp.replace(path)


def rows(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_rows(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(temp, "wt", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    temp.replace(path)


def csvout(path, records):
    records = list(records)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def config(path=None):
    default = REPO / "local.json" if (REPO / "local.json").exists() else REPO / "config.json"
    path = Path(path or default).resolve()
    value = read(path)
    value["source_root"] = str((path.parent / value["source_root"]).resolve())
    value["artifacts"] = str((path.parent / value["artifacts"]).resolve())
    value["plan"] = str((path.parent / value["plan"]).resolve())
    # Artifacts must never be written into Paper 1's worktree.
    old_repo = Path(value["source_root"]) / "p1_eurovoc48"
    if Path(value["artifacts"]).is_relative_to(old_repo.resolve()):
        raise ValueError("Artifact root must be outside the Paper 1 repository")
    return value


def root(cfg):
    return Path(cfg["artifacts"])


def require_prepared(cfg):
    path = root(cfg) / "data" / "manifest.json"
    manifest = read(path)
    if manifest["config_digest"] != protocol_digest(cfg):
        raise ValueError("Configuration changed after preparation; use a new artifact directory")
    return manifest


def selection(cfg, name):
    return read(root(cfg) / "selections" / f"{name}.json")


def freeze(cfg, name, value):
    path = root(cfg) / "selections" / f"{name}.json"
    value = {**value, "config_digest": protocol_digest(cfg), "selection_population": "training_pseudo_queries"}
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Selection {name} is already frozen; use a new artifact root")
    else:
        save(path, value)


def protect_before_dev(cfg):
    if (root(cfg) / "DEV_SCORING_STARTED.json").exists():
        raise ValueError("Cannot change training selections after development scoring starts")


def mark_dev(cfg):
    path = root(cfg) / "DEV_SCORING_STARTED.json"
    if not path.exists():
        save(path, {"config_digest": protocol_digest(cfg), "meaning": "Dev outcomes observed; training selection frozen"})
