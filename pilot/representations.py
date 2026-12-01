"""Explicit document recipes: amended primary and unchanged R64 references."""
from .io import selection


AMENDED_PRIMARY = {"id": "mpnet.u256.max", "encoder": "mpnet",
                   "representation": "max", "kind": "u256"}


def primary(cfg):
    record = selection(cfg, "r")
    value = record["primary"]
    if "kind" not in value:
        raise ValueError("R selection has no window kind; migrate the pre-dev run and rerun R")
    if value != cfg.get("stage_r_primary"):
        raise ValueError("R selection disagrees with the amended primary configuration")
    return value


def references():
    return [{"id": f"{encoder}.{rep}", "encoder": encoder,
             "representation": rep, "kind": "u64"}
            for encoder in ("e5", "mpnet") for rep in ("max", "centroid")]
