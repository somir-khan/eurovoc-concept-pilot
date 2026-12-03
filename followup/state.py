"""Population/analysis identities and read-only pilot bindings."""
from pathlib import Path
from functools import lru_cache

from pilot.io import REPO, config as pilot_config, digest, read, root, save, sha


def settings(path=None):
    path = Path(path or (REPO / "followup.local.json" if (REPO / "followup.local.json").exists()
                         else REPO / "followup.json")).resolve()
    cfg = read(path)
    for key in ("pilot_root", "artifacts"):
        cfg[key] = str((path.parent / cfg[key]).resolve())
    source, target = Path(cfg["pilot_root"]), Path(cfg["artifacts"])
    protected = [source, REPO.parent / "eurovoc-concept-pilot", REPO.parent / "p1_eurovoc48"]
    if any(target == p.resolve() or target.is_relative_to(p.resolve()) or p.resolve().is_relative_to(target)
           for p in protected):
        raise ValueError("Use a separate follow-up root outside pilot/Paper 1 and their ancestors")
    if target == REPO or target.is_relative_to(REPO):
        raise ValueError("Keep results outside the follow-up Git checkout")
    return cfg


def protocol(cfg):
    return {k: v for k, v in cfg.items() if k not in {"pilot_root", "followup_root", "artifacts"}}


@lru_cache(maxsize=1)
def _runtime_defaults():
    return pilot_config(REPO / "config.json")


def runtime(cfg, source=False):
    base = dict(_runtime_defaults())
    base["artifacts"] = cfg["pilot_root"] if source else cfg["artifacts"]
    return base


def implementation():
    return {**{p.relative_to(REPO).as_posix(): sha(p)
               for folder in ("pilot", "followup", "e5") for p in sorted((REPO / folder).glob("*.py"))},
            'config.json': sha(REPO / 'config.json')}


def immutable(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Frozen record differs; use a new follow-up root: {path.name}")
    else:
        save(path, value)
    return value


def population(cfg):
    p = Path(cfg["artifacts"]) / "population.json"
    value = read(p)
    if value["protocol"] != protocol(cfg):
        raise ValueError("Follow-up protocol changed after population freeze")
    for name, expected in value["data_hashes"].items():
        if sha(Path(cfg["artifacts"]) / "data" / name) != expected:
            raise ValueError(f"Prepared follow-up data changed: {name}")
    return value


def binding(cfg):
    population(cfg)
    b = read(Path(cfg["artifacts"]) / "pilot_binding.json")
    for name, expected in b["source_hashes"].items():
        if sha(Path(cfg["pilot_root"]) / name) != expected:
            raise ValueError(f"Frozen pilot input changed: {name}")
    for name, expected in b["copied_hashes"].items():
        if sha(Path(cfg["artifacts"]) / name) != expected:
            raise ValueError(f"Follow-up pilot snapshot changed: {name}")
    return b


def analysis(cfg):
    binding(cfg)
    base = Path(cfg["artifacts"])
    a = read(base / "analysis.json")
    identity = {"protocol": protocol(cfg), "implementation": implementation(),
                "population_sha256": sha(base / "population.json"),
                "binding_sha256": sha(base / "pilot_binding.json"),
                "selection_sha256": sha(base / "selection.json"),
                "amendment_sha256": sha(REPO / cfg.get('amendment', "design/FOLLOWUP_AMENDMENT.md"))}
    if cfg.get('encoder') == 'e5':
        from e5.pipeline import validate_e5, freeze_inputs
        validate_e5(cfg)
        identity['e5_inputs'] = freeze_inputs(cfg)
    if a["identity"] != identity:
        raise ValueError("Analysis freeze changed; no confirmation permitted under these identities")
    if (sha(base / 'reports/pre_outcome_cost.json') != a['pre_outcome_cost_sha256']
            or sha(base / 'reports/coverage.json') != a['coverage_sha256']):
        raise ValueError('Cost/coverage record changed after analysis freeze')
    return a
