"""Build a DATA-ONLY LONI handoff; code is checked out independently with Git."""
import argparse
import io
import json
from pathlib import Path
import subprocess
import tarfile

from pilot.data import ordering
from pilot.io import REPO, config, read, root, sha, save


def git_identity():
    commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain"], text=True).strip()
    if status:
        raise ValueError("Commit the reviewed code before creating the data handoff")
    tracked = subprocess.check_output(["git", "-C", str(REPO), "ls-files"], text=True).splitlines()
    return {"commit": commit, "files": [{"path": name, "sha256": sha(REPO / name)} for name in tracked]}


def package(cfg, destination):
    if not read(root(cfg) / "reports/reproduction.json")["passed"]:
        raise ValueError("A passing historical reproduction report is required")
    if not (root(cfg) / "data/query_finalization.json").exists():
        raise ValueError("Finalize pseudo-queries before handoff")
    code = git_identity()
    files = []
    artifact_name = root(cfg).name
    for p in sorted((root(cfg) / "data").rglob("*")):
        if p.is_file():
            if "test" in p.name.casefold() or p.suffix not in {".json", ".jsonl", ".csv", ".gz"}:
                raise ValueError(f"Unexpected prepared-data file; inspect before handoff: {p.name}")
            files.append((p, artifact_name + "/data/" + p.relative_to(root(cfg) / "data").as_posix()))
    for name in ["reproduction.json", "environment.json", "cohort_cost_estimates.json",
                 "implementation_validation.json", "decision_ledger.json"]:
        p = root(cfg) / "reports" / name
        if p.exists():
            files.append((p, artifact_name + "/reports/" + name))
    ids = sorted(read(root(cfg) / "data/baseline_ids.json"),
                 key=lambda i: ordering(i, 20261201, "drift"))[:12]
    for encoder in ["e5", "mpnet"]:
        base = Path(cfg["source_root"]) / f"p1_results/results/{encoder}/embeddings"
        for name in ["concepts.npz"] + [f"u64_{i}.npz" for i in ids]:
            files.append((base / name, f"pilot_sources/p1_results/results/{encoder}/embeddings/{name}"))
    names = [name for _, name in files]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate archive names")
    manifest = {
        "format": "data_only_git_code_v1", "expected_git_commit": code["commit"], "code_files": code["files"],
        "files": [{"path": name, "sha256": sha(p)} for p, name in files],
        "code_in_archive": False, "test_members_included": False, "model_weights_included": False,
        "portable_paths": {"source_root": "../pilot_sources", "artifacts": "../" + artifact_name,
                           "plan": "design/PILOT_PLAN.md"},
        "legacy_reference_scope": "12 drift documents per encoder plus original concept vectors",
    }
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(destination, "w:gz") as archive:
        for p, name in files:
            archive.add(p, arcname=name, recursive=False)
        payload = json.dumps(manifest, indent=2).encode()
        info = tarfile.TarInfo("HANDOFF_MANIFEST.json")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    save(destination.with_suffix(".manifest.json"), {**manifest, "archive_sha256": sha(destination)})
    save(root(cfg) / "reports/handoff_status.json",
         {"current": str(destination), "code_delivery": "Git checkout at expected_git_commit",
          "existing_loni_run": "Git update plus scripts.amend_r256; no second data upload required",
          "superseded": ["eurovoc-concept-pilot-loni.tar.gz (combined code/data)",
                         "eurovoc-concept-pilot-data.tar.gz (original R64 protocol; retain for provenance)"]})
    return {"path": str(destination), "bytes": destination.stat().st_size, "sha256": sha(destination),
            "expected_git_commit": code["commit"], "code_in_archive": False}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    print(json.dumps(package(config(), args.destination), indent=2))
