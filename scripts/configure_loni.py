"""Verify a Git checkout against the separate data manifest; write ignored local paths."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess


def configure(repo, manifest_path):
    repo = Path(repo).resolve()
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "data_only_git_code_v1":
        raise ValueError("Use the current data-only handoff, not the superseded combined archive")
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if commit != manifest["expected_git_commit"]:
        raise ValueError(f"Checkout {manifest['expected_git_commit']} before using these data")
    def verify(base, records):
        for r in records:
            relative = PurePosixPath(r["path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unsafe handoff path")
            path = base.joinpath(*relative.parts)
            with path.open("rb") as f:
                actual = hashlib.file_digest(f, "sha256").hexdigest()
            if actual != r["sha256"]:
                raise ValueError(f"Handoff hash mismatch: {path}")
    verify(repo, manifest["code_files"])
    verify(manifest_path.parent, manifest["files"])
    cfg = json.loads((repo / "config.json").read_text(encoding="utf-8"))
    cfg.update(manifest["portable_paths"])
    # Permit the checkout in a different parent directory from the transferred data.
    for key in ("source_root", "artifacts"):
        cfg[key] = str((manifest_path.parent / cfg[key].removeprefix("../")).resolve())
    cfg["plan"] = str(repo / "design/PILOT_PLAN.md")
    path = repo / "local.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != cfg:
            raise ValueError("local.json already points to a different run; it was not overwritten")
    else:
        path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return {"git_commit": commit, "verified_code_files": len(manifest["code_files"]),
            "verified_data_files": len(manifest["files"]), "local_config": str(path)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).resolve().parents[2] / "HANDOFF_MANIFEST.json")
    args = parser.parse_args()
    print(json.dumps(configure(Path(__file__).resolve().parents[1], args.manifest), indent=2))
