"""Record test results and input/code identities without scientific GPU inference."""
import datetime
from pathlib import Path
import subprocess
import sys

from pilot.io import REPO, config, read, root, save, sha


def main():
    cfg = config()
    result = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                            cwd=REPO, capture_output=True, text=True)
    commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain"], text=True).strip()
    prepared = read(root(cfg) / "data/manifest.json")
    checked_sources = {name: sha(name) == expected for name, expected in prepared.get("source_hashes", {}).items()
                       if Path(name).is_file()}
    report = {"utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "tests_passed": result.returncode == 0, "test_output": result.stdout + result.stderr,
              "git_commit": commit, "git_worktree_clean": not status,
              "original_sources_unchanged": checked_sources,
              "code_hashes": {str(p.relative_to(REPO)): sha(p) for p in sorted((REPO / "pilot").glob("*.py"))},
              "plan_sha256": sha(REPO / "design/PILOT_PLAN.md"),
              "historical_reproduction": read(root(cfg) / "reports/reproduction.json"),
              "gpu_scientific_experiments_executed": False,
              "test_archive_opened": False}
    save(root(cfg) / "reports/implementation_validation.json", report)
    print(result.stdout + result.stderr)
    print("Saved reports/implementation_validation.json")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
