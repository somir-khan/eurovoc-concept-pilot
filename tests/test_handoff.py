"""Git code and data-only transfer boundaries."""
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from pilot.io import save, sha
from scripts.configure_loni import configure
from scripts.package_loni import package


class GitDataHandoff(unittest.TestCase):
    def test_data_package_contains_no_code_and_refuses_test_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            top = Path(tmp)
            art, source = top / "art", top / "source"
            save(art / "reports/reproduction.json", {"passed": True})
            save(art / "data/query_finalization.json", {"fixture": True})
            save(art / "data/baseline_ids.json", [])
            for encoder in ["e5", "mpnet"]:
                p = source / f"p1_results/results/{encoder}/embeddings/concepts.npz"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"synthetic drift reference")
            cfg = {"source_root": str(source), "artifacts": str(art)}
            identity = {"commit": "a" * 40, "files": [{"path": "README.md", "sha256": "fixture"}]}
            with patch("scripts.package_loni.git_identity", return_value=identity):
                out = top / "data.tar.gz"
                result = package(cfg, out)
                self.assertFalse(result["code_in_archive"])
                with tarfile.open(out) as archive:
                    names = archive.getnames()
                    manifest = json.load(archive.extractfile("HANDOFF_MANIFEST.json"))
                self.assertEqual(manifest["expected_git_commit"], "a" * 40)
                self.assertFalse(any(n.startswith("eurovoc-concept-pilot/") for n in names))
                (art / "data/test.jsonl.gz").write_bytes(b"must not ship")
                with self.assertRaisesRegex(ValueError, "Unexpected prepared-data"):
                    package(cfg, top / "blocked.tar.gz")

    def test_configure_verifies_git_and_data_without_changing_tracked_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            top = Path(tmp)
            repo = top / "code"
            repo.mkdir()
            cfg = {"source_root": "..", "artifacts": "../art", "plan": "design/PILOT_PLAN.md", "query_limit": 2000}
            save(repo / "config.json", cfg)
            data = top / "eurovoc-concept-pilot-artifacts/data/input.json"
            save(data, {"fixture": True})
            manifest = {"format": "data_only_git_code_v1", "expected_git_commit": "a" * 40,
                        "code_files": [{"path": "config.json", "sha256": sha(repo / "config.json")}],
                        "files": [{"path": data.relative_to(top).as_posix(), "sha256": sha(data)}],
                        "portable_paths": {"source_root": "../pilot_sources", "artifacts": "../eurovoc-concept-pilot-artifacts", "plan": "design/PILOT_PLAN.md"}}
            path = top / "HANDOFF_MANIFEST.json"
            save(path, manifest)
            with patch("scripts.configure_loni.subprocess.check_output", return_value="a" * 40):
                result = configure(repo, path)
                self.assertEqual(result["verified_data_files"], 1)
                self.assertEqual(json.loads((repo / "config.json").read_text()), cfg)
                self.assertEqual(configure(repo, path), result)
                data.write_text("tampered")
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    configure(repo, path)
            with patch("scripts.configure_loni.subprocess.check_output", return_value="b" * 40):
                with self.assertRaisesRegex(ValueError, "Checkout"):
                    configure(repo, path)


if __name__ == "__main__":
    unittest.main()
