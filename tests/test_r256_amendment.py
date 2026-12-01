"""R256 migration preserves the old run and authenticated embedding bytes."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pilot.io import config, digest, npz, protocol_digest, read, require_prepared, save, sha, write_rows
from pilot.representations import AMENDED_PRIMARY
from scripts.amend_r256 import amend


class R256Amendment(unittest.TestCase):
    def fixture(self, top):
        repo, old, new = top / "code", top / "old", top / "r256"
        cfg = {"source_root": str(top / "source"), "artifacts": str(new),
               "plan": "design/PILOT_PLAN.md", "query_limit": 1,
               "stage_r_primary": AMENDED_PRIMARY}
        save(repo / "config.json", cfg)
        (repo / "design").mkdir()
        (repo / "design/PILOT_PLAN.md").write_text("Amended plan")
        old_cfg = {k: v for k, v in cfg.items() if k != "stage_r_primary"}
        save(old / "data/manifest.json", {"config_digest": protocol_digest(old_cfg), "plan_sha256": "old-plan"})
        doc = {"id": "d1", "text": "one", "text_sha256": "text-hash", "gold": ["c1"]}
        for pop in ("query", "dev", "fit"):
            write_rows(old / f"data/{pop}.jsonl.gz", [doc])
        save(old / "data/query_finalization.json", {"query_sha256": sha(old / "data/query.jsonl.gz")})
        models = {"mpnet": {"revision": "fixture"}}
        texts = {"c1": "label"}
        save(old / "data/models.lock.json", models)
        save(old / "data/concepts.json", {"ids": ["c1"], "texts": texts})
        npz(old / "embeddings/mpnet/concepts.npz", vectors=np.ones((1, 2)), ids=np.asarray(["c1"]),
            texts_digest=np.asarray(digest(texts)), model_digest=np.asarray(digest(models["mpnet"])))
        for kind in ("u64", "u256"):
            npz(old / f"embeddings/mpnet/{kind}/d1.npz", vectors=np.ones((1, 2)),
                text_sha256=np.asarray("text-hash"), model_digest=np.asarray(digest(models["mpnet"])))
        save(old / "reports/reproduction.json", {"passed": True})
        save(old / "reports/r_proposal.json", {"primary": "old"})
        save(old / "scores/query.old.json", {"old": True})
        return repo, old, new

    def test_migrate_preserves_old_run_query_identity_and_embeddings(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, old, new = self.fixture(Path(tmp))
            before = {p.relative_to(old): sha(p) for p in old.rglob("*") if p.is_file()}
            result = amend(repo, old, new, activate=True)
            self.assertEqual(result["primary"], AMENDED_PRIMARY)
            self.assertEqual(before, {p.relative_to(old): sha(p) for p in old.rglob("*") if p.is_file()})
            self.assertEqual(sha(old / "data/query_finalization.json"), sha(new / "data/query_finalization.json"))
            self.assertEqual(sha(old / "embeddings/mpnet/u256/d1.npz"), sha(new / "embeddings/mpnet/u256/d1.npz"))
            self.assertFalse((new / "scores").exists())
            self.assertFalse((new / "selections").exists())
            self.assertTrue((new / "amendments/pre_r256/reports/r_proposal.json").exists())
            self.assertEqual(require_prepared(config(repo / "local.json"))["protocol_amendment"], result["id"])
            with self.assertRaisesRegex(ValueError, "new, separate"):
                amend(repo, old, new)

    def test_refuses_dev_or_frozen_selection_before_writing(self):
        for marker in ("DEV_SCORING_STARTED.json", "C_DEV_STARTED.json", "selections/r.json", "scores/dev.mpnet.json"):
            with self.subTest(marker=marker), tempfile.TemporaryDirectory() as tmp:
                repo, old, new = self.fixture(Path(tmp))
                save(old / marker, {"started": True})
                with self.assertRaisesRegex(ValueError, "development|freezing"):
                    amend(repo, old, new)
                self.assertFalse(new.exists())

    def test_refuses_changed_model_or_finalized_query(self):
        for mutation in ("model", "query"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                repo, old, new = self.fixture(Path(tmp))
                if mutation == "model":
                    save(old / "data/models.lock.json", {"mpnet": {"revision": "changed"}})
                else:
                    save(old / "data/query_finalization.json", {"query_sha256": "changed"})
                with self.assertRaisesRegex(ValueError, "Stale model|population changed"):
                    amend(repo, old, new)
                self.assertFalse(new.exists())

    def test_cross_filesystem_copy_fallback_reuses_identical_vectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, old, new = self.fixture(Path(tmp))
            with patch("scripts.amend_r256.os.link", side_effect=OSError("different filesystem")):
                result = amend(repo, old, new)
            self.assertEqual(result["embedding_npz_hardlinked"], 0)
            self.assertEqual(result["embedding_files_copied"], 3)
            self.assertEqual(sha(old / "embeddings/mpnet/u256/d1.npz"), sha(new / "embeddings/mpnet/u256/d1.npz"))

    def test_text_controls_score_with_selected_window_kind(self):
        from pilot.text_controls import scores
        with patch("pilot.text_controls.primary_recipe", return_value=AMENDED_PRIMARY), \
             patch("pilot.text_controls.vectors", return_value=np.ones((1, 2))), \
             patch("pilot.text_controls.dense_matrix") as dense:
            scores({}, "query", "parent", True)
        self.assertEqual(dense.call_args.args[2:5], ("mpnet", "max", "u256"))


if __name__ == "__main__":
    unittest.main()
