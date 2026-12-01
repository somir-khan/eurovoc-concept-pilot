"""Synthetic integration: exercise R -> A -> B -> C, not scientific results."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from pilot.data import finalize_queries, text_hash
from pilot.graph import build, normalize
from pilot.io import digest, npz, protocol_digest, root, save, sha, write_rows, read
from pilot.stages import stage_r, stage_a, stage_b, finalize_r, dense_matrix
from pilot.embeddings import input_audit
from pilot.representations import AMENDED_PRIMARY
from pilot.support import prepare_cohort
from pilot.experiment_c import fit_calibration, run


class SyntheticPipeline(unittest.TestCase):
    def test_locked_training_and_paired_c(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp, contextlib.redirect_stdout(io.StringIO()):
            cfg = {"source_root": temp, "artifacts": temp, "plan": str(Path(temp) / "plan.md"),
                   "stage_r_primary": dict(AMENDED_PRIMARY),
                   "split_seed": 42, "query_limit": 8, "support_seeds": [17, 29, 43], "null_seed": 12,
                   "bootstrap_seed": 8, "bootstrap_repetitions": 30, "budgets": [100, 200],
                   "blend_weights": [.25, .5], "relations": ["parent", "child", "sibling", "related", "all"],
                   "rrf_constant": 60, "lexical_weights": [.5, 1, 2], "bm25": {"k1": 1.2, "b": .75},
                   "frequent_loss_pp": 1, "direction1_gain_pp": 2, "interaction_c_pp": 2}
            ids = [f"{i:03}" for i in range(250)]
            freq = {i: 20 if int(i) < 200 else 100 for i in ids}
            metadata = {i: {} for i in ids}
            metadata["001"] = {"broader": ["000"]}
            metadata["002"] = {"broader": ["000"]}
            metadata["003"] = {"broader": ["001"]}
            graph = build(metadata)
            save(root(cfg) / "data/graph.json", graph)
            save(root(cfg) / "data/concepts.json", {"ids": ids, "texts": {c: "term" + c for c in ids}, "frequencies": freq})
            save(root(cfg) / "data/manifest.json", {"config_digest": protocol_digest(cfg)})
            models = {k: {"revision": "synthetic", "max_length": 384} for k in ["e5", "mpnet"]}
            save(root(cfg) / "data/models.lock.json", models)
            vocab = {"[UNK]": 0, **{"term" + c: i + 1 for i, c in enumerate(ids)}}
            tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
            tok.pre_tokenizer = Whitespace()
            tok.save(str(root(cfg) / "data/source_tokenizer.json"))
            docs = []
            for i in range(8):
                gold = ["000", "002", "200"] if i < 4 else ["001", "003", "201"]
                text = " ".join("term" + c for c in gold)
                docs.append({"id": f"d{i}", "text": text, "text_sha256": text_hash(text), "gold": gold, "content_tokens": 3})
            fit = [{**d, "id": f"fit{i}"} for i in range(24) for d in [docs[i % 8]]]
            for pop in ["query", "dev"]:
                write_rows(root(cfg) / f"data/{pop}.jsonl.gz", docs)
            write_rows(root(cfg) / "data/fit.jsonl.gz", fit)
            save(root(cfg) / "data/fit_index.json", {c: [d["id"] for d in fit if c in d["gold"]] for c in ids})
            rng = np.random.default_rng(19)
            for encoder in models:
                cv = normalize(rng.normal(size=(250, 12)))
                npz(root(cfg) / f"embeddings/{encoder}/concepts.npz", vectors=cv, ids=np.asarray(ids),
                    texts_digest=np.asarray(digest({c: "term" + c for c in ids})), model_digest=np.asarray(digest(models[encoder])))
                for d in docs + fit:
                    v = normalize(rng.normal(size=(3, 12)))
                    if d in docs:
                        npz(root(cfg) / f"embeddings/{encoder}/u64/{d['id']}.npz", vectors=v,
                            text_sha256=np.asarray(d["text_sha256"]), model_digest=np.asarray(digest(models[encoder])))
                    # No u64 fit cache: a support-prototype fallback must fail.
                    for kind in (["u256", "prefix"] if d in docs else ["u256"]):
                        value = v[:1] if kind == "prefix" else normalize(rng.normal(size=(2, 12)))
                        path = root(cfg) / f"embeddings/{encoder}/{kind}/{d['id']}.npz"
                        npz(path, vectors=value, text_sha256=np.asarray(d["text_sha256"]),
                            model_digest=np.asarray(digest(models[encoder])))
                        if kind == "prefix":
                            save(path.with_suffix(".audit.json"), input_audit([5], 384, True))
            finalize_queries(cfg, "synthetic fixture")
            stage_r(cfg, "query")
            self.assertFalse((root(cfg) / "selections/r.json").exists())
            with self.assertRaises(FileNotFoundError):
                stage_a(cfg, "query")
            finalize_r(cfg, "Synthetic fixture: reviewed all four training sensitivities")
            self.assertEqual(read(root(cfg) / "selections/r.json")["primary"], AMENDED_PRIMARY)
            self.assertFalse(np.allclose(dense_matrix(cfg, "query", "mpnet", "max", "u64"),
                                         dense_matrix(cfg, "query", "mpnet", "max", "u256")))
            chosen = stage_a(cfg, "query")
            self.assertIsNotNone(chosen["selected"])
            stage_r(cfg, "dev")
            stage_a(cfg, "dev")
            stage_b(cfg, "dev")
            cost = prepare_cohort(cfg, 1, "synthetic fixture only")
            self.assertEqual(cost["training_precision"]["status"], "training_proxy_computed")
            cal = fit_calibration(cfg)
            self.assertGreater(cal["slope"], 0)
            result = run(cfg, "dev")
            self.assertIn("real_minus_null", result)
            self.assertIn("concept_ci_pp", result["real"])
            self.assertIn("uncalibrated_sensitivity", result)
            self.assertIn("secondary_comparative_criterion", result)
            self.assertTrue((root(cfg) / "C_DEV_STARTED.json").exists())
            marker_before = read(root(cfg) / "C_DEV_STARTED.json")
            calibration_path = root(cfg) / "selections/calibration.json"
            modified_calibration = read(calibration_path)
            modified_calibration["slope"] += 1
            save(calibration_path, modified_calibration)
            with self.assertRaisesRegex(ValueError, "C dev identity changed"):
                run(cfg, "dev")
            self.assertEqual(read(root(cfg) / "C_DEV_STARTED.json"), marker_before)
            self.assertTrue((root(cfg) / "reports/b_case_cells.json").exists())
            self.assertTrue((root(cfg) / "reports/a_dev_secondary_comparisons.json").exists())
            comparisons = read(root(cfg) / "reports/a_dev_secondary_comparisons.json")
            self.assertIn("mpnet.max", {r["comparator"] for r in comparisons})
            import csv
            with (root(cfg) / "reports/r_dev.csv").open() as f:
                arms = {r["arm"] for r in csv.DictReader(f)}
            self.assertEqual(arms, {"e5.max", "e5.centroid", "mpnet.max", "mpnet.centroid", "mpnet.u256.max"})
            b_report = read(root(cfg) / "reports/b_dev_interaction.json")
            self.assertIn("zero_shot", b_report["frequency_strata"])
            with self.assertRaisesRegex(ValueError, "development"):
                stage_r(cfg, "query", sensitivities=False)


if __name__ == "__main__":
    unittest.main()
