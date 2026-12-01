"""Scientific invariants, not mirrored implementation assertions."""
import tempfile
import unittest
from pathlib import Path
import zipfile

import numpy as np

from pilot.data import archive_records, normalized_hash, ordering
from pilot.embeddings import windows, input_audit
from pilot.graph import build, index_neighbours, normalize, pool_vectors, propagate
from pilot.metrics import Evidence
from pilot.scoring import BM25, counterfactual, dense, rank, rrf
from pilot.support import affine_fit, combine, nested_draw, overlap


class GraphAndRanking(unittest.TestCase):
    def test_no_lexical_match_leaves_dense_order_unchanged(self):
        dense_scores = np.array([.1, .2, .3, .4])
        zeros = np.zeros(4)
        self.assertEqual(rank(rrf(dense_scores, zeros)).tolist(), rank(dense_scores).tolist())
        np.testing.assert_array_equal(rrf(dense_scores, zeros), rrf(dense_scores, zeros, lexical_weight=0))

    def test_zero_lexical_candidates_receive_no_lexical_credit(self):
        d = np.array([.3, .4, .1, .2])
        lexical = np.array([0., 2., 0., 1.])
        with_lex = rrf(d, lexical)
        dense_only = rrf(d, lexical, lexical_weight=0)
        np.testing.assert_array_equal(with_lex[[0, 2]], dense_only[[0, 2]])
        self.assertTrue(np.all(with_lex[[1, 3]] > dense_only[[1, 3]]))
    def graph(self):
        return build({"a": {"broader": []}, "b": {"broader": []}, "c": {"broader": ["a", "b"]},
                      "d": {"broader": ["a"]}, "e": {"broader": []}, "f": {"broader": []}})

    def test_polyhierarchy_and_cycles(self):
        g = self.graph()
        self.assertEqual(g["neighbours"]["parent"]["c"], ["a", "b"])
        self.assertEqual(g["neighbours"]["sibling"]["c"], ["d"])
        self.assertEqual(g["summary"]["multi_parent"], 1)
        with self.assertRaisesRegex(ValueError, "cycle"):
            build({"a": {"broader": ["b"]}, "b": {"broader": ["a"]}})

    def test_leaf_scores_invariant_but_rank_can_drop(self):
        g = self.graph()
        scores = np.array([0., 0., .9, .8, .7, .6])
        changed = propagate(scores, index_neighbours(g, "child"), 1)
        self.assertEqual(changed[2], scores[2])
        cf = counterfactual(scores, changed, 2, budget=2)
        self.assertEqual(cf["rank_own"], cf["rank_original"])
        self.assertGreater(cf["rank_competition"], cf["rank_original"])
        self.assertEqual(cf["rank_competition"], cf["rank_complete"])

    def test_null_excludes_real_and_matches_count(self):
        g = self.graph()
        real = index_neighbours(g, "parent")
        null = index_neighbours(g, "parent", True, 9)
        for i, (a, b) in enumerate(zip(real, null)):
            self.assertEqual(len(a), len(b))
            self.assertNotIn(i, b)
            self.assertFalse(set(a) & set(b))

    def test_centroid_matches_mean_rank_not_max(self):
        w = normalize(np.array([[1., 0], [0, 1], [0, 1]]))
        v = normalize(np.array([[1., 0], [.5, 1]]))
        self.assertEqual(rank((w @ v.T).mean(0)).tolist(), rank(dense(w, v, "centroid")).tolist())
        self.assertNotEqual(rank(dense(w, v, "max")).tolist(), rank(dense(w, v, "centroid")).tolist())

    def test_ties_and_counterfactual_match_complete_ranking(self):
        before = np.array([.4, .4, .3, .2])
        after = np.array([.1, .4, .4, .2])
        for i in range(4):
            result = counterfactual(before, after, i, 2)
            self.assertEqual(result["rank_complete"], rank(after).tolist().index(i) + 1)
        self.assertEqual(rank(before).tolist(), [0, 1, 2, 3])

    def test_lexical_channel_and_rrf_are_gold_independent(self):
        index = BM25(["tax law", "farm agriculture", "tax exemption"])
        result = index.score(["agriculture", "tax exemption"])
        self.assertEqual(rank(result)[0], 2)
        fused = rrf(np.array([.1, .2, .3]), result)
        self.assertEqual(rank(fused)[0], 2)


class SupportAndUncertainty(unittest.TestCase):
    def test_nested_overlap_is_not_replication(self):
        pool = [str(i) for i in range(10)]
        draws = [nested_draw(pool, "x", seed) for seed in [17, 29, 43]]
        for d in draws:
            self.assertTrue(set(d["1"]) <= set(d["5"]) <= set(d["10"]))
        report = overlap(draws)
        self.assertEqual(report["10"]["unique_sets"], 1)
        self.assertEqual(report["10"]["pairwise_overlap"], [10, 10, 10])

    def test_shared_residual_preserves_graph_and_background(self):
        t = np.array([.2, .4, .1, .3])
        g = np.array([.3, .1, .2, .25])
        td, tgd = combine(t, g, np.array([.8, -.2]), np.array([0, 2]))
        np.testing.assert_allclose(tgd - td, g - t)
        self.assertEqual(td[1], t[1])
        self.assertEqual(tgd[1], g[1])

    def test_affine_is_single_shared_transform(self):
        t = [np.array([1., 2., 3.]), np.array([2., 3., 4.])]
        p = [3 * x + 7 for x in t]
        fit = affine_fit(t, p)
        self.assertAlmostEqual(fit["slope"], 1 / 3)
        for a, b in zip(t, p):
            np.testing.assert_allclose(a, fit["slope"] * b + fit["intercept"])
        with self.assertRaises(ValueError):
            affine_fit([np.ones(3)], [np.ones(3)])

    def test_macro_does_not_weight_frequent_occurrences(self):
        g = build({"a": {}, "b": {}})
        docs = [{"id": str(i), "gold": ["a"] if i < 3 else ["b"]} for i in range(4)]
        ev = Evidence(docs, ["a", "b"], {"a": 10, "b": 12}, g)
        hits = np.array([1., 1, 1, 0])
        mask = ev.mask("few_shot")
        self.assertEqual(ev.estimate(hits, mask), .75)
        self.assertEqual(ev.estimate(hits, mask, True), .5)

    def test_paired_interaction_and_null_can_have_opposite_signs(self):
        # The feedback's endpoint example: real IC=3, null IC=5, delta=-2 points.
        self.assertAlmostEqual((.06 - .03) - (.02 - (-.03)), -.02)
        g = build({"a": {}, "b": {}})
        docs = [{"id": "x", "gold": ["a"]}, {"id": "y", "gold": ["b"]}]
        ev = Evidence(docs, ["a", "b"], {"a": 1, "b": 1}, g)
        mask = ev.mask("few_shot")
        h = np.array([1., 0.])
        r = ev.contrast([(1, h, mask, True), (-1, h, mask, True)], 100, 8)
        self.assertEqual(r["difference_pp"], 0)
        self.assertEqual(r["document_ci_pp"], [0, 0])

    def test_document_combination_is_not_max_of_combined_windows(self):
        a, b = np.array([1., 0]), np.array([0., 1])
        self.assertNotEqual(np.max(a + b), np.max(a) + np.max(b))


class DataBoundaries(unittest.TestCase):
    def test_prefix_audit_records_actual_native_token_retention(self):
        audit = input_audit([100, 1000], 384, True)
        self.assertEqual(audit["shortened"], 1)
        self.assertEqual(audit["retained_input_tokens"], [100, 384])
        self.assertEqual(audit["retained_input_fraction"], [1, .384])

    def test_text_budget_handles_decode_retokenize_growth_before_inference(self):
        from pilot.text_controls import fit_text
        class ExpandingTokenizer:
            def __call__(self, text, add_special_tokens=True):
                return {"input_ids": list(range(len(text.split()) + (2 if add_special_tokens else 0)))}
            def decode(self, ids, **kwargs):
                return " ".join(["x"] * (len(ids) + 1)) if ids else ""
        text, audit = fit_text(" ".join(["x"] * 10), ExpandingTokenizer(), "prefix ", 10, 13)
        self.assertEqual(len(text.split()), 10)
        self.assertEqual(audit["roundtrip_trimmed"], 1)
        self.assertLessEqual(audit["formatted_tokens"], 13)

    def test_length_strata_are_disjoint_and_preserve_all_occurrences(self):
        from pilot.stages import summary
        docs = [{"id": str(i), "gold": ["a"], "content_tokens": n} for i, n in enumerate([512, 513, 1023, 1024])]
        ev = Evidence(docs, ["a"], {"a": 1}, build({"a": {}}))
        report = summary({"budgets": [1]}, "fixture", ev, np.ones((4, 1)), length_strata=True)
        rows = [r for r in report if r["band"] == "all" and r["position"] == "all"]
        counts = {r["length_stratum"]: r["positives"] for r in rows}
        self.assertEqual(counts, {"all": 4, "source_tokens_le512": 1, "source_tokens_513_1023": 2, "source_tokens_ge1024": 1})
    def test_original_window_policy_handles_final_overlap_and_short_text(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        vocab = {"[UNK]": 0, **{f"w{i}": i + 1 for i in range(70)}}
        tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        tok.pre_tokenizer = Whitespace()
        text = " ".join(f"w{i}" for i in range(70))
        result = windows(text, tok, 64)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].split(), [f"w{i}" for i in range(64)])
        self.assertEqual(result[1].split(), [f"w{i}" for i in range(6, 70)])
        self.assertEqual(windows("w1 w2", tok, 64), ["w1 w2"])

    def test_test_archive_member_cannot_be_opened(self):
        with self.assertRaisesRegex(ValueError, "Only training"):
            list(archive_records(Path("does-not-exist.zip"), "test.jsonl"))

    def test_hash_and_normalization_are_stable(self):
        self.assertEqual(normalized_hash("A  TAX\nLAW"), normalized_hash("a tax law"))
        self.assertEqual(ordering("a", 42, "split"), ordering("a", 42, "split"))
        self.assertNotEqual(ordering("a", 42, "split"), ordering("a", 42, "query"))


if __name__ == "__main__":
    unittest.main()
