"""Scientific controls, freezes, and read-only end-to-end follow-up boundaries."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from pilot.data import text_hash
from pilot.graph import build, normalize
from pilot.io import REPO, digest, npz, protocol_digest, read, rows, save, sha, write_rows
from pilot.scoring import rrf
from pilot.support import nested_draw, overlap
from followup.assets import matrix
from followup.controls import COMPARATORS, FAMILIES, residual_permutation, shrinkage
from followup.evaluate import paired, verify_zero_weight
from followup.prepare import prepare, cost
from followup.stages import select, confirm, endpoint_interpretation
from followup.state import analysis, runtime


def fixture(top):
    cfg = read(REPO / 'followup.json')
    src, dst = top / 'source_pilot', top / 'followup'
    cfg.update(pilot_root=str(src), artifacts=str(dst), expected_candidates=250,
               expected_selection_documents=2, expected_fresh_documents=2,
               expected_per_band=1, bootstrap_repetitions=30)
    ids = [f'{i:03}' for i in range(250)]
    texts = {c: 'term'+c for c in ids}
    freq = {c: 30 if int(c)<200 else 100 for c in ids}
    graph = build({c: {'related': [ids[(i+1)%250]]} for i,c in enumerate(ids)})
    save(src / 'data/concepts.json', {'ids': ids, 'texts': texts, 'frequencies': freq})
    save(src / 'data/graph.json', graph)
    save(src / 'data/manifest.json', {'config_digest': protocol_digest(runtime(cfg)), 'test_opened': False})
    vocab = {'[UNK]': 0, **{'term'+c: i+1 for i,c in enumerate(ids)}}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token='[UNK]'))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(src / 'data/source_tokenizer.json'))
    models = {'mpnet': {'revision': 'synthetic', 'max_length': 384}}
    save(src / 'data/models.lock.json', models)
    def doc(identifier):
        text = 'term000 term240 ' + identifier
        return {'id': identifier, 'text': text, 'text_sha256': text_hash(text),
                'gold': ['000', '240'], 'content_tokens': 3}
    query, fresh = [doc(f'q{i}') for i in range(2)], [doc(f'f{i}') for i in range(2)]
    fits = [doc(f's{i}') for i in range(24)]
    for name, documents in [('query', query), ('query_pool', query+fresh), ('fit', fits), ('support', fits)]:
        write_rows(src / f'data/{name}.jsonl.gz', documents)
    save(src / 'data/query_finalization.json', {'query_sha256': sha(src / 'data/query.jsonl.gz')})
    primary = runtime(cfg)['stage_r_primary']
    save(src / 'selections/r.json', {'primary': primary, 'query_ids': [d['id'] for d in query]})
    save(src / 'selections/a.json', {'selected': {'family': 'score', 'relation': 'all', 'weight': .25}, 'lexical_weight': .5})
    save(src / 'selections/cohort.json', {'groups': {'query': {'few_shot': ['000'], 'frequent': ['240']}},
                                        'cohorts': {'query': ['000', '240']}})
    save(src / 'selections/calibration.json', {'slope': .8, 'intercept': -.2, 'levels': [1,5,10],
          'equal_level_weight': True, 'population': 'training_pseudo_queries',
          'fit_support_source': 'training_fit_partition_only', 'query_ids': [d['id'] for d in query]})
    draws = {c: {str(seed): nested_draw([d['id'] for d in fits], c, seed) for seed in cfg['support_seeds']}
             for c in ('000', '240')}
    save(src / 'supports/draws.json', draws)
    save(src / 'supports/overlap.json', {c: {'fit_pool': 24, 'overlap': overlap(list(draws[c].values()))} for c in draws})
    for name in ('r', 'a', 'cohort', 'calibration'):
        path = src / f'selections/{name}.json'
        value = read(path); value['config_digest'] = protocol_digest(runtime(cfg)); save(path, value)
    rng = np.random.default_rng(81)
    vectors = normalize(rng.normal(size=(250, 8)))
    npz(src / 'embeddings/mpnet/concepts.npz', vectors=vectors, ids=np.asarray(ids),
        texts_digest=np.asarray(digest(texts)), model_digest=np.asarray(digest(models['mpnet'])))
    for d in query+fresh+fits:
        npz(src / f"embeddings/mpnet/u256/{d['id']}.npz", vectors=normalize(rng.normal(size=(2,8))),
            text_sha256=np.asarray(d['text_sha256']), model_digest=np.asarray(digest(models['mpnet'])))
    return cfg


class FollowupControls(unittest.TestCase):
    def test_one_losing_endpoint_is_not_conflated_with_uncertainty_at_both(self):
        self.assertIn('loses at one endpoint', endpoint_interpretation([-2.,-.5],[-.2,.8]))
        self.assertIn('loses at one endpoint', endpoint_interpretation([-.2,.8],[-2.,-.5]))
        self.assertIn('endpoint reversal', endpoint_interpretation([-2.,-.5],[.2,.8]))

    def test_zero_weight_checks_actual_hits_on_later_documents(self):
        text = np.array([[.2,.3,.4], [.5,.6,.7]])
        arms = {family: [text if family == 'no_graph' else text+.1] for family in FAMILIES}
        ev = SimpleNamespace(n=2, documents=[{'id':'d0','gold':['a']}, {'id':'d1','gold':['a','b']}])
        def correct(scores, i):
            return np.ones(len(ev.documents[i]['gold'])), np.array([0,1,2])
        zero = {family: [np.concatenate([correct(scores[i],i)[0] for i in range(ev.n)])]
                for family,(scores,) in arms.items()}
        def incorrect_hits(scores, i):
            hits, ranks = correct(scores,i)
            if i == 1: hits[0] = 0
            return hits,ranks
        _, _, report = verify_zero_weight(ev,text,arms,np.ones((2,2)),np.array([0,2]),zero,incorrect_hits,17)
        self.assertTrue(report['TD_equals_T_at_zero_weight'])
        self.assertTrue(report['TGD_equals_TG_at_zero_weight'])
        self.assertFalse(report['TD_hits_equal_T_at_zero_weight'])
        self.assertFalse(report['TGD_hits_equal_TG_at_zero_weight'])
        self.assertTrue(all(r['documents_checked']==2 for r in report['per_variant']))
        self.assertTrue(all(r['first_failing_document_ids']==['d1'] for r in report['per_variant']))

    def test_shrinkage_preserves_empty_mask_and_uses_document_mean(self):
        t = np.array([.9, .4, -.1], dtype=np.float32)
        out = shrinkage(t, np.array([True, False, True]))
        self.assertEqual(out[1], t[1])
        np.testing.assert_allclose(out[[0,2]], .75*t[[0,2]]+.25*t.mean())

    def test_permutation_preserves_strata_and_is_seeded_without_gold(self):
        t = np.linspace(1, 0, 720, dtype=np.float32)
        residual = np.arange(720, dtype=np.float32) / 1000
        freq = np.full(720, 20)
        membership = np.ones(720, dtype=bool)
        nonempty = np.ones(720, dtype=bool)
        nonempty[-1] = False
        a, audit = residual_permutation(t, residual, freq, membership, nonempty, 'doc', 101)
        b, _ = residual_permutation(t, residual, freq, membership, nonempty, 'doc', 101)
        np.testing.assert_array_equal(a,b)
        for lo,hi in ((0,200),(200,500),(500,719)):
            np.testing.assert_array_equal(np.sort(a[lo:hi]), np.sort(residual[lo:hi]))
        self.assertEqual(a[-1], residual[-1])
        self.assertEqual(audit['eligible_concepts'],719)
        self.assertFalse(np.array_equal(a,residual))


class FollowupPipeline(unittest.TestCase):
    def test_end_to_end_frozen_primary_all_controls_and_no_pilot_mutation(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, contextlib.redirect_stdout(io.StringIO()):
            cfg = fixture(Path(tmp)); src=Path(cfg['pilot_root']); dst=Path(cfg['artifacts'])
            before={str(p.relative_to(src)):sha(p) for p in src.rglob('*') if p.is_file()}
            prepare(cfg); estimate=cost(cfg)
            self.assertEqual(estimate['existing_embedding_documents'],2)
            from followup.cli import encode_fresh
            with patch('pilot.embeddings.FrozenEncoder', side_effect=AssertionError('must reuse existing vectors')):
                self.assertEqual(encode_fresh(cfg)['reused_pilot'],2)
            self.assertFalse((dst/'FRESH_SCORING_STARTED.json').exists())
            with self.assertRaises(FileNotFoundError): confirm(cfg)
            chosen=select(cfg)
            self.assertIn(chosen['primary_comparator'],COMPARATORS)
            self.assertNotEqual(chosen['primary_comparator'],'no_graph')
            self.assertIn('post-selection',chosen['selection_gap']['interpretation'])
            self.assertEqual(len(chosen['weight_grid_scores']['real']),4)
            self.assertTrue(analysis(cfg)['primary_comparator_fixed_before_fresh_scoring'])
            proof=read(dst/'reports/query_identity_checks.json')
            self.assertEqual(proof['verification_support_seed'],cfg['support_seeds'][0])
            self.assertEqual(proof['variants_checked'],9)
            self.assertTrue(proof['comparative_interaction_zero_at_zero_weight'])
            self.assertTrue(all(r['documents_checked']==2 for r in proof['per_variant']))
            self.assertTrue(all(not any(r['mismatch_documents'].values()) for r in proof['per_variant']))
            result=confirm(cfg)
            self.assertEqual(result['primary_comparator'],chosen['primary_comparator'])
            self.assertEqual(set(result['all_controls']),set(COMPARATORS))
            self.assertEqual(sum(v['primary'] for v in result['all_controls'].values()),1)
            self.assertTrue(result['all_controls_equal_reporting_prominence'])
            self.assertEqual(confirm(cfg),result)
            self.assertEqual(before,{str(p.relative_to(src)):sha(p) for p in src.rglob('*') if p.is_file()})
            with self.assertRaisesRegex(ValueError,'fresh scoring'): select(cfg)
            modified=read(dst/'selection.json'); modified['primary_comparator']='no_graph'; save(dst/'selection.json',modified)
            with self.assertRaisesRegex(ValueError,'freeze changed'): confirm(cfg)

    def test_population_refuses_normalized_overlap_before_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=fixture(Path(tmp)); src=Path(cfg['pilot_root'])
            source=list(rows(src/'data/query_pool.jsonl.gz'))
            fit=list(rows(src/'data/fit.jsonl.gz'))
            fit[0]['text']='  '+source[-1]['text'].upper()+'\n'
            write_rows(src/'data/fit.jsonl.gz',fit)
            with self.assertRaisesRegex(ValueError,'Population overlap'): prepare(cfg)
            self.assertFalse((Path(cfg['artifacts'])/'population.json').exists())

    def test_later_document_score_failure_is_recorded_and_prevents_freeze(self):
        import followup.evaluate as evaluation
        original_combine=evaluation.combine
        for side in ('TD','TGD'):
            with self.subTest(side=side), tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, \
                 contextlib.redirect_stdout(io.StringIO()):
                cfg=fixture(Path(tmp)); prepare(cfg); cost(cfg)
                calls=[0]
                def broken(text, graph, prototype, columns, weight=.5):
                    td,tgd=original_combine(text,graph,prototype,columns,weight)
                    if weight == 0:
                        i=calls[0]%2; calls[0]+=1
                        if i == 1:
                            if side == 'TD': td=td.copy(); td[-1]+=1e-3
                            else: tgd=tgd.copy(); tgd[-1]+=1e-3
                    return td,tgd
                with patch('followup.evaluate.combine',side_effect=broken):
                    with self.assertRaisesRegex(AssertionError,'identity verification failed'): select(cfg)
                dst=Path(cfg['artifacts'])
                proof=read(dst/'reports/query_identity_checks.json')
                key='TD_equals_T_at_zero_weight' if side=='TD' else 'TGD_equals_TG_at_zero_weight'
                self.assertFalse(proof[key])
                self.assertEqual(calls[0],2*proof['variants_checked'])
                self.assertTrue(all(r['first_failing_document_ids']==['q1'] for r in proof['per_variant']))
                self.assertFalse((dst/'analysis.json').exists())
                self.assertFalse((dst/'selection.json').exists())

    def test_weight_zero_graph_identity_is_not_text_only(self):
        from pilot.support import combine
        text=np.array([.1,.2,.3]); graph=np.array([.5,.1,-.1]); prototype=np.array([.8,.4])
        td,tgd=combine(text,graph,prototype,np.array([0,2]),0)
        np.testing.assert_array_equal(td,text)
        np.testing.assert_array_equal(tgd,graph)
        self.assertFalse(np.array_equal(tgd,text))

    def test_source_support_leakage_and_cross_protocol_selection_are_rejected(self):
        for mutation in ('support', 'protocol'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                cfg=fixture(Path(tmp)); source=Path(cfg['pilot_root'])
                if mutation == 'protocol':
                    path=source/'selections/a.json'; value=read(path); value['config_digest']='other'; save(path,value)
                else:
                    from pilot.io import rows
                    support=list(rows(source/'data/support.jsonl.gz'))
                    support.append(list(rows(source/'data/query.jsonl.gz'))[0])
                    write_rows(source/'data/support.jsonl.gz',support)
                with self.assertRaisesRegex(ValueError,'another pilot protocol|fit partition'):
                    prepare(cfg)

    def test_changed_source_calibration_cannot_bind_or_confirm(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=fixture(Path(tmp)); prepare(cfg)
            path=Path(cfg['pilot_root'])/'selections/calibration.json'
            cal=read(path); cal['slope']+=1; save(path,cal)
            from followup.state import binding
            with self.assertRaisesRegex(ValueError,'pilot input changed'): binding(cfg)

    def test_exact_authenticated_pilot_matrix_import_is_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=fixture(Path(tmp)); prepare(cfg)
            from followup.assets import docs
            documents=docs(cfg,'query'); recipe={'fixture':'exact recipe'}
            source=Path(cfg['pilot_root'])/'scores/query.fixture.npy'; source.parent.mkdir()
            np.save(source,np.ones((2,3),dtype=np.float32))
            expected=digest({'recipe':recipe,'implementation':{p.name:sha(p) for p in sorted((REPO/'pilot').glob('*.py'))},
                             'documents':[(d['id'],d['text_sha256']) for d in documents],'columns':3})
            save(source.with_suffix('.json'),{'identity':expected})
            out=matrix(cfg,'import_fixture',documents,3,lambda *_:self.fail('must reuse exact scores'),recipe,
                       pilot_key='query.fixture',pilot_recipe=recipe)
            self.assertFalse(out.flags.writeable)
            self.assertFalse((Path(cfg['artifacts'])/'scores/import_fixture.npy').exists())
            del out  # Release the read-only mmap before mutating this synthetic file on Windows.
            np.save(source,np.zeros((2,3),dtype=np.float32))
            with self.assertRaisesRegex(ValueError,'bytes changed'):
                matrix(cfg,'import_fixture',documents,3,lambda *_:None,recipe)


if __name__=='__main__':
    unittest.main()
