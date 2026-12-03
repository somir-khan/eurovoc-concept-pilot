"""E5 cache provenance, isolated calibration and frozen-comparator robustness."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pilot.graph import normalize
from pilot.io import REPO, digest, npz, read, rows, save, sha
from followup.prepare import prepare as followup_prepare, cost as followup_cost
from followup.stages import select, confirm
from followup.state import analysis
from test_followup import fixture

from e5.cache import audit, encode_missing, populations, document_vector, validate_receipt
from e5.pipeline import prepare, calibrate, cost, replication, validate_e5
from e5.state import settings


def e5_fixture(top):
    old = fixture(top)
    old['primary_comparator'] = 'shrinkage'
    src = Path(old['pilot_root'])
    # Both cohort labels must have training positives AND nongold query pairs.
    from pilot.io import write_rows
    query=list(rows(src/'data/query.jsonl.gz'))
    query[0]['gold']=['000']; query[1]['gold']=['240']
    pool=list(rows(src/'data/query_pool.jsonl.gz'))
    write_rows(src/'data/query.jsonl.gz',query)
    write_rows(src/'data/query_pool.jsonl.gz',query+pool[2:])
    save(src/'data/query_finalization.json',{'query_sha256':sha(src/'data/query.jsonl.gz')})
    recipe = read(REPO / 'e5.json')['e5_recipe']
    models = read(src / 'data/models.lock.json')
    models['e5'] = recipe
    save(src / 'data/models.lock.json', models)
    data = read(src / 'data/concepts.json')
    rng = np.random.default_rng(9)
    npz(src / 'embeddings/e5/concepts.npz', vectors=normalize(rng.normal(size=(250, 768))).astype(np.float32),
        ids=np.asarray(data['ids']), texts_digest=np.asarray(digest(data['texts'])),
        model_digest=np.asarray(digest(recipe)))
    for name in ('query', 'fit', 'query_pool'):
        for d in rows(src / f'data/{name}.jsonl.gz'):
            path = src / f"embeddings/e5/u256/{d['id']}.npz"
            if not path.exists():
                npz(path, vectors=normalize(rng.normal(size=(1,768))).astype(np.float32),
                    text_sha256=np.asarray(d['text_sha256']), model_digest=np.asarray(digest(recipe)))
    followup_prepare(old)
    followup_cost(old)
    select(old)
    confirm(old)
    cfg = {**old, **{k: v for k,v in read(REPO/'e5.json').items()
                    if k in ('encoder','amendment','primary_comparator','e5_recipe')}}
    cfg['followup_root'] = old['artifacts']
    cfg['artifacts'] = str(top / 'e5-results')
    return cfg


class E5Robustness(unittest.TestCase):
    def test_replication_distinguishes_opposite_screen_and_endpoint_uncertainty(self):
        p = {'difference_pp': 1.2, 'document_ci_pp': [.1, 2.3]}
        r = replication(p, [.1,1.8],[-2.,-.1])
        self.assertTrue(r['positive_interaction_replication'])
        self.assertTrue(r['full_endpoint_pattern_replication'])
        self.assertFalse(replication(p,[-.1,1.8],[-2.,-.1])['full_endpoint_pattern_replication'])
        r = replication({'difference_pp': -2., 'document_ci_pp': [-3.,-1.]},[-2.,-1.],[1.,2.])
        self.assertFalse(r['positive_interaction_replication'])
        self.assertTrue(r['supported_opposite_interaction'])

    def test_paths_refuse_completed_followup_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = read(REPO/'e5.json')
            cfg.update(pilot_root=str(Path(tmp)/'pilot'), followup_root=str(Path(tmp)/'completed'))
            cfg['artifacts'] = cfg['followup_root']
            path=Path(tmp)/'settings.json'; save(path,cfg)
            with self.assertRaisesRegex(ValueError,'separate result root'):
                settings(path)

    def test_end_to_end_reuse_new_calibration_fixed_primary_and_preserved_sources(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, contextlib.redirect_stdout(io.StringIO()):
            cfg = e5_fixture(Path(tmp)); src=Path(cfg['pilot_root']); base=Path(cfg['artifacts'])
            completed=Path(cfg['followup_root'])
            before={str(p):sha(p) for folder in (src,completed) for p in folder.rglob('*') if p.is_file()}
            prepare(cfg)
            original_cal=read(base/'inputs/pilot_calibration.json')
            audited=audit(cfg); estimate=cost(cfg)
            self.assertEqual(audited['summary']['query']['compatible'],2)
            self.assertEqual(audited['summary']['fresh']['missing'],0)
            required=populations(cfg)['support']
            self.assertEqual(audited['summary']['support']['documents'],len(required))
            self.assertLess(len(required),24)  # query cohort only; no unrelated support union
            self.assertEqual(estimate['new_encoding_windows'],0)
            with patch('e5.cache.FrozenEncoder',side_effect=AssertionError('must reuse')):
                encoded=encode_missing(cfg)
            self.assertEqual(encoded['newly_encoded'],0)
            self.assertEqual(encoded['reused_external'],1+4+len(required))
            fitted=calibrate(cfg)
            self.assertEqual(fitted['query_ids'],['q0','q1'])
            self.assertEqual(fitted['levels'],[1,5,10])
            self.assertEqual(read(base/'inputs/pilot_calibration.json'),original_cal)
            self.assertNotIn('encoder',original_cal)
            self.assertEqual(fitted['encoder'],'e5')
            self.assertFalse((base/'FRESH_SCORING_STARTED.json').exists())
            import followup.stages as stages
            original_evaluate=stages.evaluate
            def ranking_disagrees(*args):
                result=original_evaluate(*args)
                h=result[-1]
                h['unrelated']['calibrated']['b0500']=np.ones_like(h['unrelated']['zero'])
                h['shrinkage']['calibrated']['b0500']=np.zeros_like(h['shrinkage']['zero'])
                h['shuffled_residuals']['calibrated']['b0500']=np.zeros_like(h['shuffled_residuals']['zero'])
                return result
            with patch('followup.stages.evaluate',side_effect=ranking_disagrees):
                selected=select(cfg)
            self.assertEqual(selected['ranking'][0]['id'],'unrelated')
            self.assertEqual(selected['primary_comparator'],'shrinkage')
            self.assertEqual(selected['shared_weight'],.5)
            analysis(cfg)
            final=confirm(cfg)
            self.assertEqual(final['primary_comparator'],'shrinkage')
            self.assertIn('encoder_robustness',final)
            self.assertFalse(final['encoder_robustness']['independent_document_confirmation'])
            self.assertEqual(set(final['all_controls']),{'shrinkage','unrelated','shuffled_residuals'})
            self.assertEqual(before,{str(p):sha(p) for folder in (src,completed) for p in folder.rglob('*') if p.is_file()})
            # An edited E5 calibration is rejected after the analysis freeze.
            cal=read(base/'calibration.json'); cal['slope']+=.01; save(base/'calibration.json',cal)
            with self.assertRaisesRegex(ValueError,'freeze changed'):
                analysis(cfg)

    def test_incompatible_prefix_cache_is_preserved_and_only_missing_is_encoded(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, contextlib.redirect_stdout(io.StringIO()):
            cfg=e5_fixture(Path(tmp)); src=Path(cfg['pilot_root']); base=Path(cfg['artifacts'])
            prepare(cfg)
            bad=src/'embeddings/e5/u256/q1.npz'
            with np.load(bad,allow_pickle=False) as z:
                value={k:z[k] for k in z.files}
            value['model_digest']=np.asarray(digest({**cfg['e5_recipe'],'prefix':'passage: '}))
            npz(bad,**value); before=sha(bad)
            audited=audit(cfg); cost(cfg)
            self.assertEqual(audited['summary']['query']['missing'],1)
            self.assertEqual(audited['summary']['query']['incompatible_files'],1)
            calls=[]
            class StandIn:
                def __init__(self,*args,**kwargs): self.spec=cfg['e5_recipe']
                def encode(self,texts,shorten=False):
                    calls.append((texts,shorten))
                    v=np.ones((len(texts),768),dtype=np.float32)/np.sqrt(768)
                    return v,{'texts':len(texts),'shortened':0}
            with patch('e5.cache.FrozenEncoder',StandIn):
                result=encode_missing(cfg)
            self.assertEqual(result['newly_encoded'],1)
            self.assertEqual(len(calls),1)
            self.assertFalse(calls[0][1])
            self.assertEqual(before,sha(bad))
            self.assertTrue((base/'embeddings/e5/u256/q1.npz').exists())
            document_vector(cfg,list(rows(base/'data/query.jsonl.gz'))[1])
            local=base/'embeddings/e5/u256/q1.npz'
            with np.load(local,allow_pickle=False) as z:
                changed={k:z[k] for k in z.files}
            changed['vectors']=changed['vectors'].copy()
            changed['vectors'][0,0]+=.01
            npz(local,**changed)
            with self.assertRaisesRegex(ValueError,'bytes changed'):
                validate_receipt(cfg)
            with self.assertRaisesRegex(ValueError,'vector changed'):
                document_vector(cfg,list(rows(base/'data/query.jsonl.gz'))[1])

    def test_prefix_change_is_rejected_before_encoding(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, contextlib.redirect_stdout(io.StringIO()):
            cfg=e5_fixture(Path(tmp)); prepare(cfg)
            changed={**cfg,'e5_recipe':{**cfg['e5_recipe'],'prefix':'passage: '}}
            with self.assertRaisesRegex(ValueError,'protocol changed|prefix/pooling'):
                validate_e5(changed,require_calibration=False)


if __name__=='__main__':
    unittest.main()
