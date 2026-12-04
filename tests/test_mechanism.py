"""Matched-weight algebra, read-only frozen inputs, pairing and stage boundaries."""
import contextlib
from fractions import Fraction
import io
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pilot.io import REPO, digest, npz, read, rows, save, sha
from pilot.scoring import rrf, rank
from pilot.metrics import Evidence
from followup.stages import select, confirm
from e5.pipeline import prepare as e5_prepare, calibrate, cost
from e5.cache import audit, encode_missing
from test_e5 import e5_fixture
from mechanism.analysis import (Ranker, add_mask, algebra_audit, combine, comparison_audit,
    mask_audit, run, uniform, validated_report, verify_original, contrast_effects, paired_reports)
from mechanism.source import prepare, git_sha, hit_key
from mechanism.state import manifest, validate_paths


def legacy_mpnet(root):
    """Exercise the actual 60b7e13 score/hit identity format, which lacks cal in hit keys."""
    commit='60b7e1312cf87cb8a577938342bfc99fc0701963'
    import subprocess
    tree=subprocess.check_output(['git','-C',str(REPO),'ls-tree','-r','--name-only',commit],text=True).splitlines()
    paths={n for n in tree if n.endswith('.py') and n.split('/')[0] in ('pilot','followup')}
    paths.add('config.json')
    locked={n:git_sha(commit,n) for n in paths}
    documents={p:list(rows(root/f'data/{p}.jsonl.gz')) for p in ('query','fresh')}
    for meta_path in (root/'scores').glob('*.json'):
        meta=read(meta_path)
        if 'recipe' not in meta: continue
        p=meta_path.name.split('.')[0]
        matrix=np.load(meta_path.with_suffix('.npy'),mmap_mode='r',allow_pickle=False)
        meta['identity']=digest({'recipe':meta['recipe'],'implementation':locked,
                                'documents':[(d['id'],d['text_sha256']) for d in documents[p]],'columns':matrix.shape[1]})
        del matrix
        save(meta_path,meta)
    inputs={'population':sha(root/'population.json'),'binding':sha(root/'pilot_binding.json')}
    for p,docs in documents.items():
        for path in (root/f'hits/{p}').glob('*.npz'):
            with np.load(path,allow_pickle=False) as z:
                if 'identity' not in z.files: continue
                values={k:z[k] for k in z.files}
            values['identity']=np.asarray(digest({'implementation':locked,'inputs':inputs,'key':path.stem,
                                                  'documents':[(d['id'],d['text_sha256']) for d in docs]}))
            npz(path,**values)
    a=read(root/'analysis.json'); a['code_commit']=commit; a['identity']['implementation']=locked
    a['identity']['amendment_sha256']=git_sha(commit,'design/FOLLOWUP_AMENDMENT.md')
    save(root/'analysis.json',a)
    started=read(root/'FRESH_SCORING_STARTED.json')
    started.update(analysis_sha256=sha(root/'analysis.json'),identity=a['identity'])
    save(root/'FRESH_SCORING_STARTED.json',started)


def fixtures(top):
    e=e5_fixture(top)
    legacy_mpnet(Path(e['followup_root']))
    e5_prepare(e); audit(e); cost(e); encode_missing(e); calibrate(e); select(e); confirm(e)
    cfg=read(REPO/'mechanism.json')
    cfg.update(pilot_root=e['pilot_root'], sources={'mpnet':e['followup_root'],'e5':e['artifacts']},
               artifacts=str(top/'mechanism'),expected_candidates=250,expected_query_documents=2,
               expected_evaluation_documents=2,expected_per_band=1,expected_tuned_weight=None,
               bootstrap_repetitions=20,implementation_folders={'mpnet':['pilot','followup'],
                                                               'e5':['pilot','followup','e5']},
               hit_calibration_identity={'mpnet':False,'e5':True})
    cfg['expected_commits']={enc:read(Path(p)/'analysis.json')['code_commit'] for enc,p in cfg['sources'].items()}
    return cfg


def snapshot(roots):
    return {str(p):sha(p) for r in roots for p in Path(r).rglob('*') if p.is_file()}


class MechanismAlgebra(unittest.TestCase):
    def test_direct_deficits_closure_and_paired_intervals(self):
        cfg={'support_seeds':[17,29,43],'bootstrap_seed':20261201,'bootstrap_repetitions':120}
        rng=np.random.default_rng(73)
        binary=lambda:rng.integers(0,2,6).astype(np.float64)
        originals={}
        for family in ('no_graph','real','shrinkage'):
            originals[hit_key(family)]={'hits':binary()}
            for seed in cfg['support_seeds']:
                for beta in (.5,.75): originals[hit_key(family,seed,beta)]={'hits':binary()}
        draws={s:{f'{f}.{w}':binary() for f in ('no_graph','real','uniform') for w in ('two_thirds','one')}
               for s in cfg['support_seeds']}
        effects,_,checks=contrast_effects(cfg,originals,draws)
        for old,beta,weight in (('half',.5,'two_thirds'),('three_quarters',.75,'one')):
            g=np.mean([originals[hit_key('real',s,beta)]['hits'] for s in cfg['support_seeds']],axis=0)
            shrink=np.mean([originals[hit_key('shrinkage',s,beta)]['hits'] for s in cfg['support_seeds']],axis=0)
            matched_g=np.mean([draws[s]['real.'+weight] for s in cfg['support_seeds']],axis=0)
            np.testing.assert_allclose(effects[old+'.D.original_real_minus_original_shrinkage'],g-shrink,atol=1e-15)
            np.testing.assert_allclose(effects[old+'.D.matched_real_minus_original_shrinkage'],matched_g-shrink,atol=1e-15)
            self.assertLessEqual(max(checks[old].values()),1e-12)
        docs=[{'id':str(i),'gold':['a','b']} for i in range(3)]
        ev=Evidence(docs,['a','b'],{'a':12,'b':100},{'nodes':{'a':{'leaf':True},'b':{'leaf':False}}})
        reported=paired_reports(cfg,ev,effects,['a','b'])
        for band in ('few_shot','frequent'):
            for old,beta,weight in (('half',.5,'two_thirds'),('three_quarters',.75,'one')):
                matched_g=np.mean([draws[s]['real.'+weight] for s in cfg['support_seeds']],axis=0)
                shrink=np.mean([originals[hit_key('shrinkage',s,beta)]['hits'] for s in cfg['support_seeds']],axis=0)
                expected=ev.contrast([(1,matched_g,ev.mask(band),True),(-1,shrink,ev.mask(band),True)],120,20261201)
                direct=reported[band][old+'.D.matched_real_minus_original_shrinkage']
                self.assertAlmostEqual(direct['difference_pp'],expected['difference_pp'])
                np.testing.assert_allclose(direct['document_ci_pp'],expected['document_ci_pp'],atol=1e-12,rtol=0)
                for kind in ('C1','C2'):
                    interaction=reported[band][old+'.'+kind+'.descriptive_interaction']
                    self.assertIn('decreases',interaction['positive_means'])
                    self.assertIn('increases',interaction['negative_means'])
                self.assertIn('G_beta',reported[band][old+'.C1.descriptive_interaction']['definition'])
                self.assertIn('G_gamma',reported[band][old+'.C2.descriptive_interaction']['definition'])

    def test_uniform_identity_background_cohort_and_exact_weights(self):
        rng=np.random.default_rng(18)
        t=rng.normal(size=250).astype(np.float32)
        p=rng.normal(size=37).astype(np.float32)
        cols=np.arange(0,111,3)
        lex=np.maximum(0,rng.normal(size=250)).astype(np.float32)
        rk=Ranker(lex)
        for beta,gamma in ((.5,Fraction(2,3)),(.75,Fraction(1,1))):
            m=combine(t,t,p,cols,gamma)
            u=combine(t,uniform(t),p,cols,beta)
            np.testing.assert_allclose(u,.75*m+.25*np.mean(t),atol=1e-6,rtol=0)
            np.testing.assert_array_equal(m[np.setdiff1d(np.arange(250),cols)],t[np.setdiff1d(np.arange(250),cols)])
            np.testing.assert_array_equal(rk.top(m)[0],rank(rrf(m,lex,.5,60))[:200])
        np.testing.assert_allclose(combine(t,t,p,cols,1)[cols],p,atol=2e-7)

    def test_beta_one_real_retains_negative_own_text_residual(self):
        t=np.array([.3,.4,.5],dtype=np.float32)
        neighbour=np.array([.2,.6,.8],dtype=np.float32)
        g=.75*t+.25*neighbour
        p=np.array([.7,.8],dtype=np.float32)
        cols=np.array([0,2])
        real=combine(t,g,p,cols,1)
        np.testing.assert_allclose(real[cols],p+.25*(neighbour[cols]-t[cols]),atol=1e-7)
        self.assertEqual(real[1],g[1])

    def test_mask_audit_counts_displaced_connected_gold(self):
        empty=np.array([False,False,True])
        a=mask_audit()
        add_mask(a,np.array([.5,.4,.7]),np.array([.5,.4,.3]),np.array([2,0]),np.array([0,1]),
                 np.array([1,2]),empty)
        self.assertEqual(a['gold_recovered_empty'],1)
        self.assertEqual(a['gold_lost_nonempty'],1)
        self.assertEqual(a['max_score_change_on_connected'],0)

    def test_rank_discrepancies_are_reported_not_hidden(self):
        a=comparison_audit()
        t=np.array([.2,.2,.1],dtype=np.float32)
        algebra_audit(a,{'id':'d'},t,None,[],0,0,t,uniform(t),np.array([0,1]),np.array([1,0]),
                      np.array([0,1,2]),np.array([1,0,2]),1e-6)
        self.assertEqual(a['fused_order_mismatch_documents'],1)
        self.assertEqual(a['fused_membership_mismatch_documents'],0)
        self.assertEqual(a['tie_documents_among_mismatches'],1)

    def test_original_check_includes_full_candidates_not_only_hits(self):
        original={'k':{'hits':np.ones(1),'candidates':np.array([[0,1]])}}
        with self.assertRaisesRegex(ValueError,'do not reproduce'):
            verify_original('k',np.ones(1),np.array([1,0]),original,0,1,0)

    def test_output_cannot_overlap_either_source(self):
        cfg={'pilot_root':str(REPO.parent/'source_pilot'),'sources':{'mpnet':str(REPO.parent/'completed_m'),
             'e5':str(REPO.parent/'completed_e')},'artifacts':str(REPO.parent/'completed_e'/'new')}
        with self.assertRaisesRegex(ValueError,'separate'):
            validate_paths(cfg)


class MechanismPipeline(unittest.TestCase):
    def test_full_pipeline_reuses_scores_without_inference_and_preserves_all_sources(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, contextlib.redirect_stdout(io.StringIO()):
            cfg=fixtures(Path(tmp)); base=Path(cfg['artifacts'])
            # Represent an unchanged saved score through a read-only import pointer.
            root=Path(cfg['sources']['mpnet']); source=root/'scores/query.text.npy'
            imported=Path(cfg['pilot_root'])/'scores/imported_query_text.npy'
            imported.parent.mkdir(exist_ok=True); shutil.copyfile(source,imported)
            meta=read(source.with_suffix('.json')); meta.update(imported_path=str(imported),sha256=sha(imported))
            save(source.with_suffix('.json'),meta); source.unlink()
            before=snapshot([cfg['pilot_root'],*cfg['sources'].values()])
            with (patch('pilot.embeddings.FrozenEncoder',side_effect=AssertionError('no inference')),
                  patch('pilot.embeddings.document_vectors',side_effect=AssertionError('no embedding reads'))):
                frozen=prepare(cfg)
                self.assertEqual(frozen['sources']['mpnet']['populations']['query']['matrices']['text']['path'],str(imported))
                self.assertFalse((base/'mpnet/evaluation_diagnostics_started.json').exists())
                with self.assertRaises(FileNotFoundError): run(cfg,'mpnet','fresh')
                for encoder in ('mpnet','e5'):
                    result=run(cfg,encoder,'query')
                    self.assertTrue(result['original_baselines_reproduced'])
                    self.assertFalse(result['beta_one_real_is_convex_mixture'])
                    self.assertEqual(result['weights']['half']['matched_fraction'],[2,3])
                    for check in result['decomposition_checks'].values():
                        self.assertLessEqual(max(check.values()),1e-12)
                    self.assertIn('half.C2.same_weight_real_minus_no_graph',result['contrasts']['few_shot'])
                    self.assertIn('half.D.matched_real_minus_original_shrinkage',result['contrasts']['frequent'])
                    self.assertIn('falls',result['sign_conventions']['interactions'])
                    for seed,checks in result['by_support_draw_decomposition_checks'].items():
                        for check in checks.values():
                            self.assertLessEqual(check['maximum_occurrence_original_deficit_three_term_error'],1e-12)
                            self.assertLessEqual(check['maximum_occurrence_deficit_change_error'],1e-12)
                    self.assertEqual(run(cfg,encoder,'query'),result)
                for encoder in ('mpnet','e5'):
                    result=run(cfg,encoder,'fresh')
                    self.assertEqual(validated_report(cfg,encoder,'fresh'),result)
                    self.assertEqual(result['scope'].split(';')[0],'post-result mechanism diagnostics on frozen scores')
                    self.assertTrue((base/encoder/'evaluation_diagnostics_started.json').exists())
            self.assertEqual(before,snapshot([cfg['pilot_root'],*cfg['sources'].values()]))
            self.assertFalse((base/'embeddings').exists())
            self.assertFalse((base/'calibration.json').exists())
            # Tampering with a completed training diagnostic cannot enable another stage.
            path=base/'e5/reports/query.json'; value=read(path); value['scope']='changed'; save(path,value)
            with self.assertRaisesRegex(ValueError,'output changed'):
                run(cfg,'e5','fresh')

    def test_source_changes_and_protocol_changes_are_rejected_before_new_scoring(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, contextlib.redirect_stdout(io.StringIO()):
            cfg=fixtures(Path(tmp)); prepare(cfg)
            with self.assertRaisesRegex(ValueError,'specification/code'):
                manifest({**cfg,'bootstrap_seed':1},True)
            p=Path(cfg['sources']['e5'])/'scores/query.real.npy'
            with p.open('r+b') as stream:
                stream.seek(-4,2); last=stream.read(4); stream.seek(-4,2); stream.write(bytes([last[0]^1])+last[1:])
            with self.assertRaisesRegex(ValueError,'input changed'):
                run(cfg,'e5','query')

    def test_unfrozen_or_wrong_source_implementation_is_not_accepted(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, contextlib.redirect_stdout(io.StringIO()):
            cfg=fixtures(Path(tmp))
            path=Path(cfg['sources']['mpnet'])/'analysis.json'
            value=read(path); value['identity']['implementation']['followup/evaluate.py']='0'*64; save(path,value)
            with self.assertRaisesRegex(ValueError,'source code differs'):
                prepare(cfg)
            self.assertFalse(Path(cfg['artifacts']).exists())


if __name__=='__main__':
    unittest.main()
