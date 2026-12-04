"""Frozen-control reproduction, averaging, paired contrasts and read-only sources."""
import contextlib
from fractions import Fraction
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pilot.io import REPO, npz, read, sha
from pilot.metrics import Evidence
from mechanism.analysis import combine, Ranker, run as mechanism_run
from mechanism.source import prepare as mechanism_prepare
from test_mechanism import fixtures as mechanism_fixtures, snapshot
from controlcheck.analysis import aggregate, context, paired, run, validated_report
from controlcheck.source import prepare, control_key
from controlcheck.state import manifest, validate_paths


def fixtures(top):
    m=mechanism_fixtures(top)
    mechanism_prepare(m)
    for population in ('query','fresh'):
        for encoder in ('mpnet','e5'): mechanism_run(m,encoder,population)
    cfg=read(REPO/'controls.json')
    cfg.update({k:v for k,v in m.items() if k not in ('artifacts','role')})
    cfg.update(mechanism_root=m['artifacts'],artifacts=str(top/'controls'),
               expected_mechanism_commit=read(Path(m['artifacts'])/'manifest.json')['code_commit'])
    return cfg


class ControlMath(unittest.TestCase):
    def test_shuffled_formula_retains_target_and_donor_terms(self):
        t=np.array([.2,.4,.6,.8],dtype=np.float32)
        n=np.array([.5,.3,.7,.1],dtype=np.float32)
        residual=.25*(n-t); permutation=np.array([1,0,3,2])
        shuffled=t+residual[permutation]
        p=np.array([.7,.9],dtype=np.float32); cols=np.array([0,2])
        for beta in (Fraction(2,3),1):
            actual=combine(t,shuffled,p,cols,beta)
            expected=(1-float(beta))*t[cols]+float(beta)*p+residual[permutation][cols]
            np.testing.assert_allclose(actual[cols],expected,atol=1e-7)
            np.testing.assert_array_equal(actual[[1,3]],shuffled[[1,3]])

    def test_hits_are_averaged_within_draw_then_across_draws(self):
        with tempfile.TemporaryDirectory() as tmp:
            top=Path(tmp); cfg={'support_seeds':[17,29,43]}
            def file(name,value):
                p=top/(name+'.npz'); npz(p,gold_hits=np.asarray(value,dtype=np.float64)); return str(p)
            pop={'zero_hits':{'real':file('real0',[1,0]),'no_graph':file('nog0',[0,0])},'matched_hits':{}}
            originals={}
            for f,n in (('unrelated',1),('shuffled_residuals',5)):
                for j in range(n): originals[control_key(f,j)]={'hits':np.array([j==0,False],dtype=float)}
            draws={}
            for seed in cfg['support_seeds']:
                pop['matched_hits'][str(seed)]={}; draws[seed]={}
                for w in ('two_thirds','one'):
                    for f in ('real','no_graph'):
                        pop['matched_hits'][str(seed)][f'{f}.{w}']=file(f'{f}.{w}.{seed}',[f=='real',0])
                    draws[seed][f'unrelated.p0.{w}']=np.array([0.,0.])
                    for j in range(5): draws[seed][f'shuffled_residuals.p{j}.{w}']=np.array([j==0,False],dtype=float)
            ctx={'pop':pop,'originals':originals,'counts':{'unrelated':1,'shuffled_residuals':5}}
            effects,absolute,zero,by_draw=aggregate(cfg,ctx,draws)
            np.testing.assert_allclose(absolute['ten.two_thirds.shuffled_residuals'],[.2,0])
            np.testing.assert_allclose(effects['two_thirds.shuffled_residuals.real_minus_control'],[.8,0])
            np.testing.assert_allclose(effects['two_thirds.shuffled_residuals.descriptive_interaction'],[0,0],atol=1e-12)
            self.assertEqual(len(by_draw),3)

    def test_paired_endpoint_and_interaction_intervals(self):
        cfg={'bootstrap_seed':20261201,'bootstrap_repetitions':100}
        docs=[{'id':str(i),'gold':['a','b']} for i in range(3)]
        ev=Evidence(docs,['a','b'],{'a':20,'b':100},{'nodes':{'a':{'leaf':True},'b':{'leaf':False}}})
        real=np.array([1,1,0,1,1,0.]); control=np.array([0,1,1,0,0,1.])
        zero=np.array([0,0,0,1,1,0.])
        effects={'two_thirds.unrelated.real_minus_control':real-control,
                 'two_thirds.unrelated.descriptive_interaction':zero-(real-control)}
        stats=paired(cfg,ev,effects,['a','b'])
        for band in ('few_shot','frequent'):
            expected=ev.contrast([(1,real,ev.mask(band),True),(-1,control,ev.mask(band),True)],100,20261201)
            actual=stats[band]['two_thirds.unrelated.real_minus_control']
            np.testing.assert_allclose(actual['document_ci_pp'],expected['document_ci_pp'],atol=1e-12)
            self.assertIn('decreases',stats[band]['two_thirds.unrelated.descriptive_interaction']['positive_means'])
            self.assertIn('increases',stats[band]['two_thirds.unrelated.descriptive_interaction']['negative_means'])

    def test_mechanism_output_root_is_protected(self):
        cfg={'pilot_root':str(REPO.parent/'pilot_fixture'),'sources':{'mpnet':str(REPO.parent/'m_fixture'),
             'e5':str(REPO.parent/'e_fixture')},'mechanism_root':str(REPO.parent/'finished_mechanism'),
             'artifacts':str(REPO.parent/'finished_mechanism'/'subfolder')}
        with self.assertRaisesRegex(ValueError,'separate'): validate_paths(cfg)


class ControlPipeline(unittest.TestCase):
    def test_full_pipeline_reproduces_then_reuses_and_closes_without_source_mutation(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, contextlib.redirect_stdout(io.StringIO()):
            cfg=fixtures(Path(tmp)); base=Path(cfg['artifacts'])
            roots=[cfg['pilot_root'],cfg['mechanism_root'],*cfg['sources'].values()]
            before=snapshot(roots)
            calls=[0]; original_top=Ranker.top
            def counted(self,scores): calls[0]+=1; return original_top(self,scores)
            with (patch('pilot.embeddings.FrozenEncoder',side_effect=AssertionError('No inference')),
                  patch('pilot.embeddings.document_vectors',side_effect=AssertionError('No embedding reads')),
                  patch('controlcheck.analysis.Ranker.top',counted)):
                frozen=prepare(cfg)
                self.assertEqual(frozen['rankings_per_document_per_encoder'],{'new':36,'original_reproduction':42})
                with self.assertRaises(FileNotFoundError): run(cfg,'mpnet','fresh')
                for population in ('query','fresh'):
                    for encoder in ('mpnet','e5'):
                        result=run(cfg,encoder,population)
                        self.assertTrue(result['reproduction']['passed'])
                        self.assertEqual(result['reproduction']['ranking_conditions'],42)
                        self.assertEqual(result['reproduction']['rankings_checked'],84)
                        self.assertEqual(set(result['comparisons']['few_shot']),{'two_thirds','one'})
                        self.assertEqual(set(result['comparisons']['few_shot']['one']),{'unrelated','shuffled_residuals'})
                        self.assertFalse(result['control_winner_selected'])
                        self.assertIn('not equivalence',result['generic_gain_caveat'])
                        self.assertEqual(result,validated_report(cfg,encoder,population))
                        self.assertEqual(run(cfg,encoder,population),result)
                self.assertEqual(calls[0],78*2*4)
            self.assertTrue(read(base/'series_complete.json')['planned_comparisons_reported'])
            self.assertFalse(read(base/'series_complete.json')['automatic_followup_authorized'])
            self.assertEqual(snapshot(roots),before)
            self.assertFalse((base/'embeddings').exists())
            self.assertFalse((base/'calibration.json').exists())
            with self.assertRaisesRegex(ValueError,'specification'):
                manifest({**cfg,'bootstrap_seed':1},True)

    def test_mechanism_proof_and_late_control_reproduction_failures_block_new_rankings(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, contextlib.redirect_stdout(io.StringIO()):
            cfg=fixtures(Path(tmp)); base=Path(cfg['artifacts'])
            proof_report=Path(cfg['mechanism_root'])/'e5/reports/fresh.json'
            saved=proof_report.read_bytes(); proof_report.write_bytes(saved+b'\n')
            with self.assertRaisesRegex(ValueError,'output changed'): prepare(cfg)
            self.assertFalse(base.exists())
            proof_report.write_bytes(saved)
            # Corrupt only a late control candidate ORDER, keeping gold hits and recipe identity unchanged.
            key=control_key('shuffled_residuals',4,43,.75)
            path=Path(cfg['sources']['mpnet'])/f'hits/query/{key}.npz'
            with np.load(path,allow_pickle=False) as z: values={k:z[k] for k in z.files}
            values['candidates200']=values['candidates200'].copy()
            values['candidates200'][1,:2]=values['candidates200'][1,1::-1]
            npz(path,**values)
            prepare(cfg)
            with self.assertRaisesRegex(ValueError,'failed reproduction'): run(cfg,'mpnet','query')
            failure=read(base/'mpnet/query/reproduction/43.json')
            self.assertFalse(failure['passed'])
            self.assertEqual(failure['checks'][key]['candidate_mismatches'],1)
            self.assertEqual(failure['checks'][key]['hit_mismatches'],0)
            self.assertFalse((base/'mpnet/query/hits').exists())
            self.assertFalse((base/'mpnet/reports/query.json').exists())


if __name__=='__main__': unittest.main()
