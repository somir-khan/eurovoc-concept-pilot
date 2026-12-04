"""Authenticate frozen score/hit recipes and read their bytes without running source stages."""
from functools import lru_cache
import hashlib
from pathlib import Path
import subprocess

import numpy as np

from pilot.io import REPO, digest, read, rows, sha
from .state import git_commit, identity, immutable, manifest, validate_paths


@lru_cache(maxsize=256)
def git_blob(commit, name):
    if not all(c in '0123456789abcdef' for c in commit) or len(commit) != 40:
        raise ValueError('Source commit must be a full hexadecimal Git object ID')
    return subprocess.check_output(['git','-C',str(REPO),'show',f'{commit}:{name}'])


def git_sha(commit, name):
    return hashlib.sha256(git_blob(commit,name)).hexdigest()


def checked_json(path, files):
    value=read(path)
    files[str(Path(path).resolve())]=sha(path)
    return value


def finite_matrix(path, shape):
    value=np.load(path,mmap_mode='r',allow_pickle=False)
    if value.shape != tuple(shape) or value.dtype != np.float32:
        raise ValueError(f'Frozen matrix shape/dtype mismatch: {path}')
    for start in range(0,len(value),256):
        if not np.isfinite(value[start:start+256]).all():
            raise ValueError(f'Nonfinite frozen matrix: {path}')
    return value


def score_file(root, key, recipe_check, implementation, documents, columns, files):
    meta_path=root/f'scores/{key}.json'
    meta=checked_json(meta_path,files)
    recipe=meta['recipe']
    recipe_check(recipe)
    expected=digest({'recipe':recipe,'implementation':implementation,
                     'documents':[(d['id'],d['text_sha256']) for d in documents],'columns':columns})
    if meta['identity'] != expected:
        raise ValueError(f'Frozen score recipe/code/documents mismatch: {key}')
    path=Path(meta['imported_path']) if 'imported_path' in meta else root/f'scores/{key}.npy'
    actual=sha(path)
    if 'imported_path' in meta and actual != meta['sha256']:
        raise ValueError(f'Imported score bytes changed: {key}')
    finite_matrix(path,(len(documents),columns))
    files[str(path.resolve())]=actual
    return {'path':str(path.resolve()),'metadata':str(meta_path),'shape':[len(documents),columns]}


def require(test, message):
    if not test:
        raise ValueError(message)


def hit_key(family, seed=None, beta=None):
    if seed is None:
        return f'{family}.p0.k0'
    return f'{family}.p0.s{seed}.k10.calibrated.b{round(beta*1000):04d}'


def inspect_source(cfg, encoder, files):
    root=Path(cfg['sources'][encoder])
    paths=('population.json','pilot_binding.json','analysis.json','selection.json',
           'FRESH_SCORING_STARTED.json','reports/final.json','reports/pre_outcome_cost.json',
           'reports/coverage.json','data/concepts.json','data/graph.json','data/models.lock.json',
           'inputs/pilot_a.json','inputs/pilot_r.json','inputs/pilot_draws.json')
    values={p:checked_json(root/p,files) for p in paths}
    pop,bound,a,selected=[values[n+'.json'] for n in ('population','pilot_binding','analysis','selection')]
    commit=cfg['expected_commits'][encoder]
    require(a['code_commit']==commit,f'{encoder}: unexpected completed source commit')
    tree=subprocess.check_output(['git','-C',str(REPO),'ls-tree','-r','--name-only',commit],text=True).splitlines()
    expected_paths={n for n in tree if n.endswith('.py') and n.split('/')[0] in cfg['implementation_folders'][encoder]}
    expected_paths.add('config.json')
    locked=a['identity']['implementation']
    require(a['identity']['protocol']==pop['protocol'],f'{encoder}: source protocol identity differs')
    require(set(locked)==expected_paths,f'{encoder}: incomplete frozen implementation identity')
    require(all(git_sha(commit,n)==v for n,v in locked.items()),f'{encoder}: source code differs from pinned commit')
    for n,key in (('population.json','population_sha256'),('pilot_binding.json','binding_sha256'),('selection.json','selection_sha256')):
        require(a['identity'][key]==sha(root/n),f'{encoder}: analysis identity differs for {n}')
    plan='design/E5_ROBUSTNESS.md' if encoder=='e5' else 'design/FOLLOWUP_AMENDMENT.md'
    require(a['identity']['amendment_sha256']==git_sha(commit,plan),f'{encoder}: source plan differs')
    started=values['FRESH_SCORING_STARTED.json']
    require(started['analysis_sha256']==sha(root/'analysis.json') and started['identity']==a['identity'],
            f'{encoder}: source evaluation/start identity differs')
    for name,field in (('reports/pre_outcome_cost.json','pre_outcome_cost_sha256'),('reports/coverage.json','coverage_sha256')):
        require(sha(root/name)==a[field],f'{encoder}: frozen cost/coverage changed')
    for name,expected in pop['data_hashes'].items():
        require(sha(root/'data'/name)==expected,f'{encoder}: prepared data changed: {name}')
        files[str((root/'data'/name).resolve())]=expected
    for name,expected in bound['copied_hashes'].items():
        require(sha(root/name)==expected,f'{encoder}: pilot snapshot changed: {name}')
        files[str((root/name).resolve())]=expected
    for name,expected in bound['source_hashes'].items():
        path=Path(cfg['pilot_root'])/name
        require(sha(path)==expected,f'{encoder}: original pilot source changed: {name}')
        files[str(path.resolve())]=expected
    require(selected['primary_comparator']=='shrinkage' and selected['shared_weight']==.5,
            f'{encoder}: source primary differs')
    require(values['reports/final.json']['primary_comparator']=='shrinkage',f'{encoder}: final primary differs')
    if cfg['expected_tuned_weight'] is not None:
        require(set(selected['equal_budget_weights'])=={'no_graph','real','unrelated','shrinkage','shuffled_residuals'} and
                all(v['weight']==cfg['expected_tuned_weight'] for v in selected['equal_budget_weights'].values()),
                f'{encoder}: source weights differ from the documented 0.75 secondary')
    require(pop['protocol']['support_seeds']==cfg['support_seeds'] and pop['protocol']['graph_weight']==.25,
            f'{encoder}: support/graph recipe differs')
    require(pop['query_ids'] != pop['fresh_ids'] and not set(pop['query_ids']) & set(pop['fresh_ids']),
            f'{encoder}: document partitions overlap')
    source_config=__import__('json').loads(git_blob(commit,'config.json'))
    require(source_config['rrf_constant']==cfg['rrf_constant'] and
            values['inputs/pilot_a.json']['lexical_weight']==cfg['lexical_weight'],f'{encoder}: RRF differs')
    data,graph=values['data/concepts.json'],values['data/graph.json']
    require(len(data['ids'])==len(set(data['ids']))==cfg['expected_candidates'],f'{encoder}: candidate universe differs')
    cohort=bound['cohort']
    require(cohort==sorted(set(cohort)) and set(cohort)<=set(data['ids']),f'{encoder}: cohort differs')
    require(all(len(bound['groups'][b])==cfg['expected_per_band'] for b in ('few_shot','frequent')),
            f'{encoder}: cohort band size differs')
    cal_name='calibration.json' if encoder=='e5' else 'inputs/pilot_calibration.json'
    cal=checked_json(root/cal_name,files)
    require(cal['query_ids']==pop['query_ids'] and cal['levels']==[1,5,10] and cal['equal_level_weight'] and
            cal['fit_support_source']=='training_fit_partition_only' and cal['population']=='training_pseudo_queries'
            and np.isfinite([cal['slope'],cal['intercept']]).all() and cal['slope']>0,
            f'{encoder}: frozen calibration differs')
    if encoder=='e5':
        for name,expected in a['identity']['e5_inputs'].items():
            require(sha(root/name)==expected,f'E5: frozen input changed: {name}')
            files[str((root/name).resolve())]=expected
        e5_bound=checked_json(root/'e5_binding.json',files)
        require(e5_bound['implementation']==locked and e5_bound['protocol_sha256']==a['identity']['amendment_sha256'],
                'E5: preparation identity differs from the frozen analysis')
        for name,expected in e5_bound['source_hashes'].items():
            p=Path(cfg['sources']['mpnet'])/name
            require(sha(p)==expected,f'E5: bound MPNet source changed: {name}')
            files[str(p.resolve())]=expected
        require(cal['identity']=={'implementation':locked,'e5_binding':sha(root/'e5_binding.json'),
                    'population':sha(root/'population.json'),'receipt':sha(root/'encoding_receipt.json')},
                'E5: calibration identity differs')
    primary={'id':f'{encoder}.u256.max','encoder':encoder,'representation':'max','kind':'u256'}
    nonempty=[bool(graph['neighbours']['all'][c]) for c in data['ids']]
    populations={}
    for population, count in (('query',cfg['expected_query_documents']),('fresh',cfg['expected_evaluation_documents'])):
        doc_path=root/f'data/{population}.jsonl.gz'
        documents=list(rows(doc_path))
        files[str(doc_path.resolve())]=sha(doc_path)
        require(len(documents)==count and [d['id'] for d in documents]==pop[population+'_ids'],
                f'{encoder}: {population} document order/count differs')
        for d in documents:
            require(len(d['gold'])==len(set(d['gold'])) and set(d['gold'])<=set(data['ids']), 'Invalid source gold IDs')
        matrices={}
        def text_recipe(r):
            require(all(r.get(k)==v for k,v in {'encoder':encoder,'representation':'max','kind':'u256','arm':'original','operation':'dense_v1'}.items()),'Text score recipe differs')
        def lexical_recipe(r):
            require(r=={'bm25':source_config['bm25'],'texts':digest(data['texts']),'window':64},'Lexical recipe differs')
        def real_recipe(r):
            require(r=={'arm':'real','graph':digest(graph),'weight':.25},'Real graph recipe differs')
        def shrink_recipe(r):
            require(r=={'arm':'shrinkage','mask':nonempty,'weight':.25,'mean':'all_concepts'},'Shrinkage recipe differs')
        for name,check in (('text',text_recipe),('lexical',lexical_recipe),('real',real_recipe),('shrinkage',shrink_recipe)):
            matrices[name]=score_file(root,f'{population}.{name}',check,locked,documents,len(data['ids']),files)
        for seed in cfg['support_seeds']:
            def prototype_recipe(r):
                require(r['cohort']==cohort and r['seed']==seed and r['k']==10 and r['primary']==primary and
                        len(r['vectors_sha256'])==64,'Prototype recipe differs')
            matrices[f'prototype.{seed}']=score_file(root,f'{population}.prototype.{seed}.10',prototype_recipe,
                                                     locked,documents,len(cohort),files)
        hit_recipes={'implementation':locked,'inputs':{'population':sha(root/'population.json'),'binding':sha(root/'pilot_binding.json')}}
        if cfg['hit_calibration_identity'][encoder]:
            hit_recipes['calibration']=digest(cal)
        hits={}
        for family in ('no_graph','real','shrinkage'):
            keys=[hit_key(family)]+[hit_key(family,s,b) for s in cfg['support_seeds'] for b in (.5,.75)]
            for key in keys:
                path=root/f'hits/{population}/{key}.npz'
                with np.load(path,allow_pickle=False) as z:
                    expected=digest({**hit_recipes,'key':key,'documents':[(d['id'],d['text_sha256']) for d in documents]})
                    require(str(z['identity'])==expected and z['document_ids'].tolist()==[d['id'] for d in documents],
                            f'{encoder}: source hit identity differs: {key}')
                    require(z['gold_hits'].shape==(sum(len(d['gold']) for d in documents),) and
                            z['candidates200'].shape==(len(documents),200),f'{encoder}: source hit shape differs')
                files[str(path.resolve())]=sha(path)
                hits[key]=str(path.resolve())
        populations[population]={'documents':str(doc_path.resolve()),'matrices':matrices,'hits':hits}
    return {'root':str(root),'source_commit':commit,'data':str(root/'data/concepts.json'),
            'graph':str(root/'data/graph.json'),'cohort':cohort,'groups':bound['groups'],
            'calibration':str(root/cal_name),'draws_sha256':sha(root/'inputs/pilot_draws.json'),
            'populations':populations,'empty_neighbour_concepts':sum(not x for x in nonempty)}


def prepare(cfg):
    validate_paths(cfg)
    base=Path(cfg['artifacts'])
    if (base/'manifest.json').exists():
        return manifest(cfg,True)
    if base.exists() and any(base.iterdir()):
        raise ValueError('Mechanism preparation requires a new empty output root')
    files={}
    sources={e:inspect_source(cfg,e,files) for e in ('mpnet','e5')}
    m,e=sources['mpnet'],sources['e5']
    require(m['cohort']==e['cohort'] and m['groups']==e['groups'] and m['draws_sha256']==e['draws_sha256'],
            'Encoders do not share the same cohort/support draws')
    require(read(m['data'])==read(e['data']) and read(m['graph'])==read(e['graph']), 'Encoder label/graph data differs')
    for p in ('query','fresh'):
        require(list(rows(m['populations'][p]['documents']))==list(rows(e['populations'][p]['documents'])),
                f'Encoder document records differ: {p}')
    value={'identity':identity(cfg),'source_paths':cfg['sources'],'sources':sources,'files':files,
           'code_commit':git_commit(),'mode':'post-result; fixed weights; no outcome-based selection',
           'no_encoding_or_calibration_fitting':True}
    immutable(base/'manifest.json',value)
    return value
