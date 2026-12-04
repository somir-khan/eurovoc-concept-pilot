"""Read-only authentication of completed mechanism outputs and original control caches."""
import json
from pathlib import Path

import numpy as np

from pilot.io import REPO, digest, read, rows, sha
from mechanism.source import checked_json, git_blob, git_sha, require, score_file
from mechanism.state import git_commit, manifest as mechanism_manifest, immutable
from mechanism.analysis import validated_report
from .state import identity, manifest, validate_paths


def control_key(family, variant, seed=None, beta=None):
    if seed is None: return f'{family}.p{variant}.k0'
    return f'{family}.p{variant}.s{seed}.k10.calibrated.b{round(beta*1000):04d}'


def prepare(cfg):
    validate_paths(cfg)
    base=Path(cfg['artifacts'])
    if (base/'manifest.json').exists(): return manifest(cfg,True)
    if base.exists() and any(base.iterdir()): raise ValueError('Use a new empty control-check root')
    mr=Path(cfg['mechanism_root'])
    m=read(mr/'manifest.json')
    require(m['code_commit']==cfg['expected_mechanism_commit'],'Unexpected completed mechanism commit')
    commit=cfg['expected_mechanism_commit']
    require(all(git_sha(commit,n)==v for n,v in m['identity']['implementation'].items()),
            'Completed mechanism implementation differs from pinned Git code')
    require(m['identity']['plan_sha256']==git_sha(commit,'design/MECHANISM_PLAN.md'),'Mechanism plan differs')
    for key in ('expected_commits','implementation_folders','hit_calibration_identity','expected_candidates',
                'expected_query_documents','expected_evaluation_documents','expected_per_band','expected_tuned_weight',
                'support_seeds','graph_weight','lexical_weight','rrf_constant','bootstrap_seed','bootstrap_repetitions','weights'):
        require(m['identity']['protocol'][key]==cfg[key],f'Mechanism setting differs: {key}')
    mcfg={**m['identity']['protocol'],'pilot_root':cfg['pilot_root'],'sources':cfg['sources'],'artifacts':str(mr)}
    mechanism_manifest(mcfg,True)
    files={**m['files'],str((mr/'manifest.json').resolve()):sha(mr/'manifest.json')}
    sources={}
    for encoder in ('mpnet','e5'):
        source=m['sources'][encoder]
        root=Path(cfg['sources'][encoder])
        require(source['root']==str(root),'Mechanism source root differs')
        old=read(root/'analysis.json')
        locked=old['identity']['implementation']
        data,graph=read(source['data']),read(source['graph'])
        pop=read(root/'population.json')
        require(pop['protocol']['permutation_seeds']==cfg['permutation_seeds'],'Permutation order differs')
        source_config=json.loads(git_blob(cfg['expected_commits'][encoder],'config.json'))
        require(source_config['null_seed']==cfg['null_seed'],'Unrelated-neighbour seed differs')
        cal=read(source['calibration'])
        prior=checked_json(root/'reports/final.json',files)
        populations={}
        for population in ('query','fresh'):
            completed=validated_report(mcfg,encoder,population)
            require(completed['manifest_sha256']==sha(mr/'manifest.json'),'Mechanism report manifest differs')
            proof_path=mr/encoder/population/'completed.json'
            proof=checked_json(proof_path,files)
            for path,expected in proof['files'].items():
                require(sha(path)==expected,'Mechanism completion proof file changed')
                files[str(Path(path).resolve())]=expected
            documents=list(rows(source['populations'][population]['documents']))
            matrices={}
            for family,seeds in (('unrelated',[cfg['null_seed']]),('shuffled_residuals',cfg['permutation_seeds'])):
                for j,seed in enumerate(seeds):
                    name='unrelated' if family=='unrelated' else f'shuffled_residuals.{seed}'
                    def check(r):
                        expected={'arm':family,'graph':digest(graph),'weight':cfg['graph_weight'],'seed':seed}
                        if family=='shuffled_residuals':
                            expected.update(strata=['dense_rank_200_500','frequency','cohort'],cohort=sorted(source['cohort']))
                        require(r==expected,'Frozen control recipe differs')
                    matrices[f'{family}.{j}']=score_file(root,f'{population}.{name}',check,locked,documents,
                                                         len(data['ids']),files)
            hits={}
            recipes={'implementation':locked,'inputs':{'population':sha(root/'population.json'),'binding':sha(root/'pilot_binding.json')}}
            if cfg['hit_calibration_identity'][encoder]: recipes['calibration']=digest(cal)
            for family,n in (('unrelated',1),('shuffled_residuals',len(cfg['permutation_seeds']))):
                for j in range(n):
                    keys=[control_key(family,j)]+[control_key(family,j,s,b) for s in cfg['support_seeds'] for b in (.5,.75)]
                    for key in keys:
                        path=root/f'hits/{population}/{key}.npz'
                        with np.load(path,allow_pickle=False) as z:
                            expected=digest({**recipes,'key':key,'documents':[(d['id'],d['text_sha256']) for d in documents]})
                            require(str(z['identity'])==expected and z['document_ids'].tolist()==[d['id'] for d in documents],
                                    f'Control hit identity/order differs: {key}')
                            require(z['gold_hits'].shape==(sum(len(d['gold']) for d in documents),) and
                                    z['candidates200'].shape==(len(documents),200),'Control hit shape differs')
                        files[str(path.resolve())]=sha(path)
                        hits[key]=str(path.resolve())
            matched={}
            for seed in cfg['support_seeds']:
                checkpoint_path=mr/encoder/population/f'draw_{seed}.json'
                checkpoint=checked_json(checkpoint_path,files)
                expected=digest({'run':digest({'manifest':sha(mr/'manifest.json'),'encoder':encoder,'population':population}),
                                 'seed':seed,'weights':cfg['weights']})
                require(checkpoint['identity']==expected,'Mechanism matched-hit identity differs')
                matched[str(seed)]={}
                for family in ('real','no_graph'):
                    for weight in cfg['weights']:
                        key=f'{family}.{weight}'; info=checkpoint['files'][key]
                        require(sha(info['path'])==info['sha256'],'Mechanism matched-hit bytes differ')
                        with np.load(info['path'],allow_pickle=False) as z:
                            require(str(z['identity'])==expected and z['document_ids'].tolist()==[d['id'] for d in documents],
                                    'Matched-hit document/identity differs')
                            require(z['gold_hits'].shape==(sum(len(d['gold']) for d in documents),) and
                                    z['candidates200'].shape==(len(documents),200),'Matched-hit shape differs')
                        matched[str(seed)][key]=info['path']
            populations[population]={'controls':matrices,'original_hits':hits,'matched_hits':matched,
                                      'base_matrices':source['populations'][population]['matrices'],
                                      'documents':source['populations'][population]['documents'],
                                      'zero_hits':{f:source['populations'][population]['hits'][f'{f}.p0.k0'] for f in ('real','no_graph')}}
        sources[encoder]={'data':source['data'],'graph':source['graph'],'cohort':source['cohort'],
                          'calibration':source['calibration'],'populations':populations,
                          'known_prior_results':{c:{'shared_half':prior['all_controls'][c]['endpoint10'],
                              'tuned_three_quarters':prior['equal_budget_endpoint10_secondary'][c]}
                              for c in ('unrelated','shuffled_residuals')}}
    value={'identity':identity(cfg),'source_paths':{'pilot':cfg['pilot_root'],'mechanism':cfg['mechanism_root'],**cfg['sources']},
           'files':files,'sources':sources,'code_commit':git_commit(),
           'rankings_per_document_per_encoder':{'new':36,'original_reproduction':42},
           'planned_new_rankings_per_encoder':{'query':36*cfg['expected_query_documents'],
                                               'evaluation_documents':36*cfg['expected_evaluation_documents']},
           'role':'post-hoc descriptive; original reproduction precedes derived-weight scoring'}
    immutable(base/'manifest.json',value)
    return value
