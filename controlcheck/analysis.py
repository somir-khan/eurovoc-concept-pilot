"""Exact old-control reproduction before new matched-weight control rankings."""
from fractions import Fraction
from pathlib import Path

import numpy as np

from pilot.io import csvout, digest, npz, read, rows, save, sha
from pilot.metrics import Evidence
from mechanism.analysis import Ranker, combine, membership
from mechanism.source import require
from mechanism.state import immutable
from .source import control_key
from .state import manifest


FAMILIES=('unrelated','shuffled_residuals')
WEIGHTS=(('two_thirds',Fraction(2,3)),('one',Fraction(1,1)))


def context(cfg, record, encoder, population):
    source=record['sources'][encoder]
    pop=source['populations'][population]
    docs=list(rows(pop['documents']))
    data,graph=read(source['data']),read(source['graph'])
    ev=Evidence(docs,data['ids'],data['frequencies'],graph)
    cols=np.asarray([ev.lookup[c] for c in source['cohort']])
    matrices={k:np.load(v['path'],mmap_mode='r',allow_pickle=False) for k,v in pop['base_matrices'].items()
              if k=='text' or k=='lexical' or k.startswith('prototype.')}
    controls={k:np.load(v['path'],mmap_mode='r',allow_pickle=False) for k,v in pop['controls'].items()}
    originals={}
    for key,path in pop['original_hits'].items():
        with np.load(path,allow_pickle=False) as z:
            originals[key]={'hits':z['gold_hits'],'candidates':z['candidates200']}
    counts={f:1 if f=='unrelated' else len(cfg['permutation_seeds']) for f in FAMILIES}
    offsets=np.concatenate(([0],np.cumsum([len(d['gold']) for d in docs])))
    gold=[np.asarray([ev.lookup[c] for c in d['gold']]) for d in docs]
    return {'source':source,'pop':pop,'ev':ev,'cols':cols,'matrices':matrices,'controls':controls,
            'originals':originals,'counts':counts,'offsets':offsets,'gold':gold,
            'cal':read(source['calibration'])}


def run_identity(cfg,encoder,population):
    return digest({'manifest':sha(Path(cfg['artifacts'])/'manifest.json'),'encoder':encoder,'population':population})


def reproduce(cfg,ctx,encoder,population):
    """Whole-population zero/.5/.75 guard; no derived-weight ranking is accepted beforehand."""
    base=Path(cfg['artifacts'])/encoder/population
    identity=run_identity(cfg,encoder,population)
    ev=ctx['ev']; chunks={}
    for seed in (None,*cfg['support_seeds']):
        label='zero' if seed is None else str(seed)
        path=base/f'reproduction/{label}.json'
        keys=[control_key(f,j,seed,b) for f in FAMILIES for j in range(ctx['counts'][f])
              for b in ((None,) if seed is None else (.5,.75))]
        if path.exists():
            chunk=read(path)
            require(chunk['identity']==identity and chunk['passed'],'Previous reproduction failed or changed')
            require(set(chunk['checks'])==set(keys) and all(c['documents_checked']==ev.n and
                    c['gold_occurrences_checked']==len(ev.doc) and c['hit_mismatches']==0 and
                    c['candidate_mismatches']==0 for c in chunk['checks'].values()),
                    'Incomplete or inconsistent cached reproduction checks')
            chunks[label]=chunk
            continue
        checks={k:{'documents_checked':0,'gold_occurrences_checked':0,'hit_mismatches':0,'candidate_mismatches':0,
                   'first_failing_document_ids':[]} for k in keys}
        failed=False
        for i,d in enumerate(ev.documents):
            t=ctx['matrices']['text'][i]
            rk=Ranker(ctx['matrices']['lexical'][i],cfg['rrf_constant'],cfg['lexical_weight'])
            p=None if seed is None else ctx['cal']['slope']*ctx['matrices'][f'prototype.{seed}'][i]+ctx['cal']['intercept']
            for family in FAMILIES:
                for j in range(ctx['counts'][family]):
                    g=ctx['controls'][f'{family}.{j}'][i]
                    for beta in ((None,) if seed is None else (.5,.75)):
                        key=control_key(family,j,seed,beta)
                        top,_=rk.top(g if seed is None else combine(t,g,p,ctx['cols'],beta))
                        hits=membership(top,ctx['gold'][i])
                        expected=ctx['originals'][key]
                        h_ok=np.array_equal(hits,expected['hits'][ctx['offsets'][i]:ctx['offsets'][i+1]])
                        c_ok=np.array_equal(top,expected['candidates'][i])
                        check=checks[key]
                        check['documents_checked']+=1
                        check['gold_occurrences_checked']+=len(d['gold'])
                        check['hit_mismatches']+=int(not h_ok)
                        check['candidate_mismatches']+=int(not c_ok)
                        if not (h_ok and c_ok):
                            check['first_failing_document_ids'].append(d['id']); failed=True
            if failed: break
            if (i+1)%250==0: print(f'control reproduction {encoder}/{population}/{label}: {i+1}/{ev.n}',flush=True)
        passed=all(c['documents_checked']==ev.n and c['hit_mismatches']==0 and c['candidate_mismatches']==0
                   for c in checks.values())
        chunk={'identity':identity,'support_seed':seed,'checks':checks,'passed':passed}
        immutable(path,chunk)
        require(passed,f'Original control rankings/hits failed reproduction; see {path}')
        chunks[label]=chunk
    result={'identity':identity,'passed':all(c['passed'] for c in chunks.values()),
            'documents_per_condition':ev.n,'ranking_conditions':sum(len(c['checks']) for c in chunks.values()),
            'rankings_checked':sum(v['documents_checked'] for c in chunks.values() for v in c['checks'].values()),
            'chunks':{k:sha(base/f'reproduction/{k}.json') for k in chunks},
            'scope':'all documents, both controls, every permutation, zero and original beta=.5/.75, all support draws'}
    immutable(base/'reproduction.json',result)
    return result


def score_controls(cfg,ctx,encoder,population):
    identity=run_identity(cfg,encoder,population)
    base=Path(cfg['artifacts'])/encoder/population
    proof=read(base/'reproduction.json')
    require(proof['identity']==identity and proof['passed'],'Reproduce originals before new rankings')
    ev=ctx['ev']; results={}
    for seed in cfg['support_seeds']:
        checkpoint=base/f'draw_{seed}.json'
        if checkpoint.exists():
            saved=read(checkpoint)
            require(saved['identity']==identity,'Control draw identity differs')
            draw={}
            for key,info in saved['files'].items():
                require(sha(info['path'])==info['sha256'],'New control hit bytes changed')
                with np.load(info['path'],allow_pickle=False) as z:
                    require(str(z['identity'])==identity and z['document_ids'].tolist()==[d['id'] for d in ev.documents],
                            'New control hit identity/order differs')
                    draw[key]=z['gold_hits']
            results[seed]=draw
            continue
        keys=[f'{f}.p{j}.{w}' for f in FAMILIES for j in range(ctx['counts'][f]) for w,_ in WEIGHTS]
        draw={k:np.zeros(len(ev.doc),dtype=np.float64) for k in keys}
        tops={k:np.empty((ev.n,200),dtype=np.int32) for k in keys}
        for i,d in enumerate(ev.documents):
            t=ctx['matrices']['text'][i]
            p=ctx['cal']['slope']*ctx['matrices'][f'prototype.{seed}'][i]+ctx['cal']['intercept']
            rk=Ranker(ctx['matrices']['lexical'][i],cfg['rrf_constant'],cfg['lexical_weight'])
            for f in FAMILIES:
                for j in range(ctx['counts'][f]):
                    for weight,beta in WEIGHTS:
                        key=f'{f}.p{j}.{weight}'
                        top,_=rk.top(combine(t,ctx['controls'][f'{f}.{j}'][i],p,ctx['cols'],beta))
                        draw[key][ctx['offsets'][i]:ctx['offsets'][i+1]]=membership(top,ctx['gold'][i])
                        tops[key][i]=top
            if (i+1)%100==0: print(f'controlcheck {encoder}/{population}/seed{seed}: {i+1}/{ev.n}',flush=True)
        files={}
        for key in keys:
            path=base/f'hits/{key}.s{seed}.npz'
            npz(path,gold_hits=draw[key],candidates200=tops[key],document_ids=np.asarray([d['id'] for d in ev.documents]),
                identity=np.asarray(identity),support_seed=np.asarray(seed))
            files[key]={'path':str(path),'sha256':sha(path)}
        immutable(checkpoint,{'identity':identity,'files':files})
        results[seed]=draw
    return results


def load_hits(path):
    with np.load(path,allow_pickle=False) as z: return z['gold_hits']


def aggregate(cfg,ctx,draws):
    zero={f:load_hits(p) for f,p in ctx['pop']['zero_hits'].items()}
    for f in FAMILIES:
        zero[f]=np.mean([ctx['originals'][control_key(f,j)]['hits'] for j in range(ctx['counts'][f])],axis=0)
    by_draw={}
    for seed in cfg['support_seeds']:
        by_draw[seed]={}
        for weight,_ in WEIGHTS:
            for f in ('real','no_graph'):
                by_draw[seed][f'{weight}.{f}']=load_hits(ctx['pop']['matched_hits'][str(seed)][f'{f}.{weight}'])
            for f in FAMILIES:
                by_draw[seed][f'{weight}.{f}']=np.mean([draws[seed][f'{f}.p{j}.{weight}']
                                                      for j in range(ctx['counts'][f])],axis=0)
    mean={k:np.mean([by_draw[s][k] for s in cfg['support_seeds']],axis=0) for k in by_draw[cfg['support_seeds'][0]]}
    effects={'zero.real_minus_no_graph':zero['real']-zero['no_graph']}
    absolute={f'zero.{f}':h for f,h in zero.items()}
    for f in FAMILIES:
        effects[f'zero.{f}.real_minus_control']=zero['real']-zero[f]
        effects[f'zero.{f}.control_minus_no_graph']=zero[f]-zero['no_graph']
    for w,_ in WEIGHTS:
        effects[f'{w}.real_minus_no_graph']=mean[f'{w}.real']-mean[f'{w}.no_graph']
        for f in FAMILIES:
            endpoint=mean[f'{w}.real']-mean[f'{w}.{f}']
            effects[f'{w}.{f}.real_minus_control']=endpoint
            effects[f'{w}.{f}.control_minus_no_graph']=mean[f'{w}.{f}']-mean[f'{w}.no_graph']
            effects[f'{w}.{f}.descriptive_interaction']=effects[f'zero.{f}.real_minus_control']-endpoint
        for f in ('real','no_graph',*FAMILIES): absolute[f'ten.{w}.{f}']=mean[f'{w}.{f}']
    return effects,absolute,zero,by_draw


def paired(cfg,ev,effects,cohort):
    out={}
    for band in ('few_shot','frequent'):
        mask=ev.mask(band,cohort=cohort)
        points={k:ev.estimate(v,mask,True) for k,v in effects.items()}
        samples={k:[] for k in effects}
        rng=np.random.default_rng(cfg['bootstrap_seed'])
        for _ in range(cfg['bootstrap_repetitions']):
            weights=np.bincount(rng.integers(0,ev.n,ev.n),minlength=ev.n)
            for k,v in effects.items():
                value=ev.estimate(v,mask,True,weights)
                if value is not None: samples[k].append(value*100)
        out[band]={k:{'difference_pp':None if p is None else p*100,
                    'document_ci_pp':np.quantile(samples[k],[.025,.975]).tolist() if samples[k] else [None,None],
                    'bootstrap_valid':len(samples[k]),'bootstrap_requested':cfg['bootstrap_repetitions'],
                    'positive_means':('Real relative advantage decreases with support' if k.endswith('descriptive_interaction')
                                      else 'The first named recall exceeds the second'),
                    'negative_means':('Real relative advantage increases with support' if k.endswith('descriptive_interaction')
                                      else 'The first named recall is below the second'),
                    'role':'descriptive; no equivalence test, practical gate or control selection'} for k,p in points.items()}
    return out


def validated_report(cfg,encoder,population):
    manifest(cfg)
    base=Path(cfg['artifacts'])/encoder
    proof=read(base/population/'completed.json')
    require(proof['manifest_sha256']==sha(Path(cfg['artifacts'])/'manifest.json'),'Control report manifest changed')
    for path,expected in proof['files'].items(): require(sha(path)==expected,f'Control-check output changed: {path}')
    return read(base/f'reports/{population}.json')


def close_if_complete(cfg):
    base=Path(cfg['artifacts'])
    if not all((base/e/p/'completed.json').exists() for e in ('mpnet','e5') for p in ('query','fresh')): return
    hashes={}
    for e in ('mpnet','e5'):
        for p in ('query','fresh'):
            validated_report(cfg,e,p)
            path=base/e/f'reports/{p}.json'; hashes[str(path)]=sha(path)
    immutable(base/'series_complete.json',{'manifest_sha256':sha(base/'manifest.json'),'report_hashes':hashes,
        'stopping_rule':cfg['stopping_rule'],'planned_comparisons_reported':len(hashes)==4,
        'automatic_followup_authorized':False})


def run(cfg,encoder,population):
    require(encoder in ('mpnet','e5') and population in ('query','fresh'),'Unsupported stage')
    record=manifest(cfg,True)
    root=Path(cfg['artifacts']); base=root/encoder
    training={}
    if population=='fresh':
        for e in ('mpnet','e5'):
            validated_report(cfg,e,'query')
            p=root/e/'reports/query.json'; training[e]=sha(p)
        immutable(base/'evaluation_diagnostics_started.json',{'manifest_sha256':sha(root/'manifest.json'),
                                                              'query_report_hashes':training,'post_hoc':True})
    if (base/population/'completed.json').exists():
        result=validated_report(cfg,encoder,population); close_if_complete(cfg); return result
    ctx=context(cfg,record,encoder,population)
    reproduction=reproduce(cfg,ctx,encoder,population)
    require(reproduction['passed'],'Original control reproduction is required')
    draws=score_controls(cfg,ctx,encoder,population)
    effects,absolute,zero,by_draw=aggregate(cfg,ctx,draws)
    stats=paired(cfg,ctx['ev'],effects,ctx['source']['cohort'])
    comparisons={}
    for band,values in stats.items():
        comparisons[band]={w:{f:{'endpoint0':values[f'zero.{f}.real_minus_control'],
            'endpoint10':values[f'{w}.{f}.real_minus_control'],'interaction':values[f'{w}.{f}.descriptive_interaction'],
            'real_minus_no_graph':values[f'{w}.real_minus_no_graph'],
            'control_minus_no_graph':values[f'{w}.{f}.control_minus_no_graph']} for f in FAMILIES} for w,_ in WEIGHTS}
    curves=[]
    for name,h in absolute.items():
        curves.extend({'condition':name,**r} for r in ctx['ev'].summary(h,ctx['source']['cohort'])
                      if r['band'] in ('few_shot','frequent') and r['position']=='all')
    few=ctx['ev'].mask('few_shot',cohort=ctx['source']['cohort'])
    by_support={}
    for seed,values in by_draw.items():
        by_support[str(seed)]={}
        for w,_ in WEIGHTS:
            by_support[str(seed)][w]={}
            for f in FAMILIES:
                value=ctx['ev'].estimate(values[f'{w}.real']-values[f'{w}.{f}'],few,True)
                by_support[str(seed)][w][f]=None if value is None else value*100
    manifest(cfg,True)
    result={'encoder':encoder,'population':population,'manifest_sha256':sha(root/'manifest.json'),
            'comparisons':comparisons,'contrasts':stats,'absolute_curves':curves,
            'by_support_draw_few_shot_endpoint10_pp':by_support,'reproduction':reproduction,
            'known_prior_results':ctx['source']['known_prior_results'],
            'weights':cfg['weights'],'main_diagnostic_weight':'two_thirds','sensitivity_weight':'one',
            'sign_conventions':'Endpoint positive: real wins. J=zero real-minus-control minus ten real-minus-control; positive J means relative advantage declines.',
            'averaging':'Within support draw average five permutation HIT arrays; then average three support draws. No score averaging or best-seed selection.',
            'null_scope':'Unrelated control conditional on one frozen graph; shuffled control conditional on five frozen permutations.',
            'shuffled_caveat':'g_shuffled(j)=t_j+r_pi(j). On adjusted cohort columns, score=(1-beta)t_j+beta*p_j+r_pi(j), while real=(0.75-beta)t_j+0.25*n_j+beta*p_j. Assignment, target-text structure and dependencies change together; not pure relation semantics.',
            'generic_gain_caveat':'A positive control gain demonstrates a generic route to improvement; an uncertain real-minus-control difference is not equivalence and does not prove the real gain is generic.',
            'scope':'Post-hoc matched-weight diagnostics on already observed documents; no new confirmation, optimal weight or universal semantic attribution.',
            'stopping_rule':cfg['stopping_rule'],'control_winner_selected':False,'new_encoding_or_calibration':False}
    report=base/f'reports/{population}.json'
    csvout(base/f'reports/{population}_comparisons.csv',[{'encoder':encoder,'population':population,'band':b,'contrast':k,**v}
        for b,items in stats.items() for k,v in items.items()])
    csvout(base/f'reports/{population}_curves.csv',curves)
    immutable(report,result)
    files={str(p):sha(p) for p in (report,base/f'reports/{population}_comparisons.csv',base/f'reports/{population}_curves.csv',base/population/'reproduction.json')}
    for path in (base/population/'reproduction').glob('*.json'): files[str(path)]=sha(path)
    for seed in cfg['support_seeds']:
        path=base/population/f'draw_{seed}.json'; files[str(path)]=sha(path)
        files.update({v['path']:v['sha256'] for v in read(path)['files'].values()})
    immutable(base/population/'completed.json',{'manifest_sha256':sha(root/'manifest.json'),'files':files})
    close_if_complete(cfg)
    return result
