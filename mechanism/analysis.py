"""CPU-only matched-weight rankings and paired descriptive mechanism reports."""
from fractions import Fraction
from pathlib import Path

import numpy as np

from pilot.io import csvout, digest, npz, read, rows, sha
from pilot.metrics import Evidence
from pilot.scoring import rank
from .source import hit_key, require
from .state import immutable, manifest


MATCHES=(('half',.5,'two_thirds',Fraction(2,3)),('three_quarters',.75,'one',Fraction(1,1)))


def combine(text, graph, prototype, columns, beta):
    out=np.array(graph,copy=True)
    out[columns] += float(beta)*(prototype-text[columns])
    return out


def uniform(text):
    return .75*text+.25*np.mean(text)


class Ranker:
    """Same positive-match lexical RRF, float32 fusion and stable ordering as the sources."""
    def __init__(self, lexical, constant=60, weight=.5, budget=200):
        self.n=len(lexical)
        order=rank(lexical)
        self.lex=order[lexical[order]>0]
        self.credit=weight/(constant+1+np.arange(len(self.lex)))
        self.dense_credit=1/(constant+1+np.arange(self.n))
        self.budget=budget

    def top(self, scores):
        order=rank(scores)
        fused=np.zeros(self.n,dtype=np.float64)
        fused[order]+=self.dense_credit
        fused[self.lex]+=self.credit
        return rank(fused.astype(np.float32))[:self.budget],order


def membership(top, gold):
    return np.isin(gold,top).astype(np.float64)


def load_source_hits(source, population):
    values={}
    for key,path in source['populations'][population]['hits'].items():
        with np.load(path,allow_pickle=False) as z:
            values[key]={'hits':z['gold_hits'],'candidates':z['candidates200']}
    return values


def verify_original(key, hits, top, originals, start, stop, doc_index):
    expected=originals[key]
    if not (np.array_equal(hits,expected['hits'][start:stop]) and
            np.array_equal(top,expected['candidates'][doc_index])):
        raise ValueError(f'Original frozen ranking/hits do not reproduce: {key}, document index {doc_index}')


def comparison_audit():
    return {'documents':0,'max_score_identity_error':0.,'score_identity_over_tolerance':0,
            'dense_order_mismatch_documents':0,'fused_order_mismatch_documents':0,
            'fused_membership_mismatch_documents':0,'tie_documents_among_mismatches':0,
            'near_tie_documents_among_mismatches':0,'first_mismatching_document_ids':[]}


def algebra_audit(audit, document, text, prototype, columns, beta, gamma,
                  matched, uniform_scores, matched_top, uniform_top, matched_order, uniform_order, tolerance):
    reconstructed=.75*matched+.25*np.mean(text)
    error=float(np.max(np.abs(uniform_scores-reconstructed)))
    dense_bad=not np.array_equal(matched_order,uniform_order)
    fused_bad=not np.array_equal(matched_top,uniform_top)
    audit['documents']+=1
    audit['max_score_identity_error']=max(audit['max_score_identity_error'],error)
    audit['score_identity_over_tolerance']+=int(error>tolerance)
    audit['dense_order_mismatch_documents']+=int(dense_bad)
    audit['fused_order_mismatch_documents']+=int(fused_bad)
    audit['fused_membership_mismatch_documents']+=int(set(matched_top)!=set(uniform_top))
    if dense_bad or fused_bad:
        gaps=-np.diff(matched[matched_order])
        audit['tie_documents_among_mismatches']+=int(np.any(gaps==0))
        audit['near_tie_documents_among_mismatches']+=int(np.any(gaps<=tolerance/.75))
        if len(audit['first_mismatching_document_ids'])<12:
            audit['first_mismatching_document_ids'].append(document['id'])


def mask_audit():
    return {'documents':0,'max_score_change_on_connected':0.,'documents_with_list_changes':0,
            **{f'{change}_{group}':0 for change in ('candidate_entries','candidate_exits','gold_recovered','gold_lost')
               for group in ('empty','nonempty')}}


def add_mask(audit, masked, uniform_scores, masked_top, uniform_top, gold, empty):
    audit['documents']+=1
    audit['max_score_change_on_connected']=max(audit['max_score_change_on_connected'],
        float(np.max(np.abs(masked[~empty]-uniform_scores[~empty]))) if (~empty).any() else 0.)
    entries=set(masked_top)-set(uniform_top)
    exits=set(uniform_top)-set(masked_top)
    audit['documents_with_list_changes']+=int(bool(entries or exits))
    gold=set(gold)
    for change,indices in (('candidate_entries',entries),('candidate_exits',exits),
                           ('gold_recovered',entries & gold),('gold_lost',exits & gold)):
        for j in indices:
            audit[f'{change}_{"empty" if empty[j] else "nonempty"}']+=1


def scored_population(cfg, record, encoder, population):
    source=record['sources'][encoder]
    documents=list(rows(source['populations'][population]['documents']))
    data,graph=read(source['data']),read(source['graph'])
    ev=Evidence(documents,data['ids'],data['frequencies'],graph)
    columns=np.asarray([ev.lookup[c] for c in source['cohort']])
    empty=np.asarray([not graph['neighbours']['all'][c] for c in data['ids']])
    matrices={k:np.load(v['path'],mmap_mode='r',allow_pickle=False)
              for k,v in source['populations'][population]['matrices'].items()}
    cal=read(source['calibration'])
    originals=load_source_hits(source,population)
    base=Path(cfg['artifacts'])/encoder/population
    run_identity=digest({'manifest':sha(Path(cfg['artifacts'])/'manifest.json'),
                         'encoder':encoder,'population':population})
    offsets=np.concatenate(([0],np.cumsum([len(d['gold']) for d in documents])))
    gold_columns=[np.asarray([ev.lookup[c] for c in d['gold']]) for d in documents]
    algebra_zero, mask_zero=comparison_audit(),mask_audit()
    # Reproduce all three original zero-support rankings, including every gold occurrence.
    for i,d in enumerate(documents):
        t=matrices['text'][i]
        rk=Ranker(matrices['lexical'][i],cfg['rrf_constant'],cfg['lexical_weight'])
        tops={}
        for family,score in (('no_graph',t),('real',matrices['real'][i]),('shrinkage',matrices['shrinkage'][i])):
            top,order=rk.top(score)
            verify_original(hit_key(family),membership(top,gold_columns[i]),top,originals,offsets[i],offsets[i+1],i)
            tops[family]=(top,order)
        u=uniform(t)
        ut,uo=rk.top(u)
        algebra_audit(algebra_zero,d,t,None,columns,0,0,t,u,tops['no_graph'][0],ut,tops['no_graph'][1],uo,cfg['score_identity_atol'])
        add_mask(mask_zero,matrices['shrinkage'][i],u,tops['shrinkage'][0],ut,gold_columns[i],empty)
    results={}
    reports={}
    for seed in cfg['support_seeds']:
        checkpoint=base/f'draw_{seed}.json'
        identity=digest({'run':run_identity,'seed':seed,'weights':cfg['weights']})
        if checkpoint.exists():
            saved=read(checkpoint)
            require(saved['identity']==identity,'Mechanism draw identity changed')
            draw={}
            for name,info in saved['files'].items():
                require(sha(info['path'])==info['sha256'],'Mechanism draw cache bytes changed')
                with np.load(info['path'],allow_pickle=False) as z:
                    require(str(z['identity'])==identity and z['document_ids'].tolist()==[d['id'] for d in documents],
                            'Mechanism cached hit order differs')
                    draw[name]=z['gold_hits']
            results[seed]=draw
            reports[str(seed)]=saved['audits']
            continue
        raw=matrices[f'prototype.{seed}']
        names=[f'{family}.{name}' for _,_,name,_ in MATCHES for family in ('no_graph','real','uniform')]
        draw={name:np.zeros(len(ev.doc),dtype=np.float64) for name in names}
        candidates={name:np.empty((ev.n,200),dtype=np.int32) for name in names}
        audits={old:{'algebra':comparison_audit(),'mask':mask_audit()} for old,_,_,_ in MATCHES}
        for i,d in enumerate(documents):
            t,g,s=matrices['text'][i],matrices['real'][i],matrices['shrinkage'][i]
            p=cal['slope']*raw[i]+cal['intercept']
            rk=Ranker(matrices['lexical'][i],cfg['rrf_constant'],cfg['lexical_weight'])
            for old,beta,name,gamma in MATCHES:
                old_top={}
                old_scores={}
                for family,score in (('no_graph',t),('real',g),('shrinkage',s)):
                    scores=combine(t,score,p,columns,beta)
                    top,_=rk.top(scores)
                    verify_original(hit_key(family,seed,beta),membership(top,gold_columns[i]),top,originals,offsets[i],offsets[i+1],i)
                    old_top[family]=top
                    old_scores[family]=scores
                scored={
                    'no_graph':combine(t,t,p,columns,gamma),
                    'real':combine(t,g,p,columns,gamma),
                    'uniform':combine(t,uniform(t),p,columns,beta),
                }
                tops,orders={},{}
                for family,scores in scored.items():
                    top,order=rk.top(scores)
                    key=f'{family}.{name}'
                    draw[key][offsets[i]:offsets[i+1]]=membership(top,gold_columns[i])
                    candidates[key][i]=top
                    tops[family],orders[family]=top,order
                algebra_audit(audits[old]['algebra'],d,t,p,columns,beta,gamma,
                    scored['no_graph'],scored['uniform'],tops['no_graph'],tops['uniform'],
                    orders['no_graph'],orders['uniform'],cfg['score_identity_atol'])
                add_mask(audits[old]['mask'],old_scores['shrinkage'],scored['uniform'],
                         old_top['shrinkage'],tops['uniform'],gold_columns[i],empty)
            if (i+1)%100==0:
                print(f'mechanism {encoder}/{population}/seed{seed}: {i+1}/{ev.n}',flush=True)
        files={}
        for name in names:
            path=base/f'hits/{name}.{seed}.npz'
            npz(path,gold_hits=draw[name],candidates200=candidates[name],
                document_ids=np.asarray([d['id'] for d in documents]),identity=np.asarray(identity))
            files[name]={'path':str(path),'sha256':sha(path)}
        saved={'identity':identity,'files':files,'audits':audits,
               'original_rankings_reproduced_for_all_documents':True}
        immutable(checkpoint,saved)
        results[seed]=draw
        reports[str(seed)]=audits
    return ev,source,originals,results,{'zero':{'algebra':algebra_zero,'mask':mask_zero},'by_draw':reports}


def contrast_effects(cfg,originals,draws):
    seeds=cfg['support_seeds']
    mean_new={name:np.mean([draws[s][name] for s in seeds],axis=0) for name in draws[seeds[0]]}
    zero={f:originals[hit_key(f)]['hits'] for f in ('no_graph','real','shrinkage')}
    effects={'zero.real_minus_no_graph':zero['real']-zero['no_graph'],
             'zero.shrinkage_minus_no_graph':zero['shrinkage']-zero['no_graph']}
    absolute={f'zero.{f}':h for f,h in zero.items()}
    closures={}
    for old,beta,name,gamma in MATCHES:
        old_hits={f:np.mean([originals[hit_key(f,s,beta)]['hits'] for s in seeds],axis=0)
                  for f in ('no_graph','real','shrinkage')}
        n,r,u=(mean_new[f'{f}.{name}'] for f in ('no_graph','real','uniform'))
        b={
            'B.total_shrinkage_gain':old_hits['shrinkage']-old_hits['no_graph'],
            'B.prototype_reweight_gain':n-old_hits['no_graph'],
            'B.remaining_shrinkage_minus_matched':old_hits['shrinkage']-n,
            'B.mask_component':old_hits['shrinkage']-u,
            'B.numeric_component':u-n,
            'C1.original_real_minus_matched_no_graph':old_hits['real']-n,
            'C1.descriptive_interaction':effects['zero.real_minus_no_graph']-(old_hits['real']-n),
            'C2.same_weight_real_minus_no_graph':r-n,
            'C2.descriptive_interaction':effects['zero.real_minus_no_graph']-(r-n),
            'C2.real_weight_change':r-old_hits['real'],
            'D.original_real_minus_original_shrinkage':old_hits['real']-old_hits['shrinkage'],
            'D.matched_real_minus_original_shrinkage':r-old_hits['shrinkage'],
        }
        effects.update({f'{old}.{key}':value for key,value in b.items()})
        for family,h in old_hits.items(): absolute[f'ten.original_{old}.{family}']=h
        for family,h in (('no_graph',n),('real',r),('uniform',u)):
            absolute[f'ten.matched_{name}.{family}']=h
        c1=b['B.total_shrinkage_gain']-b['B.prototype_reweight_gain']-b['B.remaining_shrinkage_minus_matched']
        c2=b['B.remaining_shrinkage_minus_matched']-b['B.mask_component']-b['B.numeric_component']
        c3=b['D.original_real_minus_original_shrinkage']-(-b['C2.real_weight_change']+
            b['C2.same_weight_real_minus_no_graph']-b['B.remaining_shrinkage_minus_matched'])
        c4=b['D.matched_real_minus_original_shrinkage']-(b['C2.same_weight_real_minus_no_graph']-
            b['B.remaining_shrinkage_minus_matched'])
        c5=(b['D.matched_real_minus_original_shrinkage']-b['D.original_real_minus_original_shrinkage']-
            b['C2.real_weight_change'])
        closures[old]={'maximum_occurrence_decomposition_error':float(np.max(np.abs(c1))),
                       'maximum_occurrence_mask_numeric_error':float(np.max(np.abs(c2))),
                       'maximum_occurrence_original_deficit_three_term_error':float(np.max(np.abs(c3))),
                       'maximum_occurrence_matched_deficit_error':float(np.max(np.abs(c4))),
                       'maximum_occurrence_deficit_change_error':float(np.max(np.abs(c5)))}
        require(max(closures[old].values())<=1e-12,'Mechanism decomposition failed')
    return effects,absolute,closures


def contrast_signs(name):
    """Definitions accompany JSON and CSV estimates, including both interaction signs."""
    key=name.split('.',1)[1] if name.startswith(('half.','three_quarters.')) else name
    formulas={
        'zero.real_minus_no_graph':'R(G,0)-R(N,0)',
        'zero.shrinkage_minus_no_graph':'R(S,0)-R(N,0)',
        'B.total_shrinkage_gain':'R(S_beta,10)-R(N_beta,10)',
        'B.prototype_reweight_gain':'R(N_gamma,10)-R(N_beta,10)',
        'B.remaining_shrinkage_minus_matched':'R(S_beta,10)-R(N_gamma,10)',
        'B.mask_component':'R(S_beta,10)-R(U_beta,10)',
        'B.numeric_component':'R(U_beta,10)-R(N_gamma,10)',
        'C1.original_real_minus_matched_no_graph':'R(G_beta,10)-R(N_gamma,10)',
        'C1.descriptive_interaction':'[R(G,0)-R(N,0)]-[R(G_beta,10)-R(N_gamma,10)]',
        'C2.same_weight_real_minus_no_graph':'R(G_gamma,10)-R(N_gamma,10)',
        'C2.descriptive_interaction':'[R(G,0)-R(N,0)]-[R(G_gamma,10)-R(N_gamma,10)]',
        'C2.real_weight_change':'R(G_gamma,10)-R(G_beta,10)',
        'D.original_real_minus_original_shrinkage':'R(G_beta,10)-R(S_beta,10)',
        'D.matched_real_minus_original_shrinkage':'R(G_gamma,10)-R(S_beta,10)',
    }
    if key.endswith('.descriptive_interaction'):
        positive='Real advantage over the specified no-graph comparator decreases from zero to ten supports'
        negative='Real advantage over the specified no-graph comparator increases from zero to ten supports'
    elif key.startswith('D.'):
        positive='Real recall exceeds original shrinkage recall; negative values denote a real deficit'
        negative='Real recall is below original shrinkage recall'
    elif key=='C2.real_weight_change':
        positive='Raising real beta increases its ten-support recall'
        negative='Raising real beta decreases its ten-support recall'
    else:
        positive='The first named recall exceeds the second named recall'
        negative='The first named recall is below the second named recall'
    return {'definition':formulas[key],'positive_means':positive,'negative_means':negative}


def paired_reports(cfg, ev, effects, cohort):
    """One set of document resamples shared across all contrasts and both bands."""
    masks={b:ev.mask(b,cohort=cohort) for b in ('few_shot','frequent')}
    result={}
    for band,mask in masks.items():
        points={name:ev.estimate(value,mask,True) for name,value in effects.items()}
        samples={name:[] for name in effects}
        rng=np.random.default_rng(cfg['bootstrap_seed'])
        for _ in range(cfg['bootstrap_repetitions']):
            w=np.bincount(rng.integers(0,ev.n,ev.n),minlength=ev.n)
            for name,value in effects.items():
                estimate=ev.estimate(value,mask,True,w)
                if estimate is not None: samples[name].append(100*estimate)
        result[band]={name:{'difference_pp':None if point is None else 100*point,
                    'document_ci_pp':np.quantile(samples[name],[.025,.975]).tolist() if samples[name] else [None,None],
                    'bootstrap_valid':len(samples[name]),'bootstrap_requested':cfg['bootstrap_repetitions'],
                    **contrast_signs(name),
                    'role':'descriptive; no equivalence or confirmatory threshold'}
                      for name,point in points.items()}
    return result


def run(cfg, encoder, population):
    require(encoder in ('mpnet','e5') and population in ('query','fresh'),'Unsupported mechanism population/encoder')
    record=manifest(cfg,True)
    base=Path(cfg['artifacts'])
    training={}
    if population=='fresh':
        for e in ('mpnet','e5'):
            p=base/e/'reports/query.json'
            result=validated_report(cfg,e,'query')
            require(result['manifest_sha256']==sha(base/'manifest.json') and result['encoder']==e,
                    'Both unchanged training reports are required before evaluation diagnostics')
            training[e]=sha(p)
        immutable(base/encoder/'evaluation_diagnostics_started.json',
                  {'manifest_sha256':sha(base/'manifest.json'),'training_report_hashes':training,
                   'role':'post-result descriptive analysis of already observed documents'})
    report_path=base/encoder/f'reports/{population}.json'
    if report_path.exists() and (base/encoder/population/'completed.json').exists():
        return validated_report(cfg,encoder,population)
    ev,source,originals,draws,audits=scored_population(cfg,record,encoder,population)
    effects,absolute,closures=contrast_effects(cfg,originals,draws)
    reports=paired_reports(cfg,ev,effects,source['cohort'])
    curves=[]
    for name,hits in absolute.items():
        curves.extend({'condition':name,**row} for row in ev.summary(hits,source['cohort'])
                      if row['band'] in ('few_shot','frequent') and row['position']=='all')
    mask=ev.mask('few_shot',cohort=source['cohort'])
    by_draw={}
    by_draw_closures={}
    for seed in cfg['support_seeds']:
        values,_,checks=contrast_effects({**cfg,'support_seeds':[seed]},originals,{seed:draws[seed]})
        by_draw[str(seed)]={n:(None if ev.estimate(h,mask,True) is None else 100*ev.estimate(h,mask,True))
                            for n,h in values.items()}
        by_draw_closures[str(seed)]=checks
    manifest(cfg,True)  # Reject changed source bytes before publishing a report.
    result={'encoder':encoder,'population':population,'manifest_sha256':sha(base/'manifest.json'),
            'contrasts':reports,'algebra_and_mask_audits':audits,'decomposition_checks':closures,
            'by_support_draw_few_shot_pp':by_draw,'by_support_draw_decomposition_checks':by_draw_closures,
            'absolute_curves':curves,
            'sign_conventions':{
                'interactions':'Positive = real relative advantage falls with support; negative = it grows. Neither sign alone describes real absolute benefit.',
                'direct_deficits':'Signed real-minus-original-shrinkage recall: negative = real loses; positive = real wins. Original shrinkage beta remains fixed.',
                'beta_gamma':'beta is 0.5 or 0.75; gamma is respectively exact 2/3 or 1',
            },
            'deficit_decomposition':{
                'original':'D.original = -C2.real_weight_change + C2.same_weight_real_minus_no_graph - B.remaining_shrinkage_minus_matched',
                'matched':'D.matched = C2.same_weight_real_minus_no_graph - B.remaining_shrinkage_minus_matched',
                'change':'D.matched - D.original = C2.real_weight_change',
                'closure_scope':'Occurrence-level checks on draw-averaged hits and each individual support draw; tolerance 1e-12',
                'uncertainty':'Direct deficits are bootstrapped from paired occurrence effects, not from interval endpoints',
            },
            'weights':{'half':{'original':.5,'matched_fraction':[2,3]},
                       'three_quarters':{'original':.75,'matched_fraction':[1,1]}},
            'original_baselines_reproduced':True,'empty_neighbour_concepts':source['empty_neighbour_concepts'],
            'mask_audit_direction':'original masked shrinkage relative to uniform shrinkage; counts cover all document gold labels, not only the cohort; per draw',
            'scope':'post-result mechanism diagnostics on frozen scores; no new confirmation or optimal-weight claim',
            'beta_one_real_is_convex_mixture':False,'source_runs_modified':False,
            'support_draws_are_independent_replications':False,'new_calibration_or_encoding':False}
    csvout(base/encoder/f'reports/{population}_absolute_curves.csv',curves)
    flat=[{'encoder':encoder,'population':population,'band':band,'contrast':name,**stats}
          for band,items in reports.items() for name,stats in items.items()]
    csvout(base/encoder/f'reports/{population}_contrasts.csv',flat)
    immutable(report_path,result)
    proof={'manifest_sha256':sha(base/'manifest.json'),
           'files':{str(p):sha(p) for p in [report_path,
                    base/encoder/f'reports/{population}_absolute_curves.csv',
                    base/encoder/f'reports/{population}_contrasts.csv',
                    *[base/encoder/population/f'draw_{s}.json' for s in cfg['support_seeds']]]}}
    for seed in cfg['support_seeds']:
        checkpoint=read(base/encoder/population/f'draw_{seed}.json')
        proof['files'].update({v['path']:v['sha256'] for v in checkpoint['files'].values()})
    immutable(base/encoder/population/'completed.json',proof)
    return result


def validated_report(cfg, encoder, population):
    manifest(cfg)
    base=Path(cfg['artifacts'])
    proof=read(base/encoder/population/'completed.json')
    require(proof['manifest_sha256']==sha(base/'manifest.json'),'Mechanism completion identity changed')
    for path,expected in proof['files'].items():
        require(sha(path)==expected,f'Mechanism output changed: {path}')
    return read(base/encoder/f'reports/{population}.json')
