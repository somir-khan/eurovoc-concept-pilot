"""Frozen ranking evaluations, shared paired uncertainty and identity checks."""
from pathlib import Path
import numpy as np

from pilot.io import digest, npz, read, save, sha
from pilot.metrics import Evidence
from pilot.scoring import rank
from pilot.support import combine
from .assets import docs, graph_scores, lexical_scores, prototype_scores, text_scores
from .controls import FAMILIES
from .state import implementation, runtime


def token(beta):
    return f'b{round(beta * 1000):04d}'


def context(cfg, population):
    base = Path(cfg['artifacts'])
    documents = docs(cfg, population)
    data, graph = read(base / 'data/concepts.json'), read(base / 'data/graph.json')
    bound = read(base / 'pilot_binding.json')
    return Evidence(documents, data['ids'], data['frequencies'], graph), data, graph, bound


def evaluate(cfg, population):
    base = Path(cfg['artifacts'])
    ev, data, graph, bound = context(cfg, population)
    t = text_scores(cfg, population)
    lex = lexical_scores(cfg, population)
    arms = graph_scores(cfg, population, t)
    columns = np.asarray([ev.lookup[c] for c in bound['cohort']])
    cal = read(base / 'inputs/pilot_calibration.json')
    a = read(base / 'inputs/pilot_a.json')
    constant = runtime(cfg)['rrf_constant']
    source_hashes = {'population': sha(base / 'population.json'), 'binding': sha(base / 'pilot_binding.json')}
    recipes = {'implementation': implementation(), 'inputs': source_hashes}
    lexical = {}

    def hits(scores, doc_index):
        if doc_index not in lexical:
            order = rank(lex[doc_index])
            order = order[lex[doc_index, order] > 0]
            lexical[doc_index] = (order, a['lexical_weight'] / (constant + 1 + np.arange(len(order))))
        out = np.zeros(len(data['ids']), dtype=np.float64)
        dense_order = rank(scores)
        out[dense_order] += 1 / (constant + 1 + np.arange(len(dense_order)))
        ix, credit = lexical[doc_index]
        out[ix] += credit
        top = rank(out.astype(np.float32))[:200]
        return np.asarray([float(ev.lookup[c] in top) for c in ev.documents[doc_index]['gold']]), top

    def stored(key, producer):
        path = base / f'hits/{population}/{key}.npz'
        identity = digest({**recipes, 'key': key, 'documents': [(d['id'], d['text_sha256']) for d in ev.documents]})
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                if str(z['identity']) != identity or z['document_ids'].tolist() != [d['id'] for d in ev.documents]:
                    raise ValueError(f'Stale hit cache: {key}')
                return z['gold_hits']
        contributions, candidates = [], []
        for i in range(ev.n):
            h, top = hits(producer(i), i)
            contributions.extend(h)
            candidates.append(top)
        value = np.asarray(contributions, dtype=np.float64)
        npz(path, gold_hits=value, candidates200=np.asarray(candidates, dtype=np.int32),
            document_ids=np.asarray([d['id'] for d in ev.documents]), identity=np.asarray(identity))
        return value

    result = {family: {'zero': None, 'calibrated': {}, 'raw': {}, 'by_draw': {}} for family in FAMILIES}
    for family, variants in arms.items():
        zeros = [stored(f'{family}.p{j}.k0', lambda i, scores=scores: scores[i]) for j, scores in enumerate(variants)]
        result[family]['zero'] = np.mean(zeros, axis=0)
        result[family]['calibrated'][token(0)] = result[family]['zero']
        result[family]['raw'][token(0)] = result[family]['zero']
    for seed in cfg['support_seeds']:
        raw = prototype_scores(cfg, population, seed)
        calibrated = cal['slope'] * raw + cal['intercept']
        for family, variants in arms.items():
            by_draw = {}
            for beta in cfg['weights']:
                if beta == 0:
                    # Check the score identity, not just equality of aggregate recall.
                    for scores in variants:
                        td, tgd = combine(t[0], scores[0], calibrated[0], columns, 0)
                        if not np.array_equal(td, t[0]) or not np.array_equal(tgd, scores[0]):
                            raise AssertionError('Weight-zero score identity failed')
                    continue
                for mode, prototype in [('calibrated', calibrated), ('raw', raw)]:
                    if mode == 'raw' and beta != cfg['shared_weight']:
                        continue
                    values = []
                    for j, scores in enumerate(variants):
                        def produce(i, scores=scores, prototype=prototype, beta=beta):
                            _, value = combine(t[i], scores[i], prototype[i], columns, beta)
                            return value
                        key = f'{family}.p{j}.s{seed}.k10.{mode}.{token(beta)}'
                        values.append(stored(key, produce))
                    averaged = np.mean(values, axis=0)
                    result[family][mode].setdefault(token(beta), []).append(averaged)
                    if mode == 'calibrated' and beta == cfg['shared_weight']:
                        by_draw['ten'] = averaged
            result[family]['by_draw'][str(seed)] = by_draw['ten']
    for family in FAMILIES:
        for mode in ('calibrated', 'raw'):
            for beta, value in result[family][mode].items():
                if isinstance(value, list):
                    result[family][mode][beta] = np.mean(value, axis=0)
    save(base / f'reports/{population}_identity_checks.json', {
        'TD_equals_T_at_zero_weight': True, 'TGD_equals_TG_at_zero_weight': True,
        'interaction_zero_at_zero_weight': all(np.array_equal(v['zero'], v['calibrated'][token(0)]) for v in result.values()),
        'draws_independent_replicates': False, 'permutation_seeds_selected': False})
    return ev, data, graph, bound, result


def paired(cfg, ev, effect, cohort, graph=None):
    """One signed occurrence effect keeps document/endpoint/draw pairing exact."""
    mask = ev.mask('few_shot', cohort=cohort)
    point = ev.estimate(effect, mask, True)
    if point is None:
        return {'difference_pp': None, 'document_ci_pp': [None, None],
                'endpoint_family_ci_pp': [None, None], 'scope': 'no evaluated few-shot positives'}
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    draws = []
    for _ in range(cfg['bootstrap_repetitions']):
        weights = np.bincount(rng.integers(0, ev.n, ev.n), minlength=ev.n)
        value = ev.estimate(effect, mask, True, weights)
        if value is not None:
            draws.append(value * 100)
    q = np.quantile(draws, [.025, .975, .0125, .9875])
    result = {'difference_pp': point * 100, 'document_ci_pp': q[:2].tolist(),
              'endpoint_family_ci_pp': q[2:].tolist(), 'bootstrap_valid': len(draws),
              'bootstrap_requested': cfg['bootstrap_repetitions']}
    if graph is not None:
        strata = {c: str(graph['nodes'][c]['leaf']) for c in cohort}
        result.update(ev.label_contrast([(1, effect, mask, True)], strata,
                                       cfg['bootstrap_repetitions'], cfg['bootstrap_seed']))
    return result
