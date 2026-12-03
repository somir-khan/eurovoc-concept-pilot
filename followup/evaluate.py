"""Frozen ranking evaluations, shared paired uncertainty and identity checks."""
from pathlib import Path
import numpy as np

from pilot.io import digest, npz, read, save, sha
from pilot.metrics import Evidence
from pilot.scoring import rank
from pilot.support import combine
from .assets import docs, graph_scores, lexical_scores, prototype_scores, text_scores
from .controls import COMPARATORS, FAMILIES
from .state import implementation, runtime


def token(beta):
    return f'b{round(beta * 1000):04d}'


def context(cfg, population):
    base = Path(cfg['artifacts'])
    documents = docs(cfg, population)
    data, graph = read(base / 'data/concepts.json'), read(base / 'data/graph.json')
    bound = read(base / 'pilot_binding.json')
    return Evidence(documents, data['ids'], data['frequencies'], graph), data, graph, bound


def verify_zero_weight(ev, text, arms, prototype, columns, zero_hits, score_hits, seed):
    """Execute combine and ranking for every document/variant using one fixed draw."""
    reference = zero_hits['no_graph'][0]
    checked, actual, text_actual, records = {}, {}, {}, []
    for family, variants in arms.items():
        graph_variants, text_variants = [], []
        for j, scores in enumerate(variants):
            counts = dict(score_td=0, score_tgd=0, hit_td=0, hit_tgd=0)
            failures, td_hits, tgd_hits, offset = [], [], [], 0
            for i, document in enumerate(ev.documents):
                td, tgd = combine(text[i], scores[i], prototype[i], columns, 0)
                h_td, _ = score_hits(td, i)
                h_tgd, _ = score_hits(tgd, i)
                stop = offset + len(document['gold'])
                matches = {
                    'score_td': np.array_equal(td, text[i]),
                    'score_tgd': np.array_equal(tgd, scores[i]),
                    'hit_td': np.array_equal(h_td, reference[offset:stop]),
                    'hit_tgd': np.array_equal(h_tgd, zero_hits[family][j][offset:stop]),
                }
                for key, matched in matches.items():
                    counts[key] += int(not matched)
                if not all(matches.values()) and len(failures) < 10:
                    failures.append(document['id'])
                td_hits.extend(h_td)
                tgd_hits.extend(h_tgd)
                offset = stop
            text_variants.append(np.asarray(td_hits, dtype=np.float64))
            graph_variants.append(np.asarray(tgd_hits, dtype=np.float64))
            records.append({'family': family, 'variant': j, 'documents_checked': ev.n,
                            'gold_occurrences_checked': offset, 'mismatch_documents': counts,
                            'first_failing_document_ids': failures})
        actual[family] = np.mean(graph_variants, axis=0)
        text_actual[family] = np.mean(text_variants, axis=0)
        checked[family] = graph_variants
    tolerance = 1e-12
    interactions, comparative = {}, {}
    for family in arms:
        before = np.mean(zero_hits[family], axis=0) - reference
        after = actual[family] - text_actual[family]
        effect = before - after
        maximum = float(np.max(np.abs(effect))) if effect.size else 0.0
        interactions[family] = {'maximum_absolute_occurrence_effect': maximum,
                                'verified_zero': maximum <= tolerance}
    for control in COMPARATORS:
        before = np.mean(zero_hits['real'], axis=0) - np.mean(zero_hits[control], axis=0)
        after = actual['real'] - actual[control]
        effect = before - after
        maximum = float(np.max(np.abs(effect))) if effect.size else 0.0
        comparative[control] = {'maximum_absolute_occurrence_effect': maximum,
                                'verified_zero': maximum <= tolerance}
    report = {
        'verification_support_seed': seed,
        'scope': 'all documents and variants; calibrated prototype from one fixed draw; no cached verification shortcut',
        'documents_per_variant': ev.n,
        'variants_checked': len(records),
        'TD_equals_T_at_zero_weight': all(r['mismatch_documents']['score_td'] == 0 for r in records),
        'TGD_equals_TG_at_zero_weight': all(r['mismatch_documents']['score_tgd'] == 0 for r in records),
        'TD_hits_equal_T_at_zero_weight': all(r['mismatch_documents']['hit_td'] == 0 for r in records),
        'TGD_hits_equal_TG_at_zero_weight': all(r['mismatch_documents']['hit_tgd'] == 0 for r in records),
        'interaction_zero_at_zero_weight': all(v['verified_zero'] for v in interactions.values()),
        'comparative_interaction_zero_at_zero_weight': all(v['verified_zero'] for v in comparative.values()),
        'interaction_tolerance': tolerance, 'per_family_interactions': interactions,
        'comparative_interactions': comparative, 'per_variant': records,
        'protocol_notes': 'Support draws are not independent replications; permutation seeds are averaged, not selected.',
    }
    return actual, checked, report


def evaluate(cfg, population):
    base = Path(cfg['artifacts'])
    ev, data, graph, bound = context(cfg, population)
    t = text_scores(cfg, population)
    lex = lexical_scores(cfg, population)
    arms = graph_scores(cfg, population, t)
    columns = np.asarray([ev.lookup[c] for c in bound['cohort']])
    cal = read(base / ('calibration.json' if cfg.get('encoder') == 'e5' else 'inputs/pilot_calibration.json'))
    a = read(base / 'inputs/pilot_a.json')
    constant = runtime(cfg)['rrf_constant']
    source_hashes = {'population': sha(base / 'population.json'), 'binding': sha(base / 'pilot_binding.json')}
    recipes = {'implementation': implementation(), 'inputs': source_hashes, 'calibration': digest(cal)}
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
    zero_hits = {}
    for family, variants in arms.items():
        zeros = [stored(f'{family}.p{j}.k0', lambda i, scores=scores: scores[i]) for j, scores in enumerate(variants)]
        zero_hits[family] = zeros
        result[family]['zero'] = np.mean(zeros, axis=0)
    verification_seed = cfg['support_seeds'][0]
    first_raw = prototype_scores(cfg, population, verification_seed)
    first_calibrated = cal['slope'] * first_raw + cal['intercept']
    verified, variants, identity_report = verify_zero_weight(
        ev, t, arms, first_calibrated, columns, zero_hits, hits, verification_seed)
    save(base / f'reports/{population}_identity_checks.json', identity_report)
    checks = ('TD_equals_T_at_zero_weight', 'TGD_equals_TG_at_zero_weight',
              'TD_hits_equal_T_at_zero_weight', 'TGD_hits_equal_TG_at_zero_weight',
              'interaction_zero_at_zero_weight', 'comparative_interaction_zero_at_zero_weight')
    if not all(identity_report[key] for key in checks):
        raise AssertionError('Weight-zero identity verification failed; see saved identity report')
    for family in FAMILIES:
        for j, value in enumerate(variants[family]):
            npz(base / f'hits/{population}/{family}.p{j}.k10.b0000.verified.npz',
                gold_hits=value, document_ids=np.asarray([d['id'] for d in ev.documents]),
                verification_support_seed=np.asarray(verification_seed))
        result[family]['calibrated'][token(0)] = verified[family]
        result[family]['raw'][token(0)] = verified[family].copy()
    for seed in cfg['support_seeds']:
        raw = first_raw if seed == verification_seed else prototype_scores(cfg, population, seed)
        calibrated = cal['slope'] * raw + cal['intercept']
        for family, variants in arms.items():
            by_draw = {}
            for beta in cfg['weights']:
                if beta == 0:
                    # Already evaluated independently for every document and variant.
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
