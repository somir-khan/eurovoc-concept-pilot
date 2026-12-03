"""E5-specific provenance, calibration and replication interpretation."""
from pathlib import Path

import numpy as np

from pilot.embeddings import model_spec
from pilot.io import REPO, digest, read, save, sha
from pilot.support import affine_fit, quantiles
from followup.assets import docs, graph_scores, prototype_scores, text_scores
from followup.prepare import prepare as prepare_population
from followup.state import binding, immutable, implementation, population, runtime


def prepare(cfg):
    """Bind the same cohort/draws/documents, with no writes to completed roots."""
    source = Path(cfg['followup_root'])
    # Require a completed run, not pasted statistics or an unfrozen partial source.
    required = ('population.json', 'pilot_binding.json', 'analysis.json', 'selection.json',
                'FRESH_SCORING_STARTED.json', 'reports/final.json')
    values = {name: read(source / name) for name in required}
    selected, final = values['selection.json'], values['reports/final.json']
    if selected['primary_comparator'] != 'shrinkage' or final['primary_comparator'] != 'shrinkage':
        raise ValueError('Completed MPNet follow-up must have the frozen shrinkage primary')
    for name, field in (('population.json', 'population_sha256'), ('pilot_binding.json', 'binding_sha256'),
                        ('selection.json', 'selection_sha256')):
        if values['analysis.json']['identity'][field] != sha(source / name):
            raise ValueError(f'Completed MPNet follow-up identity changed: {name}')
    if values['FRESH_SCORING_STARTED.json']['analysis_sha256'] != sha(source / 'analysis.json'):
        raise ValueError('Completed MPNet analysis/start identity differs')
    old_protocol = values['population.json']['protocol']
    for key in ('expected_candidates', 'expected_selection_documents', 'expected_fresh_documents',
                'expected_per_band', 'shared_weight', 'weights', 'graph_weight', 'support_seeds',
                'permutation_seeds', 'bootstrap_seed', 'bootstrap_repetitions', 'margin_pp'):
        if old_protocol[key] != cfg[key]:
            raise ValueError(f'Frozen MPNet setting changed for E5: {key}')
    prepare_population(cfg)
    base = Path(cfg['artifacts'])
    pop = population(cfg)
    old = values['population.json']
    if pop['query_ids'] != old['query_ids'] or pop['fresh_ids'] != old['fresh_ids']:
        raise ValueError('E5 must use the exact completed MPNet document populations/order')
    current = binding(cfg)
    if any(current[k] != values['pilot_binding.json'][k] for k in ('cohort', 'groups', 'structural', 'primary', 'source_hashes')):
        raise ValueError('E5 must retain the same pilot cohort/graph/support recipe')
    for name in ('concepts.json', 'graph.json', 'models.lock.json', 'source_tokenizer.json'):
        if sha(base / 'data' / name) != sha(source / 'data' / name):
            raise ValueError(f'Completed MPNet data differs: {name}')
    if selected['shared_weight'] != .5 or read(base / 'inputs/pilot_a.json')['lexical_weight'] != .5:
        raise ValueError('Shared beta and lexical weight must remain 0.5')
    record = {'source_hashes': {name: sha(source / name) for name in required},
              'recipe': model_spec(runtime(cfg), 'e5'),
              'protocol_sha256': sha(REPO / cfg['amendment']),
              'implementation': implementation(),
              'prefix_convention': 'query: on both concepts and document windows; continuity with pinned E5 pipeline',
              'normalization': 'L2 unit vectors after attention-masked mean pooling',
              'window_policy': 'unchanged frozen source-tokenizer character slices, size 256, final overlap preserved',
              'primary_comparator': 'shrinkage', 'same_documents_previously_observed_with_mpnet': True}
    immutable(base / 'e5_binding.json', record)
    validate_e5(cfg, require_calibration=False)
    return {'population_frozen': True, 'cohort_concepts': len(current['cohort']),
            'fresh_documents': len(pop['fresh_ids']), 'prefix_frozen_before_encoding': True}


def validate_e5(cfg, require_calibration=True):
    binding(cfg)
    base = Path(cfg['artifacts'])
    bound = read(base / 'e5_binding.json')
    if bound['implementation'] != implementation() or bound['protocol_sha256'] != sha(REPO / cfg['amendment']):
        raise ValueError('E5 code/protocol changed after preparation; use a new root')
    actual = model_spec(runtime(cfg), 'e5')
    if any(actual.get(k) != v for k, v in cfg['e5_recipe'].items()) or actual != bound['recipe']:
        raise ValueError('E5 model revision/prefix/pooling/limit changed')
    for name, expected in bound['source_hashes'].items():
        if sha(Path(cfg['followup_root']) / name) != expected:
            raise ValueError(f'Completed MPNet follow-up input changed: {name}')
    if require_calibration:
        from .cache import validate_receipt
        validate_receipt(cfg)
        cal = read(base / 'calibration.json')
        expected = {'implementation': implementation(), 'e5_binding': sha(base / 'e5_binding.json'),
                    'population': sha(base / 'population.json'), 'receipt': sha(base / 'encoding_receipt.json')}
        if cal['identity'] != expected:
            raise ValueError('E5 calibration inputs changed')


def calibrate(cfg):
    validate_e5(cfg, require_calibration=False)
    from .cache import validate_receipt
    validate_receipt(cfg)
    base = Path(cfg['artifacts'])
    if (base / 'analysis.json').exists() or (base / 'FRESH_SCORING_STARTED.json').exists():
        raise ValueError('E5 calibration must precede analysis freeze and evaluation')
    if (base / 'calibration.json').exists():
        validate_e5(cfg)
        return read(base / 'calibration.json')
    documents = docs(cfg, 'query')
    data = read(base / 'data/concepts.json')
    cohort = binding(cfg)['cohort']
    lookup = {c: i for i, c in enumerate(data['ids'])}
    columns = [lookup[c] for c in cohort]
    text = text_scores(cfg, 'query')
    graph = graph_scores(cfg, 'query', text)['real'][0]
    nongold = np.asarray([[c not in d['gold'] for c in cohort] for d in documents])
    text_blocks, prototype_blocks, reports = [], [], []
    for k in (1, 5, 10):
        p = np.concatenate([np.asarray(prototype_scores(cfg, 'query', seed, k))[nongold]
                            for seed in cfg['support_seeds']])
        t = np.tile(np.asarray(text[:, columns])[nongold], len(cfg['support_seeds']))
        text_blocks.append(t)
        prototype_blocks.append(p)
        reports.append({'k': k, 'text': quantiles(t), 'prototype': quantiles(p),
                        'graph': quantiles(np.asarray(graph[:, columns])[nongold])})
    cal = affine_fit(text_blocks, prototype_blocks)
    cal.update(pair_sampling='all nongold pseudo-query/cohort pairs; equal support-level weight',
               fit_support_source='training_fit_partition_only', query_ids=[d['id'] for d in documents],
               encoder='e5', identity={'implementation': implementation(), 'e5_binding': sha(base / 'e5_binding.json'),
                                      'population': sha(base / 'population.json'), 'receipt': sha(base / 'encoding_receipt.json')})
    for report, p in zip(reports, prototype_blocks):
        report['calibrated_prototype'] = quantiles(cal['slope'] * p + cal['intercept'])
    immutable(base / 'calibration.json', cal)
    immutable(base / 'reports/e5_training_score_distributions.json', reports)
    return cal


def freeze_inputs(cfg):
    base = Path(cfg['artifacts'])
    return {name: sha(base / name) for name in ('e5_binding.json', 'calibration.json', 'encoding_receipt.json',
                'reports/cache_audit_before_encoding.json', 'reports/pre_outcome_cost.json')}


def cost(cfg):
    base = Path(cfg['artifacts'])
    audit = read(base / 'reports/cache_audit_before_encoding.json')
    result = {'encoder': 'e5', 'populations': audit['summary'],
              'new_encoding_windows': sum(v.get('missing_windows256', 0) for v in audit['summary'].values()),
              'query_cohort_only_supports': True, 'audit_sha256': sha(base / 'reports/cache_audit_before_encoding.json'),
              'fresh_dense_matrix_bytes': cfg['expected_fresh_documents'] * cfg['expected_candidates'] * 4,
              'runtime_estimate': 'Measure site throughput; counts do not establish runtime',
              'scope': 'pre-E5-outcome estimate; MPNet outcomes on these documents are already known'}
    immutable(base / 'reports/pre_outcome_cost.json', result)
    return result


def replication(primary, endpoint0, endpoint10, margin=1.):
    point = primary['difference_pp']
    lo, hi = primary['document_ci_pp']
    positive = point is not None and point >= margin and lo is not None and lo > 0
    reversal = (endpoint0[0] is not None and endpoint10[1] is not None
                and endpoint0[0] > 0 and endpoint10[1] < 0)
    opposite = point is not None and point <= -margin and hi is not None and hi < 0
    return {'positive_interaction_replication': bool(positive),
            'full_endpoint_pattern_replication': bool(positive and reversal),
            'supported_opposite_interaction': bool(opposite),
            'interpretation': ('interaction and endpoint reversal replicate' if positive and reversal else
                               'interaction replicates; endpoint reversal not fully established' if positive else
                               'supported opposite interaction; MPNet direction does not replicate' if opposite else
                               'replication not established; distinguish effect size from uncertainty'),
            'same_evaluation_documents': True, 'independent_document_confirmation': False,
            'secondary_controls_are_not_additional_primary_gates': True,
            'interval_not_required_to_clear_practical_margin': True}
