"""Training-only selection followed by one frozen fresh-document confirmation."""
from pathlib import Path
import subprocess
import numpy as np

from pilot.io import REPO, csvout, digest, read, save, sha
from .controls import COMPARATORS, FAMILIES
from .evaluate import evaluate, paired, token
from .state import analysis, binding, immutable, implementation, population, protocol


def endpoint_interpretation(e0, e10):
    if None in e0 + e10:
        return 'endpoint attribution unresolved because coverage is absent'
    if (e0[0] > 0 and e10[1] < 0) or (e10[0] > 0 and e0[1] < 0):
        return 'endpoint reversal; investigate changing relative performance, not overall graph superiority'
    if e0[1] < 0 and e10[1] < 0:
        return 'real graph loses at both endpoints; investigate generic/adverse ranking effects'
    if e0[1] < 0 or e10[1] < 0:
        return 'real graph loses at one endpoint and the other is unresolved; incremental value is not established'
    if e0[0] > 0 or e10[0] > 0:
        return 'incremental value supported at an endpoint under the selected control; attribution remains conditional'
    return 'endpoint value unresolved; a supported interaction does not establish graph superiority'


def select(cfg):
    base = Path(cfg['artifacts'])
    binding(cfg)
    if cfg.get('encoder') == 'e5':
        from e5.pipeline import validate_e5
        validate_e5(cfg)
    if (base / 'FRESH_SCORING_STARTED.json').exists():
        raise ValueError('No training selection after fresh scoring')
    if (base / 'analysis.json').exists():
        analysis(cfg)
        return read(base / 'selection.json')
    if not (base / 'reports/pre_outcome_cost.json').exists():
        raise ValueError('Record the pre-outcome encoding cost before selection')
    ev, _, graph, bound, hits = evaluate(cfg, 'query')
    mask = ev.mask('few_shot', cohort=bound['cohort'])
    candidates = [{'id': family, 'recall': ev.estimate(hits[family]['calibrated'][token(cfg['shared_weight'])], mask, True)}
                  for family in COMPARATORS]
    if any(c['recall'] is None for c in candidates):
        raise ValueError('No few-shot positives for training selection')
    ranking = sorted(candidates, key=lambda c: (-c['recall'], c['id']))
    winner, runner = ranking[:2]
    effect = (hits[winner['id']]['calibrated'][token(cfg['shared_weight'])]
              - hits[runner['id']]['calibrated'][token(cfg['shared_weight'])])
    gap = paired(cfg, ev, effect, bound['cohort'])
    gap['interpretation'] = 'post-selection diagnostic; not independent confirmation or a selection gate'
    tuned, grid = {}, {}
    for family in FAMILIES:
        weights = [{'weight': beta, 'recall': ev.estimate(hits[family]['calibrated'][token(beta)], mask, True)}
                   for beta in cfg['weights']]
        tuned[family] = sorted(weights, key=lambda x: (-x['recall'], x['weight']))[0]
        grid[family] = weights
    result = {'primary_comparator': cfg.get('primary_comparator', winner['id']), 'shared_weight': cfg['shared_weight'], 'ranking': ranking,
              'selection_gap': gap, 'equal_budget_weights': tuned, 'weight_grid_scores': grid,
              'rule': 'highest_training_k10_few_shot_macro_recall_then_configuration_id',
              'no_graph_is_reference_only': True, 'selection_uses_interaction': False,
              'permutation_seeds_averaged': cfg['permutation_seeds']}
    if cfg.get('encoder') == 'e5':
        result['rule'] = 'fixed_shrinkage_primary_from_completed_mpnet_followup; E5 ranking diagnostic only'
    immutable(base / 'selection.json', result)
    try:
        commit = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
    except subprocess.CalledProcessError:
        commit = 'unavailable'
    frozen = {'identity': {'protocol': protocol(cfg), 'implementation': implementation(),
                'population_sha256': sha(base / 'population.json'), 'binding_sha256': sha(base / 'pilot_binding.json'),
                'selection_sha256': sha(base / 'selection.json'), 'amendment_sha256': sha(REPO / cfg.get('amendment', 'design/FOLLOWUP_AMENDMENT.md'))},
              'pre_outcome_cost_sha256': sha(base / 'reports/pre_outcome_cost.json'),
              'coverage_sha256': sha(base / 'reports/coverage.json'), 'code_commit': commit,
              'primary_comparator_fixed_before_fresh_scoring': True}
    if cfg.get('encoder') == 'e5':
        from e5.pipeline import freeze_inputs
        frozen['identity']['e5_inputs'] = freeze_inputs(cfg)
    immutable(base / 'analysis.json', frozen)
    save(base / 'reports/training_selection.json', result)
    return result


def confirm(cfg):
    frozen = analysis(cfg)
    base = Path(cfg['artifacts'])
    immutable(base / 'FRESH_SCORING_STARTED.json', {'analysis_sha256': sha(base / 'analysis.json'),
                                                  'identity': frozen['identity']})
    if (base / 'reports/final.json').exists():
        return read(base / 'reports/final.json')
    ev, _, graph, bound, hits = evaluate(cfg, 'fresh')
    chosen = read(base / 'selection.json')
    beta = token(cfg['shared_weight'])
    real0, real10 = hits['real']['zero'], hits['real']['calibrated'][beta]
    rows, effects = [], {}
    for control in COMPARATORS:
        c0, c10 = hits[control]['zero'], hits[control]['calibrated'][beta]
        e0, e10 = paired(cfg, ev, real0-c0, bound['cohort']), paired(cfg, ev, real10-c10, bound['cohort'])
        delta = paired(cfg, ev, (real0-real10)-(c0-c10), bound['cohort'], graph)
        effects[control] = {'endpoint0': e0, 'endpoint10': e10, 'delta': delta,
                            'primary': control == chosen['primary_comparator']}
        rows.append({'control': control, 'primary': control == chosen['primary_comparator'],
                     'training_rank': next(i+1 for i,x in enumerate(chosen['ranking']) if x['id']==control),
                     'training_score': next(x['recall'] for x in chosen['ranking'] if x['id']==control),
                     'endpoint0_pp': e0['difference_pp'], 'endpoint0_ci': e0['document_ci_pp'],
                     'endpoint10_pp': e10['difference_pp'], 'endpoint10_ci': e10['document_ci_pp'],
                     'delta_pp': delta['difference_pp'], 'delta_ci': delta['document_ci_pp'],
                     'delta_concept_ci': delta.get('concept_ci_pp')})
    comparator = chosen['primary_comparator']
    primary = effects[comparator]['delta']
    lo, hi = primary['document_ci_pp']
    primary_pass = (primary['difference_pp'] is not None and abs(primary['difference_pp']) >= cfg['margin_pp']
                    and (lo > 0 or hi < 0))
    endpoints = effects[comparator]
    e0 = endpoints['endpoint0']['endpoint_family_ci_pp']
    e10 = endpoints['endpoint10']['endpoint_family_ci_pp']
    interpretation = endpoint_interpretation(e0, e10)
    references = {}
    for family in FAMILIES:
        references[family] = {
            'zero_minus_no_graph': paired(cfg, ev, hits[family]['zero']-hits['no_graph']['zero'], bound['cohort']),
            'ten_minus_no_graph': paired(cfg, ev, hits[family]['calibrated'][beta]-hits['no_graph']['calibrated'][beta], bound['cohort'])}
    tuned = chosen['equal_budget_weights']
    secondary = {}
    for control in COMPARATORS:
        secondary[control] = paired(cfg, ev,
            hits['real']['calibrated'][token(tuned['real']['weight'])]
            - hits[control]['calibrated'][token(tuned[control]['weight'])], bound['cohort'])
    raw_delta = paired(cfg, ev,
        (real0-hits['real']['raw'][beta])-(hits[comparator]['zero']-hits[comparator]['raw'][beta]), bound['cohort'])
    draws = [paired(cfg, ev,
        (real0-hits['real']['by_draw'][str(s)])-(hits[comparator]['zero']-hits[comparator]['by_draw'][str(s)]), bound['cohort'])
        for s in cfg['support_seeds']]
    curves = []
    for family in FAMILIES:
        for endpoint, value in [('zero', hits[family]['zero']), ('ten', hits[family]['calibrated'][beta])]:
            curves.extend({'arm': family, 'endpoint': endpoint, **r} for r in ev.summary(value, bound['cohort']))
    analysis(cfg)  # Reject inputs/code changed during evaluation, before publishing final reports.
    result = {'primary_comparator': comparator, 'primary_delta': primary, 'margin_pp': cfg['margin_pp'],
              'primary_screen_pass': primary_pass, 'all_controls': effects, 'reference_benefits': references,
              'equal_budget_endpoint10_secondary': secondary, 'raw_primary_comparator_delta_secondary': raw_delta,
              'by_support_draw': draws, 'endpoint_aware_next_step': interpretation,
              'graph_method_development_automatic': False, 'all_controls_equal_reporting_prominence': True,
              'secondary_controls_promoted_to_primary': False,
              'scope': 'interaction under the frozen selected control; not universal separation of graph semantics',
              'bootstrap_draws_independent_support_replications': False}
    if cfg.get('encoder') == 'e5':
        from e5.pipeline import replication
        result['encoder_robustness'] = replication(primary, e0, e10, cfg['margin_pp'])
        result['scope'] = 'E5 encoder robustness on the same 6,918 documents already evaluated with MPNet; not untouched-document confirmation'
    csvout(base / 'reports/all_controls.csv', rows)
    csvout(base / 'reports/fresh_curves.csv', curves)
    save(base / 'reports/final.json', result)
    return result
