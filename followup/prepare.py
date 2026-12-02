"""Freeze all unused queries, verify disjointness, then bind completed pilot inputs."""
from collections import Counter
from pathlib import Path
import shutil
import math

from pilot.data import normalized_hash
from pilot.io import protocol_digest, read, rows, save, sha, write_rows
from .state import immutable, population, protocol, runtime


def prepare(cfg, population_only=False):
    src, dst = Path(cfg["pilot_root"]), Path(cfg["artifacts"])
    if not (dst / "population.json").exists():
        if dst.exists() and any(dst.iterdir()):
            raise ValueError("Population preparation requires a new empty result root")
        source_manifest = read(src / "data/manifest.json")
        if source_manifest["config_digest"] != protocol_digest(runtime(cfg)):
            raise ValueError("Inherited pilot protocol differs from the source data")
        pool = list(rows(src / "data/query_pool.jsonl.gz"))
        query = list(rows(src / "data/query.jsonl.gz"))
        if len({d['id'] for d in pool}) != len(pool) or len({d['id'] for d in query}) != len(query):
            raise ValueError("Duplicate query IDs")
        used = {d['id'] for d in query}
        if not used <= {d['id'] for d in pool}:
            raise ValueError("Selection queries are not a subset of the query pool")
        qmap = {d['id']: d for d in pool}
        if any(d != qmap[d['id']] for d in query):
            raise ValueError("Selection query records differ from the pool")
        if read(src / "data/query_finalization.json")["query_sha256"] != sha(src / "data/query.jsonl.gz"):
            raise ValueError("Selection-query finalization changed")
        fresh = [d for d in pool if d['id'] not in used]
        if len(query) != cfg['expected_selection_documents'] or len(fresh) != cfg['expected_fresh_documents']:
            raise ValueError("Document counts differ from the approved full-population protocol")
        fit_ids, fit_hashes = set(), set()
        for d in rows(src / "data/fit.jsonl.gz"):
            fit_ids.add(d['id'])
            fit_hashes.add(normalized_hash(d['text']))
        fresh_hashes = [normalized_hash(d['text']) for d in fresh]
        query_hashes = {normalized_hash(d['text']) for d in query}
        checks = {"fresh_vs_fit_ids": len({d['id'] for d in fresh} & fit_ids),
                  "fresh_vs_query_ids": len({d['id'] for d in fresh} & used),
                  "fresh_vs_fit_normalized": len(set(fresh_hashes) & fit_hashes),
                  "fresh_vs_query_normalized": len(set(fresh_hashes) & query_hashes),
                  "duplicate_fresh_normalized": len(fresh_hashes) - len(set(fresh_hashes))}
        if any(checks.values()):
            raise ValueError(f"Population overlap: {checks}")
        data = read(src / "data/concepts.json")
        if len(data['ids']) != cfg['expected_candidates'] or len(set(data['ids'])) != len(data['ids']):
            raise ValueError("Candidate universe differs")
        (dst / "data").mkdir(parents=True)
        for name in ("manifest.json", "concepts.json", "graph.json", "models.lock.json", "source_tokenizer.json"):
            shutil.copyfile(src / 'data' / name, dst / 'data' / name)
        shutil.copyfile(src / 'data/query.jsonl.gz', dst / 'data/query.jsonl.gz')
        write_rows(dst / 'data/fresh.jsonl.gz', fresh)
        source_names = [f"data/{n}" for n in ("manifest.json", "query_pool.jsonl.gz", "query.jsonl.gz",
                                               "fit.jsonl.gz", "query_finalization.json", "concepts.json",
                                               "graph.json", "models.lock.json", "source_tokenizer.json")]
        immutable(dst / 'population.json', {
            "protocol": protocol(cfg), "fresh_ids": [d['id'] for d in fresh],
            "query_ids": [d['id'] for d in query], "normalization": "NFKC_casefold_whitespace_v1",
            "disjointness": checks, "source_hashes": {n: sha(src / n) for n in source_names},
            "data_hashes": {p.name: sha(p) for p in sorted((dst / 'data').iterdir())},
            "population_frozen_before_followup_scoring": True})
    else:
        population(cfg)
    if population_only:
        return {"population_prepared": True, "pilot_binding": "not requested", "fresh_documents": cfg['expected_fresh_documents']}
    return bind(cfg)


def bind(cfg):
    pop = population(cfg)
    src, dst = Path(cfg['pilot_root']), Path(cfg['artifacts'])
    for name, expected in pop['source_hashes'].items():
        if sha(src / name) != expected:
            raise ValueError(f"Pilot preparation source changed: {name}")
    names = ['selections/r.json', 'selections/a.json', 'selections/cohort.json', 'selections/calibration.json',
             'supports/draws.json', 'supports/overlap.json', 'data/support.jsonl.gz']
    values = {name: read(src / name) for name in names if name.endswith('.json')}
    r, a, cohort, cal = [values['selections/' + n + '.json'] for n in ('r', 'a', 'cohort', 'calibration')]
    expected_protocol = read(src / 'data/manifest.json')['config_digest']
    if any(v.get('config_digest') != expected_protocol for v in (r, a, cohort, cal)):
        raise ValueError('Source selections/calibration belong to another pilot protocol')
    if r['primary'] != runtime(cfg)['stage_r_primary'] or a['selected'] != {'family': 'score', 'relation': 'all', 'weight': cfg['graph_weight']}:
        raise ValueError("Frozen pilot recipe is not the authorized mpnet/u256/max score.all.0.25")
    if (cal['levels'] != [1, 5, 10] or not cal['equal_level_weight'] or cal['slope'] <= 0
            or not all(math.isfinite(cal[k]) for k in ('slope', 'intercept'))
            or cal.get('population') != 'training_pseudo_queries'
            or cal.get('fit_support_source') != 'training_fit_partition_only'):
        raise ValueError("Unexpected pilot calibration")
    if r['query_ids'] != pop['query_ids'] or cal['query_ids'] != pop['query_ids']:
        raise ValueError("Frozen pilot query population differs")
    groups = cohort['groups']['query']
    data = read(dst / 'data/concepts.json')
    ids = sorted(groups['few_shot'] + groups['frequent'])
    if any(len(groups[b]) != cfg['expected_per_band'] for b in ('few_shot', 'frequent')) or len(set(ids)) != len(ids):
        raise ValueError("Wrong frozen query-cohort size or overlap")
    if ids != cohort['cohorts']['query'] or any(c not in data['ids'] for c in ids):
        raise ValueError("Frozen query-cohort order/IDs differ")
    if any(not 0 < data['frequencies'][c] <= 50 for c in groups['few_shot']) or any(data['frequencies'][c] <= 50 for c in groups['frequent']):
        raise ValueError("Frozen cohort frequency bands differ")
    if any(values['supports/overlap.json'][c]['fit_pool'] < 10 for c in ids):
        raise ValueError("Cohort has fewer than ten usable fit documents")
    fit_ids = {d['id'] for d in rows(src / 'data/fit.jsonl.gz')}
    support = {d['id']: set(d['gold']) for d in rows(src / 'data/support.jsonl.gz')}
    if not set(support) <= fit_ids or set(support) & set(pop['query_ids'] + pop['fresh_ids']):
        raise ValueError('Support documents are not exclusively from the fit partition')
    for c in ids:
        for seed in cfg['support_seeds']:
            draw = values['supports/draws.json'][c][str(seed)]
            if (draw['0'] or len(draw['10']) != 10 or len(set(draw['10'])) != 10
                    or not set(draw['1']) <= set(draw['5']) <= set(draw['10'])
                    or len(draw['1']) != 1 or len(draw['5']) != 5
                    or any(d not in support or c not in support[d] for d in draw['10'])):
                raise ValueError('Invalid nested concept-labelled fit support draw')
    snapshots = {'r': r, 'a': a, 'cohort': cohort, 'calibration': cal,
                 'draws': values['supports/draws.json'], 'overlap': values['supports/overlap.json']}
    if (dst / 'pilot_binding.json').exists():
        from .state import binding
        binding(cfg)
    for name, value in snapshots.items():
        immutable(dst / 'inputs' / f'pilot_{name}.json', value)
    record = {'primary': r['primary'], 'structural': a['selected'], 'groups': groups, 'cohort': ids,
              'source_hashes': {**pop['source_hashes'], **{n: sha(src / n) for n in names}},
              'copied_hashes': {f'inputs/pilot_{n}.json': sha(dst / f'inputs/pilot_{n}.json') for n in snapshots},
              'scope': 'training-count-selected query cohort; pilot remains read-only'}
    immutable(dst / 'pilot_binding.json', record)
    coverage = {}
    for popname in ('query', 'fresh'):
        counts = Counter(c for d in rows(dst / f'data/{popname}.jsonl.gz') for c in d['gold'])
        coverage[popname] = {band: {'fixed_concepts': len(cs), 'supported_concepts': sum(counts[c] > 0 for c in cs),
                                  'positives': sum(counts[c] for c in cs), 'per_concept': {c: counts[c] for c in cs}}
                             for band, cs in groups.items()}
    immutable(dst / 'reports/coverage.json', coverage)
    return record


def cost(cfg):
    population(cfg)
    dst, src = Path(cfg['artifacts']), Path(cfg['pilot_root'])
    docs = list(rows(dst / 'data/fresh.jsonl.gz'))
    present = [d for d in docs if (dst / f"embeddings/mpnet/u256/{d['id']}.npz").exists()
               or (src / f"embeddings/mpnet/u256/{d['id']}.npz").exists()]
    record = {'fresh_documents': len(docs), 'source_tokens': sum(d['content_tokens'] for d in docs),
              'u256_windows': sum(max(1, (d['content_tokens'] + 255) // 256) for d in docs),
              'existing_embedding_documents': len(present), 'missing_embedding_documents': len(docs) - len(present),
              'fresh_dense_matrix_bytes': len(docs) * cfg['expected_candidates'] * 4,
              'new_support_encoding_required': False,
              'runtime_estimate': 'Not measured; record site throughput before making a runtime claim',
              'coverage_changes_cohort': False}
    # A pre-outcome baseline is immutable; later availability is reported separately.
    path = dst / 'reports/pre_outcome_cost.json'
    if not path.exists():
        immutable(path, record)
    return record
