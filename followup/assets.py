"""Authenticated read-only cache imports and resumable follow-up score matrices."""
from pathlib import Path
import hashlib
import numpy as np

from pilot.embeddings import concept_vectors, document_vectors, source_tokenizer, windows
from pilot.graph import index_neighbours, propagate
from pilot.io import REPO, digest, npz, read, rows, save, sha
from pilot.scoring import BM25, dense
from pilot.support import prototypes
from .controls import residual_permutation, shrinkage
from .state import implementation, runtime


def docs(cfg, population):
    if population not in ('query', 'fresh'):
        raise ValueError('Only selection queries and frozen fresh documents are supported')
    return list(rows(Path(cfg['artifacts']) / f'data/{population}.jsonl.gz'))


def vector(cfg, document):
    if cfg.get('encoder') == 'e5':
        from e5.cache import document_vector
        return document_vector(cfg, document)
    local = Path(cfg['artifacts']) / f"embeddings/mpnet/u256/{document['id']}.npz"
    return document_vectors(runtime(cfg, source=not local.exists()), 'mpnet', 'u256', document)


def matrix(cfg, key, documents, columns, producer, recipe, pilot_key=None, pilot_recipe=None):
    base = Path(cfg['artifacts'])
    folder = base / 'scores'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{key}.npy'
    identity = digest({'recipe': recipe, 'implementation': implementation(),
                       'documents': [(d['id'], d['text_sha256']) for d in documents], 'columns': columns})
    meta = path.with_suffix('.json')
    if meta.exists():
        record = read(meta)
        if record['identity'] != identity:
            raise ValueError(f'Follow-up score identity changed: {key}')
        selected = Path(record.get('imported_path', path))
        if not selected.exists():
            raise ValueError(f'Missing score file: {selected}')
        if 'imported_path' in record and sha(selected) != record['sha256']:
            raise ValueError('Imported pilot score bytes changed')
        return np.load(selected, mmap_mode='r', allow_pickle=False)
    # The inherited pilot code is unchanged. Import only an exact old recipe/code/data match.
    if pilot_key and pilot_recipe is not None:
        old = Path(cfg['pilot_root']) / f'scores/{pilot_key}.npy'
        old_meta = old.with_suffix('.json')
        if old.exists() and old_meta.exists():
            old_identity = digest({'recipe': pilot_recipe,
                'implementation': {p.name: sha(p) for p in sorted((REPO / 'pilot').glob('*.py'))},
                'documents': [(d['id'], d['text_sha256']) for d in documents], 'columns': columns})
            if read(old_meta)['identity'] == old_identity:
                value = np.load(old, mmap_mode='r', allow_pickle=False)
                if value.shape != (len(documents), columns):
                    raise ValueError('Imported score shape differs')
                save(meta, {'identity': identity, 'recipe': recipe, 'imported_path': str(old), 'sha256': sha(old)})
                return value
    partial, progress = path.with_suffix('.partial.npy'), path.with_suffix('.progress.json')
    start = 0
    if partial.exists():
        state = read(progress)
        if state['identity'] != identity:
            raise ValueError('Interrupted matrix belongs to another implementation')
        out = np.lib.format.open_memmap(partial, mode='r+', dtype=np.float32, shape=(len(documents), columns))
        start = state['rows']
    else:
        out = np.lib.format.open_memmap(partial, mode='w+', dtype=np.float32, shape=(len(documents), columns))
        save(progress, {'identity': identity, 'rows': 0})
    for i in range(start, len(documents)):
        value = np.asarray(producer(i, documents[i]), dtype=np.float32)
        if value.shape != (columns,) or not np.isfinite(value).all():
            raise ValueError(f'Invalid follow-up score row {key}/{i}')
        out[i] = value
        if (i + 1) % 100 == 0:
            out.flush()
            save(progress, {'identity': identity, 'rows': i + 1})
            print(f'scores {key}: {i+1}/{len(documents)}', flush=True)
    out.flush()
    del out
    partial.replace(path)
    save(meta, {'identity': identity, 'recipe': recipe})
    return np.load(path, mmap_mode='r', allow_pickle=False)


def text_scores(cfg, population):
    data = read(Path(cfg['artifacts']) / 'data/concepts.json')
    encoder = cfg.get('encoder', 'mpnet')
    if encoder == 'e5':
        from e5.cache import concepts
        cv = concepts(cfg)
    else:
        cv = concept_vectors(runtime(cfg, source=True), encoder)
    recipe = {'encoder': encoder, 'representation': 'max', 'kind': 'u256',
              'concept_vectors': hashlib.sha256(np.ascontiguousarray(cv).tobytes()).hexdigest(),
              'arm': 'original', 'operation': 'dense_v1'}
    return matrix(cfg, population + '.text', docs(cfg, population), len(data['ids']),
                  lambda _, d: dense(vector(cfg, d), cv), recipe,
                  pilot_key=f'{population}.{encoder}.u256.max.original' if encoder == 'mpnet' else None,
                  pilot_recipe=recipe)


def lexical_scores(cfg, population):
    c = runtime(cfg)
    data = read(Path(cfg['artifacts']) / 'data/concepts.json')
    index = BM25([data['texts'][i] for i in data['ids']], c['bm25']['k1'], c['bm25']['b'])
    tokenizer = source_tokenizer(c)
    recipe = {'bm25': c['bm25'], 'texts': digest(data['texts']), 'window': 64}
    return matrix(cfg, population + '.lexical', docs(cfg, population), len(data['ids']),
                  lambda _, d: index.score(windows(d['text'], tokenizer, 64)), recipe,
                  pilot_key=f'{population}.lexical', pilot_recipe=recipe)


def graph_scores(cfg, population, text):
    base = Path(cfg['artifacts'])
    data, graph = read(base / 'data/concepts.json'), read(base / 'data/graph.json')
    cohort = set(read(base / 'pilot_binding.json')['cohort'])
    nonempty = np.asarray([bool(graph['neighbours']['all'][c]) for c in data['ids']])
    ns = index_neighbours(graph, 'all')
    null = index_neighbours(graph, 'all', True, runtime(cfg)['null_seed'])
    documents = docs(cfg, population)
    real = matrix(cfg, population + '.real', documents, len(data['ids']),
                  lambda i, _: propagate(text[i], ns, cfg['graph_weight']),
                  {'arm': 'real', 'graph': digest(graph), 'weight': cfg['graph_weight']})
    unrelated = matrix(cfg, population + '.unrelated', documents, len(data['ids']),
                       lambda i, _: propagate(text[i], null, cfg['graph_weight']),
                       {'arm': 'unrelated', 'graph': digest(graph), 'weight': cfg['graph_weight'], 'seed': runtime(cfg)['null_seed']})
    shrunk = matrix(cfg, population + '.shrinkage', documents, len(data['ids']),
                    lambda i, _: shrinkage(text[i], nonempty, cfg['graph_weight']),
                    {'arm': 'shrinkage', 'mask': nonempty.tolist(), 'weight': cfg['graph_weight'], 'mean': 'all_concepts'})
    freq = np.asarray([data['frequencies'][c] for c in data['ids']])
    membership = np.asarray([c in cohort for c in data['ids']])
    shuffled = []
    for seed in cfg['permutation_seeds']:
        def produce(i, d):
            residual, audit = residual_permutation(text[i], real[i] - text[i], freq, membership, nonempty, d['id'], seed)
            return text[i] + residual
        scores = matrix(cfg, population + f'.shuffled_residuals.{seed}', documents, len(data['ids']), produce,
                        {'arm': 'shuffled_residuals', 'seed': seed, 'strata': ['dense_rank_200_500', 'frequency', 'cohort'],
                         'cohort': sorted(cohort), 'graph': digest(graph), 'weight': cfg['graph_weight']})
        shuffled.append(scores)
    # Audit independently of resumable score-cache state, so resumed runs have full coverage.
    if not (base / f'reports/{population}_permutation_audit.json').exists():
        totals = []
        for seed in cfg['permutation_seeds']:
            values = [residual_permutation(text[i], real[i] - text[i], freq, membership, nonempty, d['id'], seed)[1]
                      for i, d in enumerate(documents)]
            totals.append({'seed': seed, 'documents': len(documents),
                           **{k: sum(v[k] for v in values) for k in values[0]}})
        save(base / f'reports/{population}_permutation_audit.json', totals)
    return {'no_graph': [text], 'real': [real], 'unrelated': [unrelated],
            'shrinkage': [shrunk], 'shuffled_residuals': shuffled}


def prototype_scores(cfg, population, seed, k=10):
    base = Path(cfg['artifacts'])
    cohort = read(base / 'pilot_binding.json')['cohort']
    if cfg.get('encoder') == 'e5':
        from e5.cache import prototype_vectors
        vectors = prototype_vectors(cfg, cohort, seed, k)
        primary = {'id': 'e5.u256.max', 'encoder': 'e5', 'representation': 'max', 'kind': 'u256'}
    else:
        vectors = prototypes(runtime(cfg, source=True), cohort, seed, k)
        primary = read(base / 'inputs/pilot_r.json')['primary']
    recipe = {'cohort': cohort, 'seed': seed, 'k': k, 'primary': primary,
              'vectors_sha256': hashlib.sha256(vectors.tobytes()).hexdigest()}
    return matrix(cfg, f'{population}.prototype.{seed}.{k}', docs(cfg, population), len(cohort),
                  lambda _, d: dense(vector(cfg, d), vectors), recipe,
                  pilot_key=f'{population}.prototype.{seed}.{k}' if cfg.get('encoder') != 'e5' else None,
                  pilot_recipe=recipe)
