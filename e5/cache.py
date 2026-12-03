"""Audit and reuse actual compatible files, never overwrite source caches."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from pilot.embeddings import (FrozenEncoder, concept_vectors, document_vectors,
                              model_spec, source_tokenizer, windows)
from pilot.graph import normalize
from pilot.io import digest, npz, read, rows, save, sha
from followup.state import binding, immutable, runtime


def populations(cfg):
    base = Path(cfg['artifacts'])
    bound = binding(cfg)
    draws = read(base / 'inputs/pilot_draws.json')
    required = {d for c in bound['cohort'] for seed in cfg['support_seeds']
                for d in draws[c][str(seed)]['10']}
    support = {d['id']: d for d in rows(Path(cfg['pilot_root']) / 'data/support.jsonl.gz')
               if d['id'] in required}
    if set(support) != required:
        raise ValueError('Missing query-cohort support records')
    return {'query': list(rows(base / 'data/query.jsonl.gz')),
            'support': [support[d] for d in sorted(required)],
            'fresh': list(rows(base / 'data/fresh.jsonl.gz'))}


def check_vectors(vectors, count, dimension=768):
    if vectors.shape != (count, dimension) or not np.isfinite(vectors).all():
        raise ValueError('Invalid E5 vector shape or nonfinite values')
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise ValueError('E5 vectors are not unit normalized')


def audit(cfg):
    """No model loading or retrieval scoring. Inspect files, metadata and vector bytes."""
    from .pipeline import validate_e5
    validate_e5(cfg, require_calibration=False)
    base = Path(cfg['artifacts'])
    if (base / 'analysis.json').exists() or (base / 'FRESH_SCORING_STARTED.json').exists():
        raise ValueError('Audit must precede the E5 analysis freeze')
    groups = populations(cfg)
    tok = source_tokenizer(runtime(cfg))
    data = read(base / 'data/concepts.json')
    roots = [base, Path(cfg['pilot_root']), Path(cfg['followup_root'])]
    entries, summary = {}, {}

    def inspect(key, relative, document=None):
        compatible, incompatible = [], []
        expected = len(data['ids']) if document is None else len(windows(document['text'], tok, 256))
        for directory in roots:
            path = directory / relative
            if not path.exists():
                continue
            c = dict(runtime(cfg), artifacts=str(directory))
            try:
                value = concept_vectors(c, 'e5') if document is None else document_vectors(c, 'e5', 'u256', document)
                check_vectors(value, expected)
                compatible.append({'path': str(path), 'sha256': sha(path), 'local': directory == base})
            except (ValueError, KeyError, OSError, EOFError) as exc:
                if directory == base:
                    raise ValueError(f'Invalid local E5 cache: {path}: {exc}') from exc
                incompatible.append({'path': str(path), 'reason': str(exc)})
        entries[key] = {'relative': relative, 'rows': expected, 'compatible': compatible,
                        'incompatible': incompatible, 'missing': not compatible}

    inspect('concepts', 'embeddings/e5/concepts.npz')
    for name, documents in groups.items():
        for i, d in enumerate(documents):
            key = 'document:' + d['id']
            if key not in entries:
                inspect(key, f"embeddings/e5/u256/{d['id']}.npz", d)
            if (i + 1) % 1000 == 0:
                print(f'E5 cache audit {name}: {i+1}/{len(documents)}', flush=True)
        records = [entries['document:' + d['id']] for d in documents]
        summary[name] = {'documents': len(documents), 'compatible': sum(not r['missing'] for r in records),
                         'missing': sum(r['missing'] for r in records),
                         'incompatible_files': sum(len(r['incompatible']) for r in records),
                         'windows256': sum(r['rows'] for r in records),
                         'missing_windows256': sum(r['rows'] for r in records if r['missing'])}
    summary['concepts'] = {'concepts': len(data['ids']), 'compatible_files': len(entries['concepts']['compatible']),
                           'missing_files': int(entries['concepts']['missing'])}
    record = {'model_digest': digest(model_spec(runtime(cfg), 'e5')),
              'source_tokenizer_sha256': sha(base / 'data/source_tokenizer.json'),
              'summary': summary, 'entries': entries,
              'scope': 'query-cohort supports only; existing incompatible source files are preserved'}
    save(base / 'reports/cache_audit_latest.json', record)
    if not (base / 'reports/cache_audit_before_encoding.json').exists():
        immutable(base / 'reports/cache_audit_before_encoding.json', record)
    return record


@lru_cache(maxsize=4)
def _audit_index(path, identity):
    return read(path)


def index_record(path):
    # These ledgers can contain tens of thousands of files. Hash them at stage
    # boundaries; avoid rehashing the entire ledger for every window/document read.
    path = Path(path)
    stat = path.stat()
    return _audit_index(str(path), (stat.st_mtime_ns, stat.st_size))


def locate(cfg, key):
    base = Path(cfg['artifacts'])
    path = base / 'reports/cache_audit_before_encoding.json'
    record = index_record(path)
    entry = record['entries'][key]
    local = base / entry['relative']
    if local.exists():
        receipt_path = base / 'encoding_receipt.json'
        if receipt_path.exists():
            receipt = index_record(receipt_path)
            expected = receipt['files'][key]
            if str(local) != expected['path'] or sha(local) != expected['sha256']:
                raise ValueError(f'Encoded E5 vector changed after receipt: {local}')
        return base
    for candidate in entry['compatible']:
        source = Path(candidate['path'])
        if sha(source) != candidate['sha256']:
            raise ValueError(f'Compatible source embedding changed: {source}')
        return source.parents[2] if key == 'concepts' else source.parents[3]
    raise FileNotFoundError(f'Missing E5 embedding: {entry["relative"]}; run E5 encoding first')


def document_vector(cfg, document):
    directory = locate(cfg, 'document:' + document['id'])
    return document_vectors(dict(runtime(cfg), artifacts=str(directory)), 'e5', 'u256', document)


def concepts(cfg):
    directory = locate(cfg, 'concepts')
    return concept_vectors(dict(runtime(cfg), artifacts=str(directory)), 'e5')


def encode_missing(cfg, device='cuda', batch=32):
    from .pipeline import validate_e5
    validate_e5(cfg, require_calibration=False)
    base = Path(cfg['artifacts'])
    if (base / 'analysis.json').exists() or (base / 'FRESH_SCORING_STARTED.json').exists():
        raise ValueError('Encode before the E5 analysis freeze')
    audit_path = base / 'reports/cache_audit_before_encoding.json'
    record = read(audit_path)
    if (record['model_digest'] != digest(model_spec(runtime(cfg), 'e5')) or
            record['source_tokenizer_sha256'] != sha(base / 'data/source_tokenizer.json')):
        raise ValueError('Cache audit recipe changed')
    all_docs = {d['id']: d for group in populations(cfg).values() for d in group}
    tok = source_tokenizer(runtime(cfg))
    encoder = None
    counts = {'reused_external': 0, 'existing_local': 0, 'newly_encoded': 0}
    receipt = {}
    for key, entry in record['entries'].items():
        local = base / entry['relative']
        try:
            source = locate(cfg, key)
            d = None if key == 'concepts' else all_docs[key[len('document:'):]]
            value = concepts(cfg) if d is None else document_vector(cfg, d)
            check_vectors(value, entry['rows'])
            counts['existing_local' if source == base else 'reused_external'] += 1
            selected = source / entry['relative']
        except FileNotFoundError:
            if entry['compatible']:
                raise ValueError(f'Audited compatible file disappeared: {entry["relative"]}')
            if encoder is None:
                encoder = FrozenEncoder(runtime(cfg), 'e5', device, batch, offline=True)
            if key == 'concepts':
                data = read(base / 'data/concepts.json')
                texts = [data['texts'][c] for c in data['ids']]
                vectors, report = encoder.encode(texts, shorten=True)
                check_vectors(vectors, entry['rows'])
                npz(local, vectors=vectors, ids=np.asarray(data['ids']), texts_digest=np.asarray(digest(data['texts'])),
                    model_digest=np.asarray(digest(encoder.spec)))
            else:
                d = all_docs[key[len('document:'):]]
                vectors, report = encoder.encode(windows(d['text'], tok, 256), shorten=False)
                check_vectors(vectors, entry['rows'])
                npz(local, vectors=vectors, text_sha256=np.asarray(d['text_sha256']),
                    model_digest=np.asarray(digest(encoder.spec)))
            save(local.with_suffix('.audit.json'), report)
            counts['newly_encoded'] += 1
            selected = local
        receipt[key] = {'path': str(selected), 'sha256': sha(selected)}
        if len(receipt) % 100 == 0:
            print(f'E5 encode/reuse {len(receipt)}/{len(record["entries"])}: {counts}', flush=True)
    immutable(base / 'encoding_receipt.json', {'audit_sha256': sha(audit_path), 'files': receipt})
    save(base / 'reports/encoding.json', counts)
    return counts


def validate_receipt(cfg):
    base = Path(cfg['artifacts'])
    receipt = read(base / 'encoding_receipt.json')
    audit_path = base / 'reports/cache_audit_before_encoding.json'
    if receipt['audit_sha256'] != sha(audit_path):
        raise ValueError('Encoding receipt cache-audit identity changed')
    if set(receipt['files']) != set(read(audit_path)['entries']):
        raise ValueError('Incomplete E5 encoding receipt')
    for key, record in receipt['files'].items():
        if sha(record['path']) != record['sha256']:
            raise ValueError(f'E5 embedding bytes changed after encoding: {key}')
    return receipt


def prototype_vectors(cfg, cohort, seed, k):
    if k not in (1, 5, 10):
        raise ValueError('No prototype at zero support')
    base = Path(cfg['artifacts'])
    draws = read(base / 'inputs/pilot_draws.json')
    documents = {d['id']: d for d in rows(Path(cfg['pilot_root']) / 'data/support.jsonl.gz')}
    required = sorted({d for c in cohort for d in draws[c][str(seed)][str(k)]})
    identity = digest({'cohort': cohort, 'seed': seed, 'k': k,
                       'draws': sha(base / 'inputs/pilot_draws.json'),
                       'receipt': sha(base / 'encoding_receipt.json')})
    path = base / f'prototypes/{seed}.{k}.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if str(z['identity']) != identity:
                raise ValueError('E5 prototype identity changed')
            return z['vectors']
    means = {d: normalize(document_vector(cfg, documents[d]).mean(axis=0)) for d in required}
    vectors = np.asarray([normalize(np.mean([means[d] for d in draws[c][str(seed)][str(k)]], axis=0))
                          for c in cohort])
    npz(path, vectors=vectors, identity=np.asarray(identity))
    return vectors
