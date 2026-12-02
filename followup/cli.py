"""Explicit follow-up stages; no submission and no writes to completed pilot inputs."""
import argparse
import json
from pathlib import Path
import numpy as np

from pilot.io import REPO, npz, read, rows, save
from .state import analysis, binding, population, runtime, settings


def encode_fresh(cfg, device='cuda', batch=32):
    from pilot.embeddings import FrozenEncoder, document_vectors, model_spec, source_tokenizer, windows
    from pilot.io import digest
    binding(cfg)
    src, dst = Path(cfg['pilot_root']), Path(cfg['artifacts'])
    c = runtime(cfg)
    tokenizer = source_tokenizer(c)
    runtime_encoder = None
    counts = {'existing_local': 0, 'reused_pilot': 0, 'newly_encoded': 0}
    for i, d in enumerate(rows(dst / 'data/fresh.jsonl.gz')):
        path = dst / f"embeddings/mpnet/u256/{d['id']}.npz"
        old = src / f"embeddings/mpnet/u256/{d['id']}.npz"
        if path.exists():
            document_vectors(c, 'mpnet', 'u256', d)
            counts['existing_local'] += 1
        elif old.exists():
            document_vectors(runtime(cfg, source=True), 'mpnet', 'u256', d)
            counts['reused_pilot'] += 1
        else:
            if runtime_encoder is None:
                runtime_encoder = FrozenEncoder(c, 'mpnet', device, batch, offline=True)
            texts = windows(d['text'], tokenizer, 256)
            vectors, audit = runtime_encoder.encode(texts, shorten=False)
            npz(path, vectors=vectors, text_sha256=np.asarray(d['text_sha256']),
                model_digest=np.asarray(digest(model_spec(c, 'mpnet'))))
            save(path.with_suffix('.audit.json'), audit)
            counts['newly_encoded'] += 1
        if (i+1) % 100 == 0:
            print(f'fresh encoding {i+1}/{cfg["expected_fresh_documents"]}: {counts}', flush=True)
    save(dst / 'reports/encoding.json', counts)
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--pilot-root', type=Path)
    parser.add_argument('--artifacts', type=Path)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--population-only', action='store_true', help='Freeze IDs/cost only when pilot outputs are not locally available')
    for command in ('configure', 'bind', 'cost', 'select', 'confirm', 'status', 'report'):
        sub.add_parser(command)
    p = sub.add_parser('encode-fresh')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args(argv)
    cfg = settings(args.config)
    for key, value in (('pilot_root', args.pilot_root), ('artifacts', args.artifacts)):
        if value:
            cfg[key] = str(value.resolve())
    # Revalidate any path overrides before mutations.
    protected = [Path(cfg['pilot_root']).resolve(), REPO.parent / 'eurovoc-concept-pilot', REPO.parent / 'p1_eurovoc48']
    target = Path(cfg['artifacts']).resolve()
    if target == REPO or target.is_relative_to(REPO) or any(target == p or target.is_relative_to(p) or p.is_relative_to(target) for p in protected):
        raise ValueError('Follow-up writes must stay outside pilot/Paper 1/checkouts and their ancestors')
    if args.command == 'configure':
        path = REPO / 'followup.local.json'
        if path.exists() and read(path) != cfg:
            raise ValueError('Existing followup.local.json differs; it was not overwritten')
        save(path, cfg)
        result = {'config': str(path), 'artifacts': cfg['artifacts']}
    elif args.command == 'prepare':
        from .prepare import prepare, cost
        prepared = prepare(cfg, args.population_only)
        result = {'population_frozen': True, 'fresh_documents': cfg['expected_fresh_documents'],
                  'pilot_binding_available': (target / 'pilot_binding.json').exists(),
                  'cost': cost(cfg)}
    elif args.command == 'bind':
        from .prepare import bind
        value = bind(cfg)
        result = {'pilot_bound': True, 'cohort_concepts': len(value['cohort']), 'primary': value['primary'],
                  'source_inputs_verified': len(value['source_hashes'])}
    elif args.command == 'cost':
        from .prepare import cost
        result = cost(cfg)
    elif args.command == 'encode-fresh':
        result = encode_fresh(cfg, args.device, args.batch_size)
    elif args.command == 'select':
        from .stages import select
        result = select(cfg)
    elif args.command == 'confirm':
        from .stages import confirm
        result = confirm(cfg)
    elif args.command == 'report':
        analysis(cfg)
        result = read(target / 'reports/final.json')
    else:
        result = {'artifacts': str(target), 'pilot_read_only': cfg['pilot_root'],
                  'population_frozen': (target / 'population.json').exists(),
                  'pilot_binding_available': (target / 'pilot_binding.json').exists(),
                  'analysis_frozen': (target / 'analysis.json').exists(),
                  'fresh_scoring_started': (target / 'FRESH_SCORING_STARTED.json').exists(),
                  'final_report_available': (target / 'reports/final.json').exists(),
                  'jobs_submitted_by_tool': False}
    print(json.dumps(result, indent=2, default=str))


if __name__ == '__main__':
    main()
