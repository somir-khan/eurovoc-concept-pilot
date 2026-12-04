"""Own protocol identity and separate output boundary, preserving all completed runs."""
from pathlib import Path

from pilot.io import REPO, read, sha
from mechanism.state import immutable


def settings(path=None):
    path=Path(path or (REPO/'controls.local.json' if (REPO/'controls.local.json').exists() else REPO/'controls.json')).resolve()
    cfg=read(path)
    for key in ('pilot_root','mechanism_root','artifacts'):
        cfg[key]=str((path.parent/cfg[key]).resolve())
    cfg['sources']={k:str((path.parent/v).resolve()) for k,v in cfg['sources'].items()}
    validate_paths(cfg)
    if cfg['weights']!={'two_thirds':[2,3],'one':[1,1]}:
        raise ValueError('Only the two fixed algebraic weights are supported')
    return cfg


def validate_paths(cfg):
    target=Path(cfg['artifacts']).resolve()
    protected=[REPO,Path(cfg['pilot_root']),Path(cfg['mechanism_root']),*map(Path,cfg['sources'].values())]
    protected += [REPO.parent/n for n in ('p1_eurovoc48','p1_results','eurovoc-concept-pilot',
        'eurovoc-concept-followup','eurovoc-concept-e5','eurovoc-concept-mechanism',
        'eurovoc-concept-pilot-artifacts','eurovoc-concept-pilot-artifacts-r256',
        'eurovoc-concept-followup-results','eurovoc-concept-e5-results','eurovoc-concept-mechanism-results')]
    if set(cfg['sources'])!={'mpnet','e5'} or any(target==p.resolve() or target.is_relative_to(p.resolve()) or
            p.resolve().is_relative_to(target) for p in protected):
        raise ValueError('Control-check output must be separate from all completed roots/checkouts')


def implementation():
    paths=[p for folder in ('controlcheck','mechanism') for p in (REPO/folder).glob('*.py')]
    paths += [REPO/'pilot'/n for n in ('io.py','metrics.py','scoring.py')]
    return {p.relative_to(REPO).as_posix():sha(p) for p in sorted(paths)}


def identity(cfg):
    return {'protocol':{k:v for k,v in cfg.items() if k not in ('pilot_root','sources','mechanism_root','artifacts')},
            'implementation':implementation(),'plan_sha256':sha(REPO/'design/CONTROL_COMPARISON_PLAN.md')}


def manifest(cfg, verify_files=False):
    validate_paths(cfg)
    value=read(Path(cfg['artifacts'])/'manifest.json')
    paths={'pilot':cfg['pilot_root'],'mechanism':cfg['mechanism_root'],**cfg['sources']}
    if value['identity']!=identity(cfg) or value['source_paths']!=paths:
        raise ValueError('Control-check code/specification/source paths changed; use a new result root')
    if verify_files:
        for path,expected in value['files'].items():
            if sha(path)!=expected: raise ValueError(f'Frozen control-check input changed: {path}')
    return value
