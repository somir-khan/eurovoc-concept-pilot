"""Separate output boundaries and immutable, encoder-paired mechanism manifest."""
from pathlib import Path
import subprocess

from pilot.io import REPO, digest, read, save, sha


def settings(path=None):
    path = Path(path or (REPO/'mechanism.local.json' if (REPO/'mechanism.local.json').exists()
                         else REPO/'mechanism.json')).resolve()
    cfg = read(path)
    cfg['pilot_root'] = str((path.parent/cfg['pilot_root']).resolve())
    cfg['sources'] = {k:str((path.parent/v).resolve()) for k,v in cfg['sources'].items()}
    cfg['artifacts'] = str((path.parent/cfg['artifacts']).resolve())
    validate_paths(cfg)
    if cfg['weights'] != {'two_thirds':[2,3], 'one':[1,1]} or cfg['graph_weight'] != .25:
        raise ValueError('The two algebraically specified weights and alpha=0.25 are fixed')
    return cfg


def validate_paths(cfg):
    target=Path(cfg['artifacts']).resolve()
    protected=[REPO, Path(cfg['pilot_root']), *map(Path,cfg['sources'].values())]
    protected += [REPO.parent/n for n in ('p1_eurovoc48','p1_results','eurovoc-concept-pilot',
        'eurovoc-concept-followup','eurovoc-concept-e5','eurovoc-concept-pilot-artifacts',
        'eurovoc-concept-pilot-artifacts-r256','eurovoc-concept-followup-results','eurovoc-concept-e5-results')]
    if set(cfg['sources']) != {'mpnet','e5'}:
        raise ValueError('Both frozen encoders are required')
    if any(target == p.resolve() or target.is_relative_to(p.resolve()) or p.resolve().is_relative_to(target)
           for p in protected):
        raise ValueError('Mechanism output must be separate from completed roots/checkouts and their ancestors')


def protocol(cfg):
    return {k:v for k,v in cfg.items() if k not in ('pilot_root','sources','artifacts')}


def implementation():
    paths=list((REPO/'mechanism').glob('*.py'))
    paths += [REPO/'pilot'/n for n in ('io.py','metrics.py','scoring.py')]
    return {p.relative_to(REPO).as_posix():sha(p) for p in sorted(paths)}


def identity(cfg):
    return {'protocol':protocol(cfg),'implementation':implementation(),
            'plan_sha256':sha(REPO/'design/MECHANISM_PLAN.md')}


def immutable(path, value):
    path=Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError(f'Mechanism artifact changed; use a new result root: {path.name}')
    else:
        save(path,value)
    return value


def manifest(cfg, verify_files=False):
    validate_paths(cfg)
    record=read(Path(cfg['artifacts'])/'manifest.json')
    if record['identity'] != identity(cfg) or record['source_paths'] != cfg['sources']:
        raise ValueError('Mechanism specification/code/source paths changed after preparation')
    if verify_files:
        for path, expected in record['files'].items():
            if sha(path) != expected:
                raise ValueError(f'Frozen mechanism input changed: {path}')
    return record


def git_commit():
    return subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()
