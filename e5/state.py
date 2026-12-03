"""Settings with completed scientific roots protected from all writes."""
from pathlib import Path

from pilot.io import REPO, read


def settings(path=None):
    path = Path(path or (REPO / 'e5.local.json' if (REPO / 'e5.local.json').exists()
                         else REPO / 'e5.json')).resolve()
    cfg = read(path)
    for key in ('pilot_root', 'followup_root', 'artifacts'):
        cfg[key] = str((path.parent / cfg[key]).resolve())
    target = Path(cfg['artifacts'])
    protected = [Path(cfg['pilot_root']), Path(cfg['followup_root']), REPO,
                 REPO.parent / 'eurovoc-concept-pilot', REPO.parent / 'eurovoc-concept-followup',
                 REPO.parent / 'p1_eurovoc48', REPO.parent / 'eurovoc-concept-pilot-artifacts']
    if any(target == p.resolve() or target.is_relative_to(p.resolve()) or p.resolve().is_relative_to(target)
           for p in protected):
        raise ValueError('E5 requires a separate result root outside all completed runs/checkouts')
    if cfg['encoder'] != 'e5' or cfg['primary_comparator'] != 'shrinkage':
        raise ValueError('E5 encoder and shrinkage primary are fixed')
    return cfg
