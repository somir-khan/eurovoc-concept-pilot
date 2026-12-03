"""Explicit E5 audit, encode, training calibration/freeze and robustness evaluation."""
import argparse
import json
from pathlib import Path

from pilot.io import read
from .state import settings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('command', choices=('prepare', 'audit', 'encode', 'calibrate', 'freeze', 'evaluate', 'status', 'report'))
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args(argv)
    cfg = settings(args.config)
    base = Path(cfg['artifacts'])
    if args.command == 'prepare':
        from .pipeline import prepare
        result = prepare(cfg)
    elif args.command == 'audit':
        from .cache import audit
        from .pipeline import cost
        result = {'cache_summary': audit(cfg)['summary'], 'cost': cost(cfg)}
    elif args.command == 'encode':
        from .cache import encode_missing
        result = encode_missing(cfg, args.device, args.batch_size)
    elif args.command == 'calibrate':
        from .pipeline import calibrate
        result = calibrate(cfg)
    elif args.command == 'freeze':
        from .pipeline import validate_e5
        from followup.stages import select
        validate_e5(cfg)
        result = select(cfg)
    elif args.command == 'evaluate':
        from followup.stages import confirm
        result = confirm(cfg)
    elif args.command == 'report':
        from followup.state import analysis
        analysis(cfg)
        result = read(base / 'reports/final.json')
    else:
        result = {'artifacts': str(base), 'encoder': 'e5', 'primary_comparator': 'shrinkage',
                  'prepared': (base / 'e5_binding.json').exists(),
                  'calibrated': (base / 'calibration.json').exists(),
                  'analysis_frozen': (base / 'analysis.json').exists(),
                  'evaluation_started': (base / 'FRESH_SCORING_STARTED.json').exists(),
                  'jobs_submitted': False}
    print(json.dumps(result, indent=2))
