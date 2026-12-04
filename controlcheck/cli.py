"""Explicit CPU-only matched-control stages; no submission or source mutation."""
import argparse
import json
from pathlib import Path

from .state import settings, manifest


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path)
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('prepare'); sub.add_parser('status')
    for command in ('query','fresh','report'):
        s=sub.add_parser(command); s.add_argument('--encoder',choices=('mpnet','e5'),required=True)
        if command=='report': s.add_argument('--population',choices=('query','fresh'),default='fresh')
    args=p.parse_args(argv); cfg=settings(args.config); root=Path(cfg['artifacts'])
    if args.command=='prepare':
        from .source import prepare
        r=prepare(cfg)
        result={'artifacts':str(root),'frozen':True,'authenticated_files':len(r['files']),
                'rankings_per_document_per_encoder':r['rankings_per_document_per_encoder'],
                'planned_new_rankings_per_encoder':r['planned_new_rankings_per_encoder'],
                'new_encoding_or_fitting':False}
    elif args.command in ('query','fresh'):
        from .analysis import run
        result=run(cfg,args.encoder,args.command)
    elif args.command=='report':
        from .analysis import validated_report
        manifest(cfg,True)
        result=validated_report(cfg,args.encoder,args.population)
    else:
        result={'artifacts':str(root),'prepared':(root/'manifest.json').exists(),
                'stages':{e:{s:(root/e/s/'completed.json').exists() for s in ('query','fresh')} for e in ('mpnet','e5')},
                'planned_series_complete':(root/'series_complete.json').exists(),
                'mode':'post-hoc; fixed controls and weights','jobs_submitted_by_tool':False}
    print(json.dumps(result,indent=2))
