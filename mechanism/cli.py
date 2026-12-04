"""Separate CPU-only stages, without inference or job submission."""
import argparse
import json
from pathlib import Path

from .state import manifest, settings


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('prepare')
    sub.add_parser('status')
    for command in ('query','fresh','report'):
        p=sub.add_parser(command)
        p.add_argument('--encoder',choices=('mpnet','e5'),required=True)
        if command=='report': p.add_argument('--population',choices=('query','fresh'),default='fresh')
    args=parser.parse_args(argv)
    cfg=settings(args.config)
    base=Path(cfg['artifacts'])
    if args.command=='prepare':
        from .source import prepare
        r=prepare(cfg)
        result={'artifacts':str(base),'post_result_specification_frozen':True,'encoding_required':False,
                'authenticated_input_files':len(r['files']),
                'sources':{e:{'commit':v['source_commit'],'cohort_concepts':len(v['cohort']),
                              'empty_neighbour_concepts':v['empty_neighbour_concepts']}
                           for e,v in r['sources'].items()}}
    elif args.command in ('query','fresh'):
        from .analysis import run
        result=run(cfg,args.encoder,args.command)
    elif args.command=='report':
        from .analysis import validated_report
        manifest(cfg,True)
        result=validated_report(cfg,args.encoder,args.population)
    else:
        result={'artifacts':str(base),'prepared':(base/'manifest.json').exists(),
                'stages':{e:{p:(base/e/p/'completed.json').exists() for p in ('query','fresh')}
                          for e in ('mpnet','e5')},'mode':'post-result descriptive diagnostics',
                'new_encoding_or_fitting':False,'jobs_submitted_by_tool':False}
    print(json.dumps(result,indent=2))
