"""Validate the implementation and preservation of original source repositories."""
import datetime
from pathlib import Path
import shutil
import subprocess
import sys

from pilot.io import REPO, read, save, sha
from followup.state import settings


def repository(path):
    files = subprocess.check_output(['git','-C',str(path),'ls-files'],text=True).splitlines()
    return {'head': subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip(),
            'status': subprocess.check_output(['git','-C',str(path),'status','--porcelain'],text=True).strip(),
            'tracked_hashes': {name:sha(path/name) for name in files if (path/name).is_file()}}


def main():
    cfg=settings(); base=Path(cfg['artifacts'])
    originals={name: REPO.parent/name for name in ('eurovoc-concept-pilot','p1_eurovoc48')}
    originals={name:p for name,p in originals.items() if (p/'.git').exists()}
    before={name:repository(p) for name,p in originals.items()}
    source=Path(cfg['pilot_root'])
    inputs=read(base/'population.json')['source_hashes']
    source_before={name:sha(source/name) for name in inputs}
    result=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],cwd=REPO,capture_output=True,text=True)
    bash=shutil.which('bash')
    if sys.platform=='win32' and Path(r'C:\Program Files\Git\bin\bash.exe').exists():
        bash=r'C:\Program Files\Git\bin\bash.exe'
    syntax=[]
    for p in sorted(p for p in (REPO/'loni').glob('followup*') if p.suffix in ('.sh', '.sbatch')):
        checked=subprocess.run([bash,'-n',str(p)],capture_output=True,text=True) if bash else None
        syntax.append({'file':p.name,'passed':checked is not None and checked.returncode==0,
                       'output':checked.stderr if checked else 'bash unavailable'})
    after={name:repository(p) for name,p in originals.items()}
    commit=subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()
    status=subprocess.check_output(['git','-C',str(REPO),'status','--porcelain'],text=True).strip()
    report={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'code_commit':commit,
            'worktree_clean':not status,'tests_passed':result.returncode==0,'test_output':result.stdout+result.stderr,
            'loni_shell_syntax':syntax,'original_repositories_unchanged':{name:before[name]==after[name] for name in before},
            'source_prepared_files_unchanged':all(sha(source/name)==value for name,value in source_before.items()),
            'source_files_match_population_manifest':source_before==inputs,
            'pilot_modules_unchanged_from_parent':subprocess.check_output(['git','diff','92fadeb','--name-only','--','pilot'],cwd=REPO,text=True).strip()=='',
            'pilot_binding_available_locally':(base/'pilot_binding.json').exists(),
            'population':read(base/'population.json')['disjointness'],
            'cost':read(base/'reports/pre_outcome_cost.json'),
            'new_gpu_inference_executed_locally':False,'fresh_outcomes_scored_locally':False,
            'official_test_opened':False,'jobs_submitted':False}
    save(base/'reports/implementation_validation.json',report)
    print(result.stdout+result.stderr)
    print({k:report[k] for k in ('code_commit','tests_passed','worktree_clean','original_repositories_unchanged',
                                'source_prepared_files_unchanged','pilot_binding_available_locally','jobs_submitted')})
    return 0 if (result.returncode==0 and all(s['passed'] for s in syntax)
                 and all(report['original_repositories_unchanged'].values()) and report['source_prepared_files_unchanged']) else 1


if __name__=='__main__':
    raise SystemExit(main())
