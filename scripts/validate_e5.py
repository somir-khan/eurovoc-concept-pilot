"""Local/synthetic validation only; never prepares or scores scientific E5 data."""
import datetime
from pathlib import Path
import shutil
import subprocess
import sys

from pilot.io import REPO, save, sha
from scripts.validate_followup import repository
from e5.state import settings


def inputs(directory):
    directory = Path(directory)
    paths = [p for folder in ('data', 'selections', 'supports') for p in (directory/folder).glob('*') if p.is_file()]
    paths += [p for p in directory.glob('*.json') if p.is_file()]
    return {str(p.relative_to(directory)):sha(p) for p in paths}


def main():
    cfg = settings()
    originals = {n:REPO.parent/n for n in ('p1_eurovoc48','eurovoc-concept-pilot','eurovoc-concept-followup')
                 if (REPO.parent/n/'.git').exists()}
    before = {n:repository(p) for n,p in originals.items()}
    source_before = {k:inputs(cfg[k]) for k in ('pilot_root','followup_root')}
    result = subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],
                            cwd=REPO,capture_output=True,text=True)
    bash = shutil.which('bash')
    if sys.platform == 'win32' and Path(r'C:\Program Files\Git\bin\bash.exe').exists():
        bash = r'C:\Program Files\Git\bin\bash.exe'
    syntax = []
    for p in sorted(p for p in (REPO/'loni').glob('e5*') if p.suffix in ('.sh','.sbatch')):
        r = subprocess.run([bash,'-n',str(p)],capture_output=True,text=True) if bash else None
        syntax.append({'file':p.name,'passed':r is not None and r.returncode==0,
                       'output':r.stderr if r else 'bash unavailable'})
    report = {'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'code_commit':subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip(),
              'worktree_status':subprocess.check_output(['git','-C',str(REPO),'status','--porcelain'],text=True).strip(),
              'tests_passed':result.returncode==0,'test_output':result.stdout+result.stderr,
              'loni_shell_syntax':syntax,
              'original_repositories_unchanged':{n:repository(p)==before[n] for n,p in originals.items()},
              'prepared_sources_unchanged':{k:inputs(cfg[k])==v for k,v in source_before.items()},
              'inherited_pilot_modules_unchanged':subprocess.check_output(
                  ['git','-C',str(REPO),'diff','60b7e13','--name-only','--','pilot'],text=True).strip()=='',
              'remote_cache_audit_executed':False,'real_e5_inference_executed':False,
              'real_evaluation_scored':False,'jobs_submitted':False}
    save(REPO/'logs/e5_implementation_validation.json',report)
    print(result.stdout+result.stderr)
    print({k:v for k,v in report.items() if k not in ('test_output','worktree_status')})
    return 0 if (result.returncode==0 and all(x['passed'] for x in syntax)
                 and all(report['original_repositories_unchanged'].values())
                 and all(report['prepared_sources_unchanged'].values())
                 and report['inherited_pilot_modules_unchanged']) else 1


if __name__ == '__main__':
    raise SystemExit(main())
