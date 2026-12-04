"""Synthetic mechanism validation, shell checks and original-root preservation."""
import datetime
from pathlib import Path
import shutil
import subprocess
import sys

from pilot.io import REPO, save, sha
from scripts.validate_followup import repository
from scripts.validate_e5 import inputs
from mechanism.state import implementation, settings


def main():
    cfg=settings()
    originals={n:REPO.parent/n for n in ('p1_eurovoc48','eurovoc-concept-pilot','eurovoc-concept-followup','eurovoc-concept-e5')
               if (REPO.parent/n/'.git').exists()}
    before={n:repository(p) for n,p in originals.items()}
    sources={'pilot':cfg['pilot_root'],**cfg['sources']}
    source_before={n:inputs(p) for n,p in sources.items()}
    tested=implementation()
    result=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],
                          cwd=REPO,capture_output=True,text=True)
    bash=shutil.which('bash')
    if sys.platform=='win32' and Path(r'C:\Program Files\Git\bin\bash.exe').exists():
        bash=r'C:\Program Files\Git\bin\bash.exe'
    syntax=[]
    for p in sorted(p for p in (REPO/'loni').glob('mechanism*') if p.suffix in ('.sh','.sbatch')):
        r=subprocess.run([bash,'-n',str(p)],capture_output=True,text=True) if bash else None
        syntax.append({'file':p.name,'passed':r is not None and r.returncode==0,'output':r.stderr if r else 'bash unavailable'})
    report={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'code_commit':subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip(),
            'tested_implementation':tested,'tested_implementation_unchanged':implementation()==tested,
            'tests_passed':result.returncode==0,'test_output':result.stdout+result.stderr,
            'loni_shell_syntax':syntax,
            'original_repositories_unchanged':{n:repository(p)==before[n] for n,p in originals.items()},
            'source_inputs_unchanged':{n:inputs(p)==source_before[n] for n,p in sources.items()},
            'inherited_scientific_modules_unchanged':subprocess.check_output(
                ['git','-C',str(REPO),'diff','1580bdf','--name-only','--','pilot','followup','e5'],text=True).strip()=='',
            'actual_source_roots_available':{n:Path(p).is_dir() for n,p in sources.items()},
            'loni_source_authentication_executed':False,'scientific_diagnostics_executed':False,
            'new_encoding_or_calibration':False,'jobs_submitted':False}
    save(REPO/'logs/mechanism_implementation_validation.json',report)
    print(result.stdout+result.stderr)
    print({k:v for k,v in report.items() if k not in ('test_output','tested_implementation')})
    return 0 if (result.returncode==0 and all(x['passed'] for x in syntax)
                 and all(report['original_repositories_unchanged'].values())
                 and all(report['source_inputs_unchanged'].values()) and report['tested_implementation_unchanged']
                 and report['inherited_scientific_modules_unchanged']) else 1


if __name__=='__main__':
    raise SystemExit(main())
