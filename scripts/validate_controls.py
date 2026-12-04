"""Synthetic validation and read-only preservation of every completed source."""
import datetime
from pathlib import Path
import shutil
import subprocess
import sys

from pilot.io import REPO, save
from scripts.validate_followup import repository
from scripts.validate_e5 import inputs
from controlcheck.state import implementation, settings


def main():
    cfg=settings()
    originals={n:REPO.parent/n for n in ('p1_eurovoc48','eurovoc-concept-pilot','eurovoc-concept-followup',
                'eurovoc-concept-e5','eurovoc-concept-mechanism') if (REPO.parent/n/'.git').exists()}
    before={n:repository(p) for n,p in originals.items()}
    roots={'pilot':cfg['pilot_root'],'mechanism':cfg['mechanism_root'],**cfg['sources']}
    source_before={n:inputs(p) for n,p in roots.items()}; tested=implementation()
    r=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],cwd=REPO,capture_output=True,text=True)
    bash=shutil.which('bash')
    if sys.platform=='win32' and Path(r'C:\Program Files\Git\bin\bash.exe').exists(): bash=r'C:\Program Files\Git\bin\bash.exe'
    syntax=[]
    for p in sorted(p for p in (REPO/'loni').glob('controls*') if p.suffix in ('.sh','.sbatch')):
        checked=subprocess.run([bash,'-n',str(p)],capture_output=True,text=True) if bash else None
        syntax.append({'file':p.name,'passed':checked is not None and checked.returncode==0,
                       'output':checked.stderr if checked else 'bash unavailable'})
    report={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'code_commit':subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip(),
        'tested_implementation':tested,'tested_implementation_unchanged':implementation()==tested,
        'tests_passed':r.returncode==0,'test_output':r.stdout+r.stderr,'loni_shell_syntax':syntax,
        'original_repositories_unchanged':{n:repository(p)==before[n] for n,p in originals.items()},
        'source_inputs_unchanged':{n:inputs(p)==source_before[n] for n,p in roots.items()},
        'inherited_modules_unchanged':subprocess.check_output(['git','-C',str(REPO),'diff','bea8c1f','--name-only','--',
            'pilot','followup','e5','mechanism'],text=True).strip()=='',
        'actual_source_roots_available':{n:Path(p).is_dir() for n,p in roots.items()},
        'loni_authentication_executed':False,'scientific_diagnostics_executed':False,
        'new_encoding_or_calibration':False,'jobs_submitted':False}
    save(REPO/'logs/controls_implementation_validation.json',report)
    print(r.stdout+r.stderr)
    print({k:v for k,v in report.items() if k not in ('test_output','tested_implementation')})
    return 0 if (r.returncode==0 and all(x['passed'] for x in syntax) and report['tested_implementation_unchanged']
        and all(report['original_repositories_unchanged'].values()) and all(report['source_inputs_unchanged'].values())
        and report['inherited_modules_unchanged']) else 1


if __name__=='__main__': raise SystemExit(main())
