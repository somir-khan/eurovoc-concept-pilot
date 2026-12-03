# Separate E5 robustness checkout and result root

The branch is `e5-robustness`. Preserve all completed checkouts, environments and roots. No code zip or data transfer is needed: the required pilot and completed MPNet follow-up inputs already exist on LONI. No script submits jobs automatically. Do not run inherited pilot/followup commands to initialize this study.

## Push and clone when ready

On Windows:

```powershell
Set-Location 'D:\Free Text Mapping\eurovoc-concept-e5'
git status --short
git log -1 --oneline
git push -u origin e5-robustness
```

On LONI:

```bash
cd /ddnB/work/somir49/eurovoc-concept-pilot-work
git clone --branch e5-robustness --single-branch \
  git@github.com:somir-khan/eurovoc-concept-pilot.git eurovoc-concept-e5
cd eurovoc-concept-e5
module load python/3.11.5-anaconda
bash loni/e5_setup.sh
source .venv/bin/activate
mkdir -p logs
python -m unittest discover -s tests -v
python -m e5 status
```

For the full local/synthetic preservation and shell-syntax record, run
`python -m scripts.validate_e5`. It writes only `logs/e5_implementation_validation.json`
in this checkout and does not prepare or score the scientific E5 population.

The setup creates this checkout's separate environment. The jobs reuse `../pilot-models` via HF_HOME, and use offline pinned inference. If E5 weights are not cached, stage the pinned revision with the existing model-download setup on a network-enabled node before submitting inference; do not change the revision. Do not run a full pilot preparation/model-selection pipeline.

Default read-only inputs are `../eurovoc-concept-pilot-artifacts-r256` and `../eurovoc-concept-followup-results`. The NEW output is `../eurovoc-concept-e5-results`. For different paths, copy `e5.json` to ignored `e5.local.json` and change ONLY these three paths before preparation. The output guard rejects overlaps with completed roots and checkouts. Model/recipe overrides are not a deployment option.

## Stages, with inspection between them

Submit these stages separately, waiting for successful completion each time. These are commands for the user to run, not an automatic chain:

```bash
set -o pipefail
prepare_job=$(sbatch --parsable loni/e5_prepare.sbatch | tail -n1)
[[ "$prepare_job" =~ ^[0-9]+$ ]] && echo "Prepare job: $prepare_job" || echo "BAD job id: '$prepare_job'"
sacct -j "$prepare_job" --format=JobID,JobName,State,ExitCode,Elapsed
```

Inspect `reports/cache_audit_before_encoding.json` (summary plus full file ledger), `reports/pre_outcome_cost.json`, `reports/coverage.json`, and `e5_binding.json`. Exact remote compatible/missing counts come from this audit; they are not assumed from local directory listings. It hashes and freezes the prefix/recipe before any E5 encoding. It counts the query-cohort support union rather than the larger both-cohort union. Incompatible original files are never overwritten.

```bash
encode_job=$(sbatch --parsable loni/e5_encode.sbatch | tail -n1)
[[ "$encode_job" =~ ^[0-9]+$ ]] && echo "Encode job: $encode_job" || echo "BAD job id: '$encode_job'"
```

Inspect completion, `encoding_receipt.json` and `reports/encoding.json`. Source caches are read-only; new vectors go only under the E5 root. The receipt hashes every used file. No model is loaded if all vectors can be reused.

```bash
calibrate_job=$(sbatch --parsable loni/e5_calibrate.sbatch | tail -n1)
[[ "$calibrate_job" =~ ^[0-9]+$ ]] && echo "Calibration job: $calibrate_job" || echo "BAD job id: '$calibrate_job'"
```

Review `calibration.json` and `reports/e5_training_score_distributions.json`. These use the original 2,000 queries and fit-side supports only. No parameters come from the 6,918 evaluation outcomes. The new transform is E5-specific; the pilot MPNet calibration remains preserved as provenance.

```bash
freeze_job=$(sbatch --parsable loni/e5_freeze.sbatch | tail -n1)
[[ "$freeze_job" =~ ^[0-9]+$ ]] && echo "Freeze job: $freeze_job" || echo "BAD job id: '$freeze_job'"
```

Review `selection.json`, `reports/query_identity_checks.json` and `analysis.json`. The E5 ranking is diagnostic: shrinkage stays primary even if another control wins the E5 training ranking. Primary beta stays 0.5; the existing weight grid affects secondary performance comparisons only. All-document beta-zero identities are computed. No evaluation scoring has started.

Only after those stages and their review, run the separate evaluation job when ready:

```bash
evaluate_job=$(sbatch --parsable loni/e5_evaluate.sbatch | tail -n1)
[[ "$evaluate_job" =~ ^[0-9]+$ ]] && echo "Evaluation job: $evaluate_job" || echo "BAD job id: '$evaluate_job'"
```

Print the completed reports:

```bash
python -m e5 report
python - <<'PY'
import json
from pathlib import Path
from e5.state import settings
from pilot.io import read
r = Path(settings()['artifacts']) / 'reports'
f = read(r / 'final.json')
for name in ('primary_comparator', 'primary_delta', 'encoder_robustness', 'all_controls',
             'reference_benefits', 'equal_budget_endpoint10_secondary'):
    print('\n' + name)
    print(json.dumps(f[name], indent=2))
PY
```

Interpretation follows `design/E5_ROBUSTNESS.md`. A positive >=1-point interaction with a paired 95% interval above zero replicates the MPNet direction. The stronger endpoint-reversal claim additionally needs the existing 97.5% endpoint intervals. A significant negative interaction may pass the two-sided screen but does not replicate MPNet's direction. Secondary controls are not extra primary gates. These documents are already observed with MPNet; no output should describe this as a second untouched-document confirmation.
