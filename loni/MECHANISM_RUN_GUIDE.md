# Separate matched-weight mechanism analysis

Use branch `matched-weight-mechanism` in NEW checkout `eurovoc-concept-mechanism`.
The only output root is NEW `eurovoc-concept-mechanism-results`, with `mpnet/` and `e5/` subdirectories.
The completed pilot, MPNet follow-up, E5 check and Paper 1 are read-only. These are post-result diagnostics on previously evaluated documents, not another confirmation. No script submits jobs automatically. No GPU resource is requested.

## Code handoff when ready

On Windows:

```powershell
Set-Location 'D:\Free Text Mapping\eurovoc-concept-mechanism'
git status --short
git log -1 --oneline
git push -u origin matched-weight-mechanism
```

On LONI, create a separate checkout/environment:

```bash
cd /ddnB/work/somir49/eurovoc-concept-pilot-work
git clone --branch matched-weight-mechanism --single-branch \
  git@github.com:somir-khan/eurovoc-concept-pilot.git eurovoc-concept-mechanism
cd eurovoc-concept-mechanism
git log -1 --oneline
deactivate 2>/dev/null || true
module load python/3.11.5-anaconda
bash loni/mechanism_setup.sh
source .venv/bin/activate
mkdir -p logs
python -m mechanism status
```

Pin/verify the mechanism release commit from the handoff before preparing. The source commits 60b7e13 and 1580bdf must remain available in Git history; do not make a shallow clone that excludes them. The setup installs CPU dependencies only; no model downloads, embeddings or Torch installation are required for this analysis. Do not run the inherited pilot/followup/e5 stage commands.

Default read-only inputs:

* `../eurovoc-concept-pilot-artifacts-r256` for inherited source identity checks;
* `../eurovoc-concept-followup-results` for completed MPNet scores;
* `../eurovoc-concept-e5-results` for completed E5 scores.

No code/data zip or new data transfer is needed. If paths differ, copy `mechanism.json` to ignored `mechanism.local.json` and change only the paths (`pilot_root`, `sources`, `artifacts`) before preparation. A saved score's `imported_path` must resolve to its original unchanged cache. Missing/changed source scores are errors, not a request to rerun completed pipelines. Do not change the expected source commits, weights, calibration or source settings to bypass a failure.

## Prepare and authenticate sources

When the user is ready to run:

```bash
set -o pipefail
prepare_job=$(sbatch --parsable loni/mechanism_prepare.sbatch | tail -n1)
[[ "$prepare_job" =~ ^[0-9]+$ ]] && echo "Prepare job: $prepare_job" || echo "BAD job id: '$prepare_job'"
sacct -j "$prepare_job" --format=JobID,JobName,State,ExitCode,Elapsed
```

Wait for COMPLETED / 0:0. Preparation authenticates both completed sources, their plans/code/calibration/document/cohort/support identities, score recipes/import pointers and source hit caches, and records byte hashes in `manifest.json`. It checks the recorded secondary weights are 0.75 for all five source families. It freezes the new specification before new rankings; it does not encode, fit, rank or select a method. All actual scientific sources must be present; local fixtures are never substituted for them.

## Run original training-query diagnostics first

Only after successful preparation:

```bash
query_job=$(sbatch --parsable loni/mechanism_query.sbatch | tail -n1)
[[ "$query_job" =~ ^[0-9]+$ ]] && echo "Query job: $query_job" || echo "BAD job id: '$query_job'"
sacct -j "$query_job" --format=JobID,JobName,State,ExitCode,Elapsed
```

The CPU array maps 0=MPNet, 1=E5, serial concurrency. Both tasks must finish. Inspect the original-ranking reproduction, uniform identity errors/ties, mask effects, Part B decomposition and C1/C2 contrasts. No outcome controls whether the next stage can run; only successful unchanged query completion is required.

```bash
python -m mechanism report --encoder mpnet --population query > logs/mechanism_mpnet_query.json
python -m mechanism report --encoder e5 --population query > logs/mechanism_e5_query.json
```

Each encoder has `reports/query.json`, `reports/query_contrasts.csv`, `reports/query_absolute_curves.csv` and per-draw audited checkpoints under `query/`. Read the reports before requesting the next stage. There is no new grid or model selection. Exact beta=2/3 and beta=1 apply to both no-graph and real arms. Beta=1 real is not a convex mixture.

## Separate diagnostics on the already evaluated 6,918 documents

Do not run until both query tasks and their review are complete. Apply identical choices; do not change weights after seeing training or evaluation results.

```bash
evaluation_job=$(sbatch --parsable loni/mechanism_fresh.sbatch | tail -n1)
[[ "$evaluation_job" =~ ^[0-9]+$ ]] && echo "Evaluation-diagnostics job: $evaluation_job" || echo "BAD job id: '$evaluation_job'"
sacct -j "$evaluation_job" --format=JobID,JobName,State,ExitCode,Elapsed
```

The `fresh` name follows the source population key; these documents are already observed. Each encoder writes only its own new output subdirectory. No source outputs or original replication verdicts are altered.

Print a compact comparison after completion:

```bash
python - <<'PY' | tee logs/mechanism_review.txt
import json
from pathlib import Path
from mechanism.state import settings, manifest
from mechanism.analysis import validated_report
cfg = settings()
manifest(cfg, True)
for population in ('query', 'fresh'):
    for encoder in ('mpnet', 'e5'):
        r = validated_report(cfg, encoder, population)
        print('\n===', encoder, population, '===')
        print('Original baselines reproduced:', r['original_baselines_reproduced'])
        print('Empty-neighbour concepts:', r['empty_neighbour_concepts'])
        print('Sign conventions:', json.dumps(r['sign_conventions'], indent=2))
        print('Direct-deficit decomposition:', json.dumps(r['deficit_decomposition'], indent=2))
        print('Few-shot contrasts:')
        print(json.dumps(r['contrasts']['few_shot'], indent=2))
        print('Frequent reference:')
        print(json.dumps(r['contrasts']['frequent'], indent=2))
        print('Algebra/mask diagnostics:')
        print(json.dumps(r['algebra_and_mask_audits'], indent=2))
        print('Decomposition closure:', r['decomposition_checks'])
        print('Closure by support draw:', r['by_support_draw_decomposition_checks'])
        print('By support draw:', json.dumps(r['by_support_draw_few_shot_pp'], indent=2))
        print('Scope:', r['scope'])
PY
```

Interpret C1 as existing real procedure versus the no-graph baseline corresponding to uniform shrinkage, and C2 as real versus no graph at the SAME new beta. The 95% intervals are descriptive; no equivalence/optimal-weight/semantic-isolation verdict follows automatically. Completed original interaction and endpoint findings remain unchanged. See `design/MECHANISM_PLAN.md` for the exact scope.

The `D.original_real_minus_original_shrinkage` and `D.matched_real_minus_original_shrinkage` contrasts hold original shrinkage fixed while raising real's beta. Negative values are deficits; positive values are advantages. Their intervals use direct paired bootstrap effects. Interaction signs use a different convention: positive means real's relative advantage falls with support, negative means it grows. Check the three new deficit closure errors in `decomposition_checks`, alongside the original Part B checks. A failure is an arithmetic/implementation problem, not a scientific outcome gate.

## Validation and resume

`python -m scripts.validate_mechanism` runs synthetic tests and preservation/shell checks only and saves `logs/mechanism_implementation_validation.json`. Real LONI input authentication, scheduling and scientific numerical results are not established by local synthetic tests.

Completed draw checkpoints may be reused only with the same manifest and implementation. An interrupted draw can be recomputed in this new root. Source byte changes, protocol changes or code changes after preparation require a new mechanism root, never overwriting a completed run.
