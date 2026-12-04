# Bounded matched-weight control comparison

Branch: `matched-weight-controls`. New checkout: `eurovoc-concept-controls`. New result root: `eurovoc-concept-controls-results`, with `mpnet/` and `e5/` subdirectories. All prior checkouts and result roots remain read-only. No script submits another job or requests a GPU.

## Git and CPU environment

When ready to transfer the code, on Windows:

```powershell
Set-Location 'D:\Free Text Mapping\eurovoc-concept-controls'
git status --short
git log -1 --oneline
git push -u origin matched-weight-controls
```

On LONI:

```bash
cd /ddnB/work/somir49/eurovoc-concept-pilot-work
git clone --branch matched-weight-controls --single-branch \
  git@github.com:somir-khan/eurovoc-concept-pilot.git eurovoc-concept-controls
cd eurovoc-concept-controls
git log -1 --oneline
deactivate 2>/dev/null || true
module load python/3.11.5-anaconda
bash loni/controls_setup.sh
source .venv/bin/activate
mkdir -p logs
python -m controlcheck status
```

Pin/verify the release commit supplied in the handoff. Keep full history: source commits 60b7e13, 1580bdf and bea8c1f must remain available. The setup installs CPU dependencies and runs synthetic tests only. No model downloads, vector reads, encoding or calibration fitting are required. Use `python -m controlcheck` for this study; do not run inherited pipelines against completed outputs.

Default inputs are the sibling pilot artifact root, completed MPNet/E5 result roots and completed `eurovoc-concept-mechanism-results`. There is no new data package. If paths differ, copy `controls.json` to ignored `controls.local.json` and edit only `pilot_root`, `sources`, `mechanism_root`, `artifacts` before preparation. Imported score pointers must still resolve to their original bytes; do not overwrite or regenerate a completed source to fix a missing input.

## Prepare: authenticate inputs and freeze the specification

Commands below are for the user to run when ready. No jobs have been submitted by the implementation tool.

```bash
set -o pipefail
prepare_job=$(sbatch --parsable loni/controls_prepare.sbatch | tail -n1)
[[ "$prepare_job" =~ ^[0-9]+$ ]] && echo "Prepare job: $prepare_job" || echo "BAD job id: '$prepare_job'"
sacct -j "$prepare_job" --format=JobID,JobName,State,ExitCode,Elapsed
```

Wait for COMPLETED/0:0. This verifies mechanism manifest/code/plan and all four completion proofs, source control recipes, imported pointers, old hit identities, seeds and bytes. It freezes `manifest.json` in the new root. It performs no new retrieval ranking. Inspect the recorded prior outcomes, scope and workload. There are 249,048 new evaluation rankings per encoder plus 72,000 query rankings; original-control reproduction is additional work, not included in that figure.

## Original-query analysis and reproduction guard

After successful preparation:

```bash
query_job=$(sbatch --parsable loni/controls_query.sbatch | tail -n1)
[[ "$query_job" =~ ^[0-9]+$ ]] && echo "Query job: $query_job" || echo "BAD job id: '$query_job'"
sacct -j "$query_job" --format=JobID,JobName,State,ExitCode,Elapsed
```

Array mapping: 0=MPNet, 1=E5, serial concurrency. Each task FIRST reconstructs every control variant's ordered candidates/hits at zero and original beta=.5/.75 for all original 2,000 queries. Only if all 42 conditions per document reproduce exactly does it rank the controls at exact 2/3 and 1. The guard records computed per-condition counts/mismatches and first failing IDs under `<encoder>/query/reproduction/`. It does not rely on a literal verification flag.

A failure writes a failed guard and stops before derived-weight rankings/reports. Investigate rather than bypassing it. Successful guard/draw chunks can resume under the same manifest. Changed implementation/protocol requires a new root.

Review both query results before the separate evaluation-document stage:

```bash
python -m controlcheck report --encoder mpnet --population query > logs/controls_mpnet_query.json
python -m controlcheck report --encoder e5 --population query > logs/controls_e5_query.json
```

## Same fixed comparisons on the 6,918 already observed documents

Only after both unchanged query reports are complete and reviewed:

```bash
evaluation_job=$(sbatch --parsable loni/controls_fresh.sbatch | tail -n1)
[[ "$evaluation_job" =~ ^[0-9]+$ ]] && echo "Evaluation diagnostics job: $evaluation_job" || echo "BAD job id: '$evaluation_job'"
sacct -j "$evaluation_job" --format=JobID,JobName,State,ExitCode,Elapsed
```

This is post hoc, not fresh confirmation. The `fresh` name matches the inherited population key. Each task repeats the whole-population original-control guard before ranking the two new weights. No method/seed/weight is selected from query or evaluation outcomes. Both controls are always reported equally prominently. Real/no-graph matched hits are imported from the completed mechanism proofs, not reranked.

## Print results

```bash
python - <<'PY' | tee logs/controls_review.txt
import json
from controlcheck.state import settings, manifest
from controlcheck.analysis import validated_report
cfg = settings()
manifest(cfg, True)
for population in ('query', 'fresh'):
    for encoder in ('mpnet', 'e5'):
        r = validated_report(cfg, encoder, population)
        print('\n===', encoder, population, '===')
        print('Reproduction:', json.dumps(r['reproduction'], indent=2))
        for band in ('few_shot', 'frequent'):
            print('\n', band)
            print(json.dumps(r['comparisons'][band], indent=2))
        print('By support draw:', json.dumps(r['by_support_draw_few_shot_endpoint10_pp'], indent=2))
        print('Prior results:', json.dumps(r['known_prior_results'], indent=2))
        print('Averaging:', r['averaging'])
        print('Shuffled caveat:', r['shuffled_caveat'])
        print('Generic-gain caveat:', r['generic_gain_caveat'])
        print('Scope:', r['scope'])
PY
```

`endpoint10` is real minus control at the SAME beta. `interaction` is zero real-minus-control minus ten real-minus-control: positive means the relative advantage declines with support, negative means it grows. `real_minus_no_graph` and `control_minus_no_graph` place both interventions against the matched reference. All intervals are descriptive paired 95% intervals, not equivalence tests or new practical gates. Beta=2/3 is the main diagnostic, beta=1 a sensitivity outside the old grid.

Reports/CSVs are under each encoder's `reports/`; new hit arrays/checkpoints live under `query/` or `fresh/`. After all four reports complete, `series_complete.json` records the bounded series as closed with no automatic follow-up authorized. Reproducibility/bug corrections remain permitted; future explicitly requested research needs a separate protocol/root. No original result or replication verdict is changed.

## Local validation

Run `python -m scripts.validate_controls` for synthetic tests, shell syntax and completed-root preservation checks. Its log is `logs/controls_implementation_validation.json`. Local synthetic evidence does not establish actual LONI cache authentication, scheduling or scientific outcomes. Nothing in the scripts automatically submits any job.
