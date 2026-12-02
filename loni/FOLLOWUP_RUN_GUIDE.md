# Direction 2 follow-up: separate Git checkout and result root

Do not update the completed pilot checkout or its environment for this study. Code is on branch `direction2-followup`; no code/data zip is required. Prepared train/query/support assets already exist on LONI and are read-only inputs. No script submits another job.

## Deliver code using Git

On Windows, push from the NEW checkout when ready:

```powershell
Set-Location 'D:\Free Text Mapping\eurovoc-concept-followup'
git status --short
git log -1 --oneline
git push -u origin direction2-followup
```

On LONI, use the directory containing the existing pilot checkout and artifact root:

```bash
cd /ddnB/work/somir49/eurovoc-concept-pilot-work
git clone --branch direction2-followup --single-branch \
  git@github.com:somir-khan/eurovoc-concept-pilot.git eurovoc-concept-followup
cd eurovoc-concept-followup
module load python/3.11.5-anaconda
bash loni/followup_setup.sh
source .venv/bin/activate
mkdir -p logs
```

This creates a separate environment. Reuse the existing `../pilot-models` Hugging Face cache (or export PILOT_HF_HOME to its actual path). The pinned model revisions are unchanged. Do not run the inherited pilot setup, migration, selection or confirmation commands in place of the follow-up commands.

Default paths are the sibling `eurovoc-concept-pilot-artifacts-r256` source and NEW `eurovoc-concept-followup-results` destination. If yours differ, configure them before preparing:

```bash
python -m followup \
  --pilot-root /absolute/path/to/eurovoc-concept-pilot-artifacts-r256 \
  --artifacts /absolute/path/to/NEW-eurovoc-concept-followup-results configure
```

`followup.local.json` is ignored by Git. Source paths must refer to the completed pilot, including its actual frozen A/R/cohort/calibration selections and supports. Missing selections/calibration are rejected, never recreated from pasted numbers.

## Population freeze, coverage and cost

When you choose to execute the prepared jobs:

```bash
sbatch loni/followup_prepare.sbatch
```

This freezes all 6,918 unused query IDs and records normalized-text/ID disjointness. It verifies and binds the actual query cohort (564 per band), model/graph/calibration identities, and source inputs. It writes `population.json`, `pilot_binding.json`, `reports/coverage.json`, and `reports/pre_outcome_cost.json` only under the new root.

Inspect count/coverage and encoding volume. Do not change the cohort to increase coverage. A new root is required for any changed protocol. If a local machine has only prepared data and lacks the LONI selections, `python -m followup prepare --population-only` is available for a population/cost audit; it cannot enable selection or confirmation without binding the real pilot inputs.

## Training selection and fresh embeddings

After prepare completes successfully, these two jobs may run independently:

```bash
sbatch loni/followup_select.sbatch
sbatch loni/followup_encode.sbatch
```

The CPU selection job scores only the original 2,000 queries. It evaluates no-graph reference, real, unrelated, shrinkage and five fixed residual permutations, all weights {0,0.25,0.5,0.75}, and shared-weight raw sensitivity. It writes the complete training grid, comparator ranking, post-selection winner/runner-up diagnostic and equal-budget weights, then freezes `selection.json` and `analysis.json` before fresh scoring. No-graph is never a comparator candidate; the selected primary is never replaced by a better-looking fresh control.

Exact compatible query text/lexical/prototype score caches are imported read-only after checking recipe, inherited pilot implementation, document order, shapes and bytes. Other follow-up scores are computed in the new root. Source embedding vectors are checked against text/model metadata. Existing concept/support/query vectors are not re-encoded because follow-up code changed.

The GPU job encodes only missing fresh MPNet u256 documents. It authenticates and reuses any existing matching cache, saves new vectors/audits under the follow-up root, and never computes fresh retrieval outcomes. It uses the same tokenizer, window boundaries, formatting and pooling; window overflow fails instead of silently truncating.

## Separate fresh confirmation

After BOTH training selection and fresh encoding complete successfully, inspect `reports/training_selection.json` and run, only when ready:

```bash
sbatch loni/followup_confirm.sbatch
```

This checks the complete analysis freeze, locks `FRESH_SCORING_STARTED.json`, and evaluates all fresh documents. Changes to code, settings, source selections/supports/calibration, prepared data, cost/coverage or chosen comparator are rejected. Rerunning confirmation under identical identities is allowed; it does not retune anything. Training selection is prohibited after fresh scoring starts.

The confirmation job may take longer than encoding: it evaluates multiple controls, weights and paired bootstrap summaries. The inherited 8-hour/96-GB templates are site-verification starting points, not measured runtime promises. `gpu2`, `loni_driftaudit` and A100 conventions follow the existing project; actual scheduling remains unverified until used.

## Review outputs

```bash
python -m followup status
python -m followup report
```

- `reports/all_controls.csv`: equal main-table prominence for all THREE controls, training score/rank, primary marker, endpoints, Delta and intervals.
- `reports/final.json`: frozen primary screen, all controls, no-graph benefits, secondary optimized comparisons, raw sensitivity, draw estimates and endpoint-aware next step.
- `reports/fresh_curves.csv`: absolute macro/micro recall, frequency and leaf/non-leaf coverage; no-graph remains visible.
- `reports/query_permutation_audit.json`, `fresh_permutation_audit.json`: singleton-cell and unchanged-assignment totals by fixed seed.
- `reports/query_identity_checks.json`, `fresh_identity_checks.json`: computed weight-zero score and per-document hit comparisons for every document and all variants, using one fixed support draw. The same combine/RRF/hit path is executed even on resumed runs; mismatch counts and failing IDs are recorded, and failures stop selection/confirmation. The files also report computed zero-weight interactions, not assumed identities.
- `hits/`, `scores/`: authenticated follow-up caches and saved candidates/contributions.

Primary Delta passes only if abs(point)>=1 point and its paired 95% document interval excludes zero. This is not a claim the true effect exceeds one point. Review endpoints and no-graph benefits before choosing a research path. Selected-control endpoints include 95% and conservative 97.5% intervals; concept resampling is composition sensitivity, not a second gate. Control seeds/draws are not independent replications.

Nothing in this guide or implementation closes the unfinished B case/text audit, authorizes the official test, or guarantees graph semantics, novelty or publication readiness.
