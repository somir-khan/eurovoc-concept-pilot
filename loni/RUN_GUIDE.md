# LONI handoff using Git for code

Code comes from Git. Transfer only eurovoc-concept-pilot-data.tar.gz separately; do not use the superseded combined code/data archive. No job is submitted by installation, configuration, or verification.

## Check out code and verify data

Push the reviewed local main branch to your chosen Git remote, then clone that remote on LONI. No remote is created or pushed by this implementation.

Extract the data archive into a new workspace outside Paper 1. It contains prepared artifacts, small historical drift references, and HANDOFF_MANIFEST.json, but no code or model weights.

Example layout:

- WORK/eurovoc-concept-pilot: Git checkout.
- WORK/eurovoc-concept-pilot-artifacts: prepared inputs and later outputs.
- WORK/pilot_sources: small legacy drift references.
- WORK/HANDOFF_MANIFEST.json: required code commit and file hashes.

After extraction, read expected_git_commit from HANDOFF_MANIFEST.json and check out that exact commit in the code repository. Use the site's Python 3.11/3.12 module:

~~~bash
cd eurovoc-concept-pilot
git checkout <expected_git_commit>
python3 scripts/configure_loni.py --manifest ../HANDOFF_MANIFEST.json
bash loni/setup.sh
source .venv/bin/activate
export HF_HOME="$PWD/../pilot-models"
python loni/download_models.py
mkdir -p logs
python -m pilot status
~~~

The configuration script verifies code/data hashes and writes ignored local.json with this machine's paths. It does not change tracked config.json or the experimental constants. The checkout may live in a different parent directory if an explicit manifest path is supplied. Download models on a login node; compute jobs are offline.

## Encode and review Stage R

~~~bash
sbatch loni/encode_queries.sbatch
~~~

After both encoder tasks complete:

~~~bash
sbatch loni/select.sbatch
~~~

This job runs R only and writes reports/r_proposal.json without freezing R or running A/B. Inspect the four main configurations, source-length strata, training-only sensitivities, prefix truncation audits, and post-selection uncertainty. A stronger sensitivity should be considered before continuing; no configuration changes automatically.

Finalize the prescribed main-grid winner after that review:

~~~bash
python -m pilot finalize-r --reason "Record the actual training representation/sensitivity review."
sbatch loni/select_ab.sbatch
~~~

The second job selects A/B on training queries and prints cohort cost and training-precision alternatives. Stage R finalization is a review checkpoint, not an extra statistical gate. Do not expand the query population after retrieval comparisons.

## Development and fresh text

~~~bash
sbatch loni/encode_dev.sbatch
~~~

Both encoder tasks first report drift on the saved overlap sample, then encode all 6,000 documents freshly. No mixed-cache import occurs by default. After both finish:

~~~bash
sbatch loni/ab_dev.sbatch
sbatch loni/text_controls.sbatch
~~~

Both require frozen R/A/B choices and full dev embeddings. Inspect frequency-stratified B interactions, the 24-case export, undersized-cell counts, fresh/null text, and A's paired comparisons. Annotation fields remain empty until qualitative review.

## C cohort and training diagnostics

The estimates for 100/150/200 concepts per band include a training-only zero-support precision proxy, not a power calculation for I_C. Inspect unique encoding volume, query support coverage, interval width, and a GPU benchmark before recording the cohort rationale.

~~~bash
python -m pilot cohort --per-band 150 --rationale "Replace with the actual pre-C cost/precision rationale."
sbatch loni/encode_support.sbatch
~~~

Do not copy the placeholder rationale as evidence of a review. No positive A/B outcome is required. If A has no eligible structural setting, C uses its predeclared parent-text fallback; the text-control job must be complete.

After support encoding and text controls finish:

~~~bash
sbatch loni/c_analysis.sbatch
~~~

This job fits the training-only calibration and runs training C, then stops. Inspect raw/calibrated score distributions by support level, shuffled support, overlap, endpoint benefits, and the real/null comparison before dev C. Disagreement does not automatically trigger new fitting or gate C. An invalid comparison may require a protocol revision; never edit frozen calibration files to force a result.

## Dev C and collection

When the training diagnostics have been reviewed:

~~~bash
sbatch loni/c_dev.sbatch
~~~

This separate job runs dev C and the evidence ledger. A started C run rejects changed calibration, supports, cohort, or settings. Real absolute I_C >= 2 points remains primary; the null comparison is secondary. Endpoint benefits have no added point threshold. Supported persistent harm favours graph omission, not automatically a learned gate.

Collect code commit, reports, selections, manifests, and logs. Cached matrix identities reject incompatible code/settings. Keep code fixed during a run. A code or protocol revision requires a new run root or deliberate recomputation, not an overwrite switch.

All jobs retain the earlier gpu2/loni_driftaudit conventions, which still require actual cluster verification. Local tests and historical reproduction do not establish successful GPU inference, scheduling, or new full-dev graph results.
