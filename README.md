# EuroVoc concept retrieval pilot

An independent implementation of the agreed direction-selection pilot. Paper 1 is a read-only input source. The current protocol snapshot is in [design/PILOT_PLAN.md](design/PILOT_PLAN.md).

## Current evidence

- The historical E5 baseline was independently recomputed from window vectors: **396/1,124 tail positives**, 35.2313% candidate recall@200 on the 982-document subset. Frequent recall is 39.3594%.
- All **6,000 dev IDs** are prepared. Training-only normalization/deduplication excluded 13 records; 36,069 fit documents and 8,918 pseudo-query-pool documents remain.
- The initial 2,000-query sample has **1,419 tail positives over 962 concepts**, including 423 non-leaf occurrences. Natural zero-shot positives cannot occur in training queries.
- Local tests cover the scoring/statistical invariants and a **synthetic** Râ†’Aâ†’Bâ†’C integration. Synthetic test outputs are not scientific results.
- The user supplied completed LONI training Stage R outputs. MPNet R256-max had 43.62% training tail recall@200 versus R64-max 41.01%; promotion is a documented training-informed amendment before dev evaluation. See [design/R256_AMENDMENT.md](design/R256_AMENDMENT.md). These supplied results were not independently recomputed locally. No new GPU/dev experiment or job was run by this update.

## Isolation and layout

This folder is its own Git repository, outside the Paper 1 worktree. Code has no runtime imports from Paper 1. Configuration points at its source data read-only, and at a separate artifact directory. Never point artifacts into the old repository.

- `pilot/`: data preparation, graph, scoring, inference, stages, support/calibration, metrics, CLI.
- `tests/`: scientific invariants and synthetic integration.
- `config.json`: portable paths and explicit protocol constants.
- `loni/`: job templates inherited from the project's LONI account/partition conventions.
- `scripts/package_loni.py`: a **data-only** handoff with prepared train/dev inputs, reports, and small historical drift references. Code is delivered through Git at the commit named in the data manifest. No raw test member, code tree, or model weights are included.
- `scripts/configure_loni.py`: verifies the Git checkout and transferred inputs, then writes ignored machine-local paths.

The separate artifact directory stores manifests, source hashes, raw text records, frozen selections, embeddings, resumable score matrices, and reports. Source hashes include the governing plan and Paper 1 commit. Paths are excluded from the experimental configuration digest to allow an identical prepared run to move to LONI.

## Local commands

Run from this repository. Use `.venv/Scripts/python.exe` on Windows, or the activated environment's `python` on LONI:

```text
python -m pilot environment
python -m pilot prepare
python -m pilot reproduce
python -m pilot status
python -m unittest discover -s tests -v
```

The newly created local environment has NumPy 2.2.6 and tokenizers 0.22.1 copied from existing installed packages. It does not modify the broken old environment. A fresh installation uses `python -m pip install -e .`; GPU inference requires `.[inference]` and a compatible PyTorch/CUDA build.

Before comparing retrieval configurations, finalize the pseudo-query count with a reason:

```text
python -m pilot finalize-queries --reason "Recorded support counts and encoding budget justify retaining 2,000 queries."
```

If counts justify expansion instead, use `extend-queries --limit N --reason ...` once **before** finalization or any retrieval scores. Changing config, query IDs, or a frozen selection is rejected rather than silently reusing incompatible results.

## LONI run order

The detailed handoff is [loni/RUN_GUIDE.md](loni/RUN_GUIDE.md). In brief:

1. Install the pinned environment and download pinned E5/MPNet revisions on a login node.
2. Existing LONI runs migrate to a separate R256 root and reuse authenticated query embeddings; fresh installs run both query-encoding tasks, including sensitivities.
3. Run R to produce the amended MPNet u256/max proposal plus four unchanged R64 references. Review its sensitivities, then explicitly finalize R before the separate A/B training-selection job. No dev retuning.
4. Encode R64 references for both encoders and the additional MPNet u256 primary across all 6,000 dev documents; inspect R64 overlap drift reports. The default does not mix old/new dev embeddings.
5. Run R/A/B dev reports and fresh B text controls. The 24-case export requires qualitative review; annotation is not fabricated.
6. Choose and freeze a manageable C cohort from cost and training-side precision diagnostics, then encode the unique support union with MPNet u256. Prototype means use that same kind. The precision proxy is not a power calculation for I_C. A/B success is **not** a prerequisite.
7. Fit the train-only calibration and run training C in one job. Inspect its diagnostics before the separate dev C job. Real few-shot I_C stays primary and the null difference secondary.

No command reads or evaluates the old test split. No command trains an adapter or silently submits remote work.

## Reading results

- `reports/reproduction.json`: real-data reproduction, not a new method result.
- `reports/r_query.csv`, `selections/r.json`: four frozen configurations and locked selection.
- `reports/r_proposal.json`: reviewed before explicit R finalization; R tables include disjoint source-length strata.
- `reports/a_dev.csv`, `direction1_retrieval.json`: A5â€“A2 paired tail gain and same-pair frequent point-loss guardrail.
- `reports/b_dev_*`: counterfactual ranks, two-sided I_B, fresh/null text, and qualitative export.
- `reports/b_case_cells.json`: requested/exported counts and undersized cells; B also reports few-shot/zero-shot strata.
- `reports/a_dev_secondary_comparisons.json`: paired comparisons against A0 and all four frozen references; A5â€“A2 remains primary.
- `supports/overlap.json`: fit-pool sizes and duplicate/overlapping support sets.
- `reports/c_*`: calibrated/raw/shuffled support, few-shot primary real I_C, secondary null interaction and paired difference, endpoint benefits, and document/concept intervals.

Post-selection pseudo-query intervals are descriptive, not confirmation of superiority. Frequent point-loss checks are not noninferiority tests. Null/concept intervals qualify interpretation rather than add a gate. A changing harmful effect does not justify a learned gate when always omitting graph information is the simpler alternative.

## Validation limits

GPU inference, fresh-cache drift, LONI scheduling, and full-size scientific stages remain unverified until actually run. Job templates preserve the earlier `gpu2`, `loni_driftaudit`, A100, 96-GB conventions; site/module availability must be checked on the actual cluster. The implementation is an executable pilot candidate, not evidence that either research direction works.

## Pre-upload corrections

RRF gives lexical credit only to strictly positive BM25 matches; zero-score concepts keep dense credit only. Prefix encoding saves native token retention audits. Neighbour text is checked after decode/retokenization before batching. C checks the identity of an existing dev run rather than overwriting it. Review checkpoints are implemented by separate submissions, not performance thresholds.

Use the new data-only archive and Git workflow. The older combined eurovoc-concept-pilot-loni.tar.gz is superseded and must not be used for this revision.

## R256 update for existing runs

Use the [migration commands](loni/RUN_GUIDE.md) before any selection/dev scoring. The script preserves the original artifact root and exact finalized queries, authenticates/reuses embeddings, records old/new protocol and plan identities, and activates a separate amended run. CPU score matrices are recomputed under the new code; raw vector inference is not repeated solely because implementation hashes changed. Keep 64-token lexical BM25 and all four R64 references. The new data-only archive is eurovoc-concept-pilot-r256-data.tar.gz, pinned to the reviewed Git commit. Existing LONI installations need only the Git update and local migration, not another data upload.
