# Matched-weight real versus generic controls

This branch adds the separate CPU-only `controlcheck` package. Read
[the bounded plan](design/CONTROL_COMPARISON_PLAN.md) and
[the Git/LONI guide](loni/CONTROLS_RUN_GUIDE.md). Completed runs are read-only.
Use `python -m controlcheck`; inherited scientific packages remain unchanged.

## Historical mechanism-analysis documentation

This branch adds a separate CPU-only package and result root for post-result MPNet/E5 mechanism diagnostics.
Start with [the mechanism plan](design/MECHANISM_PLAN.md) and
[the Git/LONI handoff](loni/MECHANISM_RUN_GUIDE.md). Use `python -m mechanism` for this analysis.
All completed runs are read-only; inherited `pilot/`, `followup/` and `e5/` code remains unchanged.

## Historical E5 robustness documentation

This branch prepares E5 robustness in a separate checkout and result root. Start with
[the E5 protocol](design/E5_ROBUSTNESS.md) and [the E5 LONI guide](loni/E5_RUN_GUIDE.md).
Use `python -m e5` for this study. Completed MPNet runs and Paper 1 are read-only.
The inherited MPNet implementation and its historical documentation follow below.

## Historical MPNet follow-up documentation

A separate checkout/branch and result root implementing the approved follow-up. The completed EuroVoc pilot and Paper 1 are read-only. The inherited `pilot/` modules are unchanged, so compatible pilot caches can be authenticated without altering the completed experiment.

## Fixed study

- All 6,918 fresh documents from the unused query partition; original 2,000 queries remain selection-only.
- Frozen query cohort: 564 few-shot and 564 frequent concepts; all 7,201 candidates retained.
- MPNet u256/max, fixed 64-token lexical channel, imported calibration/supports, shared beta=0.5.
- Real graph versus unrelated, relation-free shrinkage and five residual permutations. No-graph is reference only.
- Training selection by ten-support few-shot macro recall; deterministic ties and post-selection gap diagnostic. The primary winner stays fixed.
- Full beta grid {0,0.25,0.5,0.75} is NEW work, disclosing its omission from the pilot.
- Primary Delta = [real-control at 0] - [real-control at 10]; abs(point)>=1 pp plus paired 95% interval excluding zero. Equal prominence for all controls, separate inferential status, endpoint-aware interpretation.

Read [the amendment](design/FOLLOWUP_AMENDMENT.md) and [the Git/LONI guide](loni/FOLLOWUP_RUN_GUIDE.md).

## Entry point

Use `python -m followup`, not the inherited pilot CLI. Commands are configure, prepare, bind, cost, encode-fresh, select, confirm, status and report. No command submits jobs. Preparation/encoding never evaluates fresh outcomes; confirmation requires a frozen analysis and imported real pilot inputs. Paths can be configured through ignored followup.local.json.

All new scientific outputs go to `../eurovoc-concept-followup-results`. Source embeddings and exact compatible scores are read-only inputs. Missing compatible scores are recomputed in the new root, not overwritten in the pilot. New GPU work is limited to missing fresh-document embeddings; support vectors are reused.

## Local evidence and limitations

The local prepared data confirms 6,918 fresh records, zero ID/normalized overlap with selection/fit, 4,846,260 source tokens and 22,396 expected u256 windows. These are actual population/cost counts, not new retrieval results. Frozen pilot selections/calibration exist on LONI and are not fabricated locally; local preparation can stop at the population stage. Tests use synthetic frozen pilot fixtures and exercise the complete follow-up. Actual new GPU inference, fresh scientific outcomes and cluster scheduling are not locally validated.

Run tests with `python -m unittest discover -s tests -v`. The validation recorder is `python -m scripts.validate_followup` after population preparation. Keep the original checkout and environment unchanged; install a new environment only in this checkout.
