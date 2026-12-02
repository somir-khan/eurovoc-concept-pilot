# Direction 2 follow-up amendment ? approved implementation specification

Approved scope: all 6,918 fresh documents, the frozen query cohort (564 concepts per band), the proposed generic controls, and LONI preparation without job submission. The completed pilot and Paper 1 are read-only. This follow-up has a separate checkout, branch and result root.

## Scientific question and primary estimand

Let R_a(k) be few-shot macro candidate recall@200. The new primary is Delta = [R_real(0) - R_control(0)] - [R_real(10) - R_control(10)]. Positive Delta means the real graph's relative advantage declines with support; negative Delta means it grows. The original pilot's primary real I_C and its 2-point rule remain unchanged.

The follow-up effort screen is abs(Delta_hat) >= 1 percentage point AND a paired 95% document-bootstrap interval excluding zero. Either sign counts. This does not show the underlying effect exceeds one point, establish graph superiority, or certify a paper. The stronger CI-beyond-one rule and formal equivalence claims are not adopted.

## Pilot deviation

The planned prototype-weight sensitivity {0, 0.25, 0.5, 0.75} was not run in the pilot: calibrated, raw, shuffled-support and null calls all used 0.5. The fixed-weight result stands. The follow-up grid is new work, not retroactive pilot completion. B's 24-case review and fresh-text length/truncation audit remain separate unfinished interpretation tasks and are not prerequisites for this follow-up.

## Frozen population and provenance

Keep all 7,201 candidates. Original frequency bands are zero-shot=0, few-shot=1..50, frequent>50. Use the frozen query cohort in both selection and confirmation: 564 few-shot and 564 frequent concepts; all 1,128 receive prototype adjustments even if some have no fresh positives. Macro recall includes cohort concepts with evaluation positives, counting misses in denominators. Report absent concepts separately without changing the intervention cohort.

Selection uses the original 2,000 pseudo-queries. Confirmation uses all remaining query-pool records: 8,918 - 2,000 = 6,918, in original hash order. These are separate from fit/support documents. Record ID and NFKC/casefold/whitespace-normalized text disjointness from selection and fit documents, source hashes, exact ID lists and coverage before scoring. Do not improve coverage by replacing documents or concepts. The previously observed official test remains excluded. Prior dev results motivated this study; fresh-document validation is not untouched-concept validation.

Verify the imported source A selection is score.all.0.25, the frozen primary is MPNet u256/max, the query cohort is the stated size/order, calibration was fit on training pseudo-queries with fit-side supports and levels 1/5/10 equally weighted, and its query IDs equal the original 2,000. Do not reconstruct missing calibration or selections. Record and validate their hashes.

## Arms and combination

Use MPNet max over 256-source-token windows, fixed 64-token BM25 and pilot RRF settings. Retain support seeds 17,29,43 and frozen pooled affine calibration. For cohort columns, TD=t+beta*(p_cal-t), TGD=g+beta*(p_cal-t); outside them, retain each arm's original t/g score. Combine at document level, then apply fixed RRF.

- No graph: g=t. Reference only; never a primary comparator candidate.
- Real: original all-neighbour score propagation with blend 0.25.
- Unrelated: exactly the pilot count-matched unrelated-neighbour construction and seed.
- Shrinkage: g=0.75*t+0.25*mean(t over all 7,201 concepts), on the same nonempty-neighbour mask as real; identity for empty neighbours. This is not magnitude-matched.
- Shuffled residuals: permute real g-t within each document, within original dense-rank band (top200,201..500,501+), original frequency band and cohort membership. Keep empty-neighbour concepts unchanged. No gold/prototype inputs. Seeds 101,211,307,401,503; keep each permutation fixed across k, support seeds and weights. Report singleton cells and unchanged assignments. No outcome-driven merging, seed selection or magnitude-matched extra arm.

Compute rankings per permutation and support draw; average gold-hit contributions, not scores before ranking. Randomized draws are not independent replications. Shuffling preserves within-stratum residual distributions but not all dependencies, so it is a complementary control, not a perfect semantic placebo.

## Training selection and sensitivity

The primary shared beta is 0.5. Select among unrelated, shrinkage and shuffled-residual families by highest training k=10 few-shot macro recall@200, averaging fixed draws/permutations. Exact ties use stable configuration ID. Never select by interaction, k=0, dev, fresh outcomes or best permutation seed. Freeze the winner before confirmation and keep it primary regardless of fresh results.

Record all candidate scores/ranks and selected-minus-runner-up gap with a paired document interval labelled post-selection diagnostic, not independent confirmation or another gate. Do not enlarge selection data to clarify the winner.

For secondary equal-budget performance comparisons, each arm selects beta from {0,0.25,0.5,0.75} by the same training k=10 objective; ties prefer smaller beta then configuration ID. Freeze calibration across arms/levels/weights. Report the full grid and selected weights. Raw-score sensitivity remains secondary at shared beta=0.5.

At beta=0, TD=T and TGD=TG: each arm's ten-support ranking equals its own zero-support ranking, so real I_C and comparative Delta are zero (documented numerical tolerance). Graph arms do not become text-only.

## Freeze order and resource planning

1. Freeze population IDs, cohort rule, normalization and input hashes; record coverage and pre-outcome cost.
2. Evaluate/tune only the original training pseudo-queries.
3. Freeze control winner, gap diagnostic, weights, implementation, calibration, support/data/coverage/cost/amendment hashes and the 1-point rule.
4. Score all fresh records once under that analysis freeze. Encoding alone may be prepared earlier, but no outcome scoring or fresh-driven changes are permitted.

Estimate token/window counts, existing cache availability, matrix storage and missing encoding volume before outcomes. Do not promise runtime without observed throughput. Reuse authenticated query/concept/support embeddings and exact compatible score matrices read-only; changed implementations/recipes require new follow-up matrices. Never bypass authentication or overwrite the pilot. Use a separate result root, outside both source repositories and source results.

## Uncertainty and equal reporting prominence

Use 5,000 shared paired document-bootstrap resamples, seed 20261201, across endpoints, arms and draw averages. Report a paired leaf/non-leaf-stratified concept-composition interval for Delta, not a second gate. Intervals are conditional on recorded supports and control construction; report support overlap and draw-specific estimates.

Give all three controls equal main-report prominence: training score/rank, primary marker, E0, E10, Delta, document intervals and Delta concept sensitivity. Report absolute few-shot/frequent macro/micro recall and benefits versus no graph alongside them. There remains only one confirmatory primary. Other controls remain prespecified secondaries and cannot replace it. For selected-control endpoints report ordinary 95% intervals and 97.5% intervals for formal two-endpoint familywise superiority claims; other secondary intervals are descriptive.

If the old unrelated control is selected, the primary repeats the form of the pilot's comparative interaction with a different fixed cohort and fresh documents; it is not by itself a confirmation against the stronger new controls. Do not exclude it to force a new winner.

## Endpoint-aware decisions

Passing the interaction screen requires endpoint/reference interpretation before choosing the next research step. A supported real-over-control endpoint advantage can motivate incremental relational-value work under that control. An endpoint reversal motivates changing-relative-performance analysis. Losing at both endpoints despite a clear interaction motivates generic/adverse ranking-effect analysis, not automatic graph-method development. Uncertain endpoints leave value attribution unresolved while any supported interaction remains reportable.

A precise sub-one-point interaction does not meet the practical screen; a wide interval crossing zero is inconclusive. A narrow interval excluding one-point effects argues against that practical interaction under this specification, not shared mechanism. Generic controls reproducing useful gains demonstrate a generic route, not a causal decomposition. The strongest relational claim is incremental value beyond these specified controls under these conditions, and requires endpoint evidence. No numerical pass certifies novelty, a learned method, or publication readiness.

## Status

This implementation is authorized for preparation and testing only; no LONI job submission is authorized. Fresh results must not be fabricated from local synthetic tests. Preserve the complete pilot and its unresolved B review. Record execution identities and all planned comparisons, including unsuccessful ones.
