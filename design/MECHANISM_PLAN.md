# Matched-weight mechanism analysis: MPNet and E5

## Status and question

This is a separate post-result, CPU-only analysis of frozen scores. It does not modify, replace or reconfirm the completed Paper 1, pilot, MPNet follow-up or E5 robustness runs. It asks how much shrinkage's advantage follows from effective prototype weighting, what remains from the empty-neighbour mask, and whether the real graph residual helps at the same prototype weight. No publication/replication verdict is automatically changed.

Source MPNet commit: `60b7e1312cf87cb8a577938342bfc99fc0701963`. Source E5 commit: `1580bdf6092fd5cffe8f2f2388b08e12ea643257`. Both completed source roots, their frozen implementations and input identities must authenticate before the new root is prepared. Read actual stored scores/calibration/hits, including imported score pointers; never reconstruct missing scores from pasted tables or invoke a source pipeline to create them.

## Fixed data and reuse

Keep the 2,000 training pseudo-queries, 6,918 already evaluated query-partition documents, query cohort of 564 few-shot and 564 frequent concepts, 7,201 candidates, support draws 17/29/43, each encoder's existing calibration, source max-window representation and positive-match lexical RRF (constant 60, lexical weight 0.5). Prototype adjustments remain cohort-only. All candidate competitors remain present. Zero support is simulated on eligible concepts with at least ten fit documents.

Reuse text, real-graph, masked-shrinkage, lexical and raw ten-shot prototype matrices, plus the original zero/ten-shot hits and candidate lists at beta=0.5/0.75. No embedding reads, new encodings, calibration fitting, model training, downloads or GPU jobs are required. Matrices are opened read-only and byte hashes are frozen in the new manifest. Authenticate stored original hit identities and reproduce original candidate lists and all gold hits before accepting new reports.

## Part A: effective-weight identity

Let u=p_cal-t on cohort columns at positive support and zero elsewhere. N_beta=t+beta*u. Uniform shrinkage would be U_beta=0.75*t+0.25*mean(t)+beta*u=0.75*N_(beta/0.75)+0.25*mean(t), with the mean over all candidates in a document. It is a document-level scalar. Dense/lexical fusion is rank-based, so the uniform positive affine transform preserves mathematical order. The actual masked shrinkage excludes empty-neighbour concepts.

At each support draw, verify this identity numerically and record dense ordering, fused candidate order/membership discrepancies and exact/near ties. Score-error tolerance is 1e-6 for the float32 numerical diagnostic; rank discrepancies are reported rather than hidden or forced to zero. At zero support verify uniform shrinkage against original no graph as well.

## Part B: decompose the original shrinkage gain

Use the two fixed mappings: original beta=0.5 -> exact 2/3 (main mechanism analysis), and original beta=0.75 -> 1 (secondary sensitivity). Do not substitute rounded 0.67 or select weights from outcomes.

At ten supports decompose R(S_beta)-R(N_beta) into [R(N_gamma)-R(N_beta)] + [R(S_beta)-R(N_gamma)], gamma=beta/0.75. Further decompose the latter into [R(S_beta)-R(U_beta)] + [R(U_beta)-R(N_gamma)]. The components respectively quantify prototype reweighting, masked-versus-uniform behaviour and numerical ranking differences. Check occurrence-level additive closure before reporting.

Compare original masked versus uniform candidate lists and recovered/lost gold positives, distinguishing empty/nonempty-neighbour labels. Empty-neighbour labels can displace connected labels; do not restrict effects to labels whose own scores changed. Counts are per document/draw; draws are not independent replications. Report the connected-label score discrepancy to distinguish the mask from numerical reconstruction errors.

## Part C: two different questions

C1 compares the original real beta=0.5 against no graph at 2/3, and original real beta=0.75 against no graph at 1. It explains the completed procedures against baselines corresponding to uniform shrinkage. It does not isolate graph addition at a fixed beta.

C2 adds real at exact 2/3 and 1 and compares real versus no graph at each same beta. Compute real as g+beta*(p_cal-t) on cohort columns and preserve existing background scores. For cohort labels with neighbours, beta=1 yields p_cal+0.25*(neighbour_mean-t): a prototype plus graph residual with a negative own-text coefficient, not a convex mixture. No graph at beta=1 uses calibrated prototypes only on cohort columns; it is not prototype-only retrieval across every candidate.

For both C1 and C2 report the existing real-minus-no-graph zero-support reference, ten-support endpoint, and their descriptive change across support. Also report the effect of raising real's beta. Retain all completed interaction estimates, original thresholds and replication verdicts unchanged; no new threshold or equivalence claim is introduced.

Interaction signs: positive means real's advantage over the specified no-graph comparator decreases from zero to ten supports; negative means it increases. C1 is [R(G,0)-R(N,0)]-[R(G_beta,10)-R(N_gamma,10)]; C2 substitutes G_gamma in the ten-support term. These signs describe relative performance, not whether real's absolute benefit falls or grows.

## Direct deficits and closure checks

At ten supports explicitly report D_original=R(G_beta)-R(S_beta) and D_matched=R(G_gamma)-R(S_beta). Keep original shrinkage beta fixed in BOTH comparisons. Negative values mean real loses to shrinkage; positive values mean it wins. Increasing a negative deficit toward zero can be described as reducing the deficit, without establishing equivalence.

Check the three-term identity D_original=[R(G_beta)-R(G_gamma)]+[R(G_gamma)-R(N_gamma)]+[R(N_gamma)-R(S_beta)]. In report keys this is -C2.real_weight_change + C2.same_weight_real_minus_no_graph - B.remaining_shrinkage_minus_matched. Also check D_matched=C2.same_weight_real_minus_no_graph-B.remaining_shrinkage_minus_matched and D_matched-D_original=C2.real_weight_change.

Evaluate these closure errors on occurrence-level draw averages and on each individual support draw, with tolerance 1e-12. Add the direct deficits to the shared paired bootstrap, frequent reference and per-draw reports. Compute their intervals from the paired hit differences; never subtract confidence-interval endpoints. These additions require no new rankings, weights, data or thresholds.

## Order, outputs and uncertainty

Freeze this specification, implementation, exact weights, source code/score/calibration/hit/document identities and output paths in a new manifest before scoring. Run both encoders on the original training queries first, then both on the 6,918 documents with identical predetermined choices. Both query reports must be complete and unchanged before the latter stage; this is an execution dependency, not an outcome gate. Do not tune anything from new results. All stages are post-result, including training diagnostics.

Use few-shot macro recall@200 as main outcome and frequent macro recall as reference; include absolute micro/macro coverage and recall. Average occurrence hits over the three fixed draws. Use 5,000 paired document-bootstrap resamples, seed 20261201, shared across contrasts and bands (and matching document populations across encoders). Report descriptive 95% intervals and per-draw point estimates. Source support draws overlap; they are not independent replication units. Intervals crossing zero do not establish equivalence. No best-weight, semantic-isolation or new confirmation claim follows automatically.

New ranking conditions are limited to no graph/real at 2/3 and 1, plus uniform-shrinkage verification at the two original betas. Original rankings are recomputed only to reproduce and reuse their frozen results. Draw-level checkpoints allow resuming under the same manifest; changed code/specification requires a new root. Completed source results are never overwritten.

## Interpretation

* Uniform shrinkage and matched no graph rank identically: effective-weight equivalence holds computationally.
* Original masked shrinkage differs: report mask-related competition separately from measured numerical discrepancies.
* Increasing real's beta reduces its deficit: channel balance matters; this does not prove equivalence or fully explain the deficit.
* Real exceeds no graph at the same beta with a positive descriptive interval: this graph residual helps under that setting.
* Real loses with a negative descriptive interval: this residual hurts under that setting, with beta=1's non-convex construction disclosed.
* An uncertain residual: direction/practical size remains unresolved, not equivalent.

No third encoder, broader weight sweep, learned gate or new qualitative sample is part of this minimum. The original B 24-case review remains separate.
