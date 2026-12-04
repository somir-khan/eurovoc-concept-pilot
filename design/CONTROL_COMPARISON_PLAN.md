# Final bounded matched-weight control comparison: MPNet and E5

## Scope, expectation and stopping rule

This is a post-hoc, score-only extension on the original 2,000 training pseudo-queries and the same 6,918 documents already evaluated repeatedly. It is not independent confirmation. Keep all completed Paper 1, pilot, MPNet, E5 and mechanism code/results read-only. Use a new controlcheck package, separate checkout/branch and result root.

Before new scoring, record the expectation from existing comparisons: at beta=0.5 and the tuned beta=0.75, real trailed unrelated neighbours and its difference from shuffled residuals was unresolved. These settings bracket exact 2/3, but retrieval is nonlinear, so this does not predict an interpolated outcome. Beta=1 is outside the earlier grid and is a sensitivity/extrapolation, not interpolation or an optimal-weight estimate. All new real/no-graph matched results are already known from the completed mechanism analysis. Report these prior outcomes explicitly; favourable results are not assumed.

This closes the presently planned analysis series after every specified encoder, population, weight and control is reported. No adaptive new arms, seeds, weights, encoder or diagnostic search on the 6,918 documents follows automatically under this protocol. Reproducibility and correction of bugs remain permitted. Any explicitly authorized later study needs a separate protocol/root and must retain the data-reuse disclosure. Closing this series is not a permanent prohibition on future research or a claim of untouched data.

## Fixed settings and inputs

Exact beta=2/3 is the main diagnostic setting; beta=1 is a prespecified sensitivity. Compare real with unrelated-neighbour and shuffled-residual controls at each SAME beta, for both encoders. Both controls receive equal prominence; no winner, weight or permutation is selected from outcomes. No practical margin, significance gate or equivalence margin is introduced.

Retain the frozen query cohort (564 few-shot and 564 frequent concepts), all 7,201 candidates, source document order, encoder-specific calibration, source-token windows/max scoring, graph weight 0.25, empty-neighbour handling, positive-match RRF (constant 60, lexical weight 0.5), and support draws 17/29/43. Macro denominators contain cohort labels with evaluation positives; absent labels remain adjusted candidates. This is simulated zero support on concepts eligible for ten fit documents, not natural zero-shot evaluation.

Reuse frozen unrelated-neighbour score matrices with the original seed 20261201 and five shuffled-residual matrices with seeds 101/211/307/401/503. Preserve each encoder's original dense-rank/frequency/cohort strata and assignments; do not regenerate them from prototype-adjusted ranks. Reuse raw prototype/text/lexical scores and existing calibration. Real/no-graph matched hits come from the completed mechanism root, not new ranking or encoding. Reuse original zero-support real/no-graph/control hits. No new embeddings, calibration fitting, model training or GPU resources are required.

Authenticate the mechanism manifest, its pinned implementation/plan and all four completion proofs, including referenced hit files. Authenticate original control score recipes, code/model/data provenance, imported pointers and byte hashes; freeze these in the new manifest. Do not write into any completed root or invoke a completed pipeline to produce missing inputs.

## Reproduction guard before new scoring

For each encoder/population, rebuild each control's original rankings and occurrence hits at zero support and beta=0.5/0.75, for every support draw and all five shuffled variants. Compare full ordered top-200 lists and all gold hits exactly with their stored files, with matching document order. Finish this whole-population guard before computing ANY derived-weight control rankings for that encoder/population. Save computed counts, mismatches and IDs. A mismatch is an implementation/input problem, not a scientific outcome; publish no new-weight report until resolved. Resume only from authenticated successful chunks under the same frozen identity.

## New scoring and averaging

For each control use s_control=g_control+beta*(p_cal-t) on cohort columns; retain the control background scores elsewhere. Apply the unchanged RRF and stable top-200 policy. At beta=1 the constructions can include negative original-text coefficients, so do not describe all arms as convex mixtures.

Score each shuffled permutation separately, average HIT arrays within each support draw, then average equally across the three draws. Unrelated has one frozen graph and three draws. Real has three draws; it is not replicated as extra independent observations for five permutations. Never average scores before ranking or choose a seed. Intervals are conditional on recorded supports and the one unrelated graph/five permutations.

Main new endpoint: E_c(beta)=R_real(10,beta)-R_control(10,beta), few-shot macro recall@200. Also report frequent macro reference, absolute macro/micro recalls, and real/control benefits over matched no graph. Reuse zero-support E_c(0) and report descriptive J_c(beta)=E_c(0)-E_c(beta). Positive J means real's relative advantage declines; negative means it grows. Neither alone describes absolute real usefulness.

Use the same 5,000 paired document-bootstrap resamples, seed 20261201, across contrasts and bands on each document population. Preserve pairing across all methods/support averages. Report descriptive 95% intervals and per-support-draw points. No new confirmatory threshold and no equivalence inference from an interval crossing zero.

## Shuffled-control caveat

Writing the donor residual as r_pi(j), the pre-prototype shuffled score is t_j+r_pi(j). After adjustment it is (1-beta)t_j+beta*p_j+r_pi(j), not full unadjusted own text at positive beta. For connected cohort labels the real expression is (0.75-beta)t_j+0.25*n_j+beta*p_j. A shuffled donor may also be unchanged or depend on other shared text scores. Thus assignment, target-text structure and correlations with prototypes/ranks change together. This is a complementary control, not a pure isolation of relation semantics. Do not silently replace it with a new control family.

## Order and interpretation

Freeze the specification before any new scoring. Run/reproduce the original training queries first for both encoders. Then apply exactly the same fixed comparisons to the 6,918 already observed documents. Both unchanged query reports must be complete before the latter stage; no result-based gate or selection occurs. Stage completion records the bounded series as complete, with no automatic follow-up authorized.

* Real exceeds both controls consistently: evidence beyond these specified controls at the tested weights, with conditional attribution.
* Real beats unrelated but shuffled differences are uncertain: assignment-specific value remains unresolved under the stronger control.
* Controls improve over no graph and real-minus-control is uncertain: a generic route to a gain exists; this does not establish equivalence or that the real gain is generic smoothing.
* Real loses to a control despite beating no graph: the adjustment is useful relative to no graph but the real relation assignment is not favoured by that comparison.
* Results vary across encoders/weights: bound the claim accordingly; significance-label differences do not establish encoder differences.
* Uncertain differences: unresolved, not equivalent. No outcome rewrites prior numerical results or replication criteria.

Workload: 36 new rankings per document/encoder (2 weights x 3 support draws x [1 unrelated + 5 permutations]); 72,000 on training plus 249,048 on evaluation documents, or 321,048 per encoder. Exact original-control reproduction adds 42 rankings per document/encoder. These counts are not runtime promises.
