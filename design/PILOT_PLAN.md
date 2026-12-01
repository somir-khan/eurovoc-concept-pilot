# Pilot plan for choosing concept retrieval or supervision transfer

Created November 30, 2026; amended December 1, 2026. Exploratory decision pilot implemented in a separate repository. Training-only Stage R has run on LONI; the R256 amendment below is authorized before new dev scoring. Paper 1 is unchanged.

## Purpose and evidence status

Choose between direction 1, selective concept relationships for retrieval, and direction 2, how concept knowledge helps as labelled support changes. Run reproduction, a small representation comparison, A/B diagnostics, and manageable C before committing to an adapter. All main comparisons use the full 6,000 development documents. This is exploratory work, not independent confirmation or a novelty claim.

Historical children-score results are unverified leads: the scratch script and outputs are unavailable, about a dozen settings were tried on the same dev documents, and one encoder was used. Neither those numbers nor the unresolved parent-vector row is a replication target. Children-score propagation leaves leaf scores unchanged; leaf losses can arise when other concepts take slots. This does not establish vector blurring. Sibling-overlap and specificity explanations remain hypotheses.

## Separate repository and reuse

Use an independent Git repository named eurovoc-concept-pilot, outside the Paper 1 Git worktree. Put new code, configuration, dependencies, manifests, and reporting tools there. Access old assets through configurable read-only paths; adapt small utilities with provenance rather than importing the old repository at runtime. Record the Paper 1 commit and external input/cache hashes. Keep new results separate and large data, weights, and caches outside Git.

Existing paths below are relative to D:\Free Text Mapping:

| Asset | Location and use |
| --- | --- |
| Concepts and frequencies | p1_eurovoc48/inputs/concepts_en.jsonl, concept_reader_text_en.jsonl, label_frequencies.csv. Reuse aligned IDs, text, graph assertions, and original training bands. |
| Reproduction subset | p1_eurovoc48/inputs/dev_windows.jsonl.gz contains the 982 historical long documents. |
| Full corpus | data/p0_sources/dataset.zip, explicit train.jsonl and dev.jsonl members; outputs/p0_rev8_v3_2026-11-16/document_audit.csv supplies the full-dev audit. |
| Cached vectors | p1_results/results/e5/embeddings/ and p1_results/results/mpnet/embeddings/. Audit compatible concept/window caches for the 982 documents; encode missing full-dev and pseudo-query vectors. Historical prefix archives exist but may not match the new prefix recipe. |
| Pinned inference and utilities | p1_eurovoc48/models.lock.json, model_runtime.py, p1lib.py, p3_stats.py. Adapt inference, stable ranking, metrics, and paired resampling; existing loaders assume 982 documents. |

Build graph tables, lexical/hybrid scoring, full-vocabulary rankings, counterfactual diagnostics, and support sampling. Use the separate pilot environment and pinned LONI inference setup; leave the old Python environment unchanged. Old reranker caches cover only old candidates.

## Common data and evaluation rules

- Keep all 7,201 candidates. Frequent means more than 50 original training documents; few-shot means 1 to 50; natural zero-shot means zero. Tail always means pooled 0 to 50.
- Preserve all 6,000 dev IDs for R and A–C. C evaluates its selected concepts across those same documents. Retain the 982 IDs for reproduction and length-stratified reporting. The 396/1,124 baseline applies only to historical E5 64-token maximum retrieval on that subset.
- Deduplication must not remove dev IDs. Exclude training copies matching any normalized dev text. Deduplicate remaining training texts deterministically, then hash-split into 80% fit/support and 20% pseudo-queries, seed 20261130. Recompute usable support; original frequency bands remain unchanged.
- Select up to 2,000 pseudo-queries by hash across all lengths, without a long-document filter. Preserve header, recitals, main-body construction, source tokenizer, and window boundaries. Handle texts shorter than one window explicitly. Record length distributions and positives/concepts by band and leaf status before tuning.
- Before comparing any retrieval settings, inspect the actual pseudo-query counts and usable concept support. If these justify more queries within the encoding budget, permit one deterministic extension of the same hash-ordered sample from the query partition. Record the reason, final size, and IDs before setting comparisons; do not expand because a preferred setting narrowly loses. Independent-positive precision calculations are illustrative only; document dependence can change uncertainty in either direction.
- Select settings on training pseudo-queries and freeze before new dev scoring. Disclose prior dev use. The observed official test is excluded and cannot later be called untouched. Dev text/labels never fit prototypes, calibration, or generated descriptions.
- Primary budget is candidate recall@200; 100 and 500 are secondary. Report micro/macro recall, positives, supported concepts, and document counts. Macro recall includes only concepts with evaluation positives; candidate misses remain in denominators.
- Save scripts before running, plus model revisions, settings, ID order, hashes, supports, candidates, per-gold ranks, and metric contributions. Resolve score ties by concept ID. No scratch-only runs.

## Reproduction and cache checks

Reproduce 396/1,124 from the compatible historical cache on the 982 IDs. This checks inherited data/scoring; it neither selects the primary retriever nor predicts full-dev recall.

Re-encode an overlapping sample before combining old and new caches. Compare vectors, score differences, and candidate entries/exits under identical recipes. Explain systematic drift before pooling. Bitwise equality across hardware is not required. Report fresh-inference hit changes rather than changing inputs to force agreement; record numerical tolerances before checking.

## Stage R Amended primary and four frozen R64 references

Retain pinned E5 and MPNet with the following four R64 references on identical pseudo-queries and all 6,000 dev documents. The amended primary is an additional MPNet R256-max configuration, not a replacement or relabelling of these references:

| Encoder | R64-max | R64-centroid |
| --- | --- | --- |
| intfloat/e5-base-v2 | Maximum concept cosine across all 64-token windows | Normalize mean window vector and score concepts once |
| sentence-transformers/all-mpnet-base-v2 | Same operation in MPNet space | Same centroid operation in MPNet space |

Both cover the full text. Centroids need no additional document encoding. Never mix encoder spaces. Mean window-dot-product ranking equals normalized-centroid ranking for unit concepts, apart from ties; neither jointly encodes all document tokens.

MPNet is required as a stronger historical reference: earlier tail candidate recall on the 982 documents was 35.23% for E5 and 45.91% for MPNet. E5 was selected for a downstream pipeline, not best standalone retrieval. These development-selected numbers do not establish the full-dev winner.

The original selection ranked the four R64 configurations by training micro tail recall@200, with configuration-ID ties. On December 1, before new dev scoring or A?C selection, promote **MPNet R256-max** through a documented training-informed amendment: use all 256-source-token windows and maximum concept cosine across them. The complete frozen recipe includes encoder, window kind (u256), aggregation (max), pinned model and existing window-boundary policy. Keep the four R64 configurations as references and their original main-grid ranking as descriptive history. Do not silently turn R64-centroid into R256-centroid or add a new representation sweep. Report frequent outcomes and uncertainty; no new selection threshold is added. Keep the amended primary after dev scoring even if another configuration leads there.

### Training-only sensitivities

Check prefix and 256-token maximum representations with both encoders on the same pseudo-queries only. Configured total input limits are **512 for E5 and 384 for MPNet**, including prefix and special tokens, irrespective of positional capacity. A prefix covers full text only when it fits; record truncation. Do not silently truncate windows or drop query IDs.

These checks do not require full-dev encoding or wider A–C sweeps. If they materially challenge the retained configurations, record the issue and reconsider the bounded comparison before dev scoring rather than ignore a stronger alternative.

Report the amended primary and four frozen R64 references at 100/200/500, by frequency, leaf status, and length. Timing/storage support planning, not selection. Remove the R graph-probe sweep and mandatory secondary-representation checks in B/C. Long-context encoders and broader representation robustness are deferred.

## Experiment A Test structural opportunity against hybrid retrieval

Use the locked MPNet u256/max recipe for document scoring throughout A?C, including fresh/null-text controls, prototype scoring and training-side cohort precision. Build support-document means from the same u256 embeddings, then construct prototypes by the existing recipe. Use the same document representation separately for each channel before document-level combination. Keep one lexical channel: BM25 over original concept text, queried with all original 64-token windows and maximum BM25 per concept. It does not change between dense maximum and centroid configurations. Pin tokenization and BM25 defaults.

| Arm | Definition |
| --- | --- |
| A0 | Original concept vectors with primary dense scoring. |
| A1 | Fixed window-level BM25. |
| A2 | Reciprocal-rank fusion of A0/A1; constant 60; lexical:dense weights {0.5, 1, 2}, tuned on pseudo-queries. |
| A3 | Normalized convex blend of original and mean-neighbour vectors; weights {0.25, 0.5}; separate parent, child, sibling, related, and all-neighbour variants. |
| A4 | One convex blend of full dense scores and mean neighbour scores, using the same types/weights; no iteration. |
| A5 | Selected structural scores inside A2, with unchanged lexical channel/fusion. |

Use identity for empty neighbourhoods. Keep multiple parents, derive children from broader assertions, deduplicate siblings, and exclude self-links. Use symmetric related assertions, marking inferred reverses. Validate endpoints and the in-universe DAG.

An A3/A4 variant is eligible for the recommended structural setting if its frequent-band micro recall@200 drops by at most 1 percentage point relative to A0 under the selected Stage R configuration, measured on the same training pseudo-queries. Among eligible variants, select the highest micro tail recall@200; exact ties prefer smaller blend then stable ID. If none is eligible, retain A0 as the safe reference. Report the best ineligible variant, when present, as a diagnostic with its trade-off. This eligibility rule does not prohibit C.

A intentionally selects by micro recall to prioritize positive-occurrence coverage; B selects by macro recall to give concepts equal weight in its diagnostic setting. Report both metrics for every evaluated variant so the distinct selection objectives remain visible.

Direction 1's primary development comparison is A5 minus A2 on **pooled-tail micro candidate recall@200 across all 6,000 dev documents**. A retrieval gain meets the pilot criterion when the point difference is at least +2 percentage points and its paired document-bootstrap interval excludes zero. Compute the frequent-band micro recall difference on this same A5/A2 dev pair; a point loss of at most 1 percentage point passes the pilot loss guardrail. Report its uncertainty, but do not describe that point-loss check as demonstrated noninferiority or borrow the training-side A3/A4-versus-A0 eligibility result.

Report gain/loss versus A0/A2 and the four frozen references. No additional hybrid sweep for an unguarded R winner is required. A4 success alone supports score propagation, not a representation claim. Gains over a weak baseline do not establish general retrieval superiority.

## Experiment B Separate representation change from displacement

### Text and score controls

For children-score propagation, assert leaf-score invariance before ranking. Leaves can still lose to changing competitors.

Freshly embed own text plus parent, child, sibling, or related text, including relation markers and neighbour labels/aliases. Use at most eight neighbours per type in stable ID order. Preserve own text first, cap content at min(480, encoder capacity after formatting), and record truncation. Include an own-only baseline under the same budget and an unrelated-neighbour control matched by count and approximate token length. Diagnose numerical drift only for identical text recipes.

For each gold concept i, hold document scoring fixed and retain all 7,200 competitors:

| Ranking | Target score | Competitor scores |
| --- | --- | --- |
| Original | Original | Original |
| Own change only | Modified | Original |
| Competition only | Original | Modified |
| Complete intervention | Modified | Modified |

Save scores, ranks, entry/exit at 200, and margin to the 200th-highest competitor. Margin change equals own-score change minus competitor-threshold change; recall/rank changes do not add linearly. Diagnostics precede lexical fusion; actual hybrid outcomes are separate. Leaf-only/non-leaf-only retrieval is secondary.

### Primary selection and interaction

Choose the primary parent/sibling/related vector-pooling setting by highest training **pooled-tail macro recall@200 under the complete intervention**. Exact ties prefer smaller weight, then stable relation ID. Do not select the largest interaction. Lock the setting and fresh-text counterpart before dev scoring. Child interventions remain secondary because having children is itself group-dependent.

For pooled-tail groups q in {leaf, non-leaf}, use identical supported concepts within each method comparison:

I_B = (R_own,leaf - R_base,leaf) - (R_own,non-leaf - R_base,non-leaf).

R is macro recall@200. Bootstrap the complete interaction directly with shared document draws. A negative interaction need not mean absolute leaf harm; report each subgroup change. Show few-shot/zero-shot strata where supported. The own-change ranking is a per-target counterfactual, not one deployable list. Text richness/depth/overlap are exploratory explanations, not proof of a causal leaf effect.

I_B is two-sided: either leaves or non-leaves may benefit more. Interpret it alongside A's retrieval evidence. Retrieval gain plus an interpretable, sufficiently precise own-change interaction and consistent fresh-text evidence motivates direction-sensitive adaptation. Retrieval gain without that mechanism evidence supports retaining a simpler structural result, not asserting the mechanism or automatically choosing propagation. Insufficient B precision leaves the mechanism unresolved; it is not evidence of uniform effects or a choice of architecture.

Inspect **24 cases**, up to six per leaf/non-leaf by recovered/lost cell. Record undersized cells and unresolved explanations. This is a qualitative diagnostic, not validated passage annotation. Fresh-text consistency supports a representation explanation; displacement alone does not establish blurring.

## Experiment C Test support interaction at manageable scale

### Cohort and cost review

Verified full-dev upper bounds before fit exclusions:

| Original train minimum | Dev-positive minimum | Concepts | Few-shot | Few-shot non-leaves |
| --- | --- | --- | --- | --- |
| 10 | 1 | 1,708 | 969 | 296 |
| 10 | 3 | 1,252 | 519 | 160 |
| 10 | 5 | 937 | 224 | 70 |

Require ten actual usable fit documents and three dev positives. Original count 13 does not guarantee ten retained examples. Natural zero-shot remains in A/B, not this support sweep.

Choose a stratified sample of a few hundred concepts, rather than defaulting to the roughly 1,000-concept balanced pool. Seek balanced few-shot/frequent groups with leaf coverage. Finalize size from unique support-document encoding volume, a cost benchmark, and training-side precision before C outcomes. Save IDs, exclusions, sampling rule, and stratum counts. A dev-supported cohort is an exploratory selection limitation.

Old floors of 80 concepts, 30 few-shot, and 300 positives are not adequate precision criteria. Assess whether the few-shot primary interaction/subgroups are estimable; otherwise report uncertainty. All 6,000 dev IDs stay in evaluation.

Review cost after A/B, but **there is no hard performance gate before C**. Harm at zero support can coexist with benefit at higher support. C reuses A's selected eligible A3/A4 setting: among variants whose frequent micro recall@200 loses at most 1 point relative to A0 on the same final training pseudo-query population, use the highest pooled-tail micro recall@200, with A's tie rule. If no structural variant is eligible, use the predeclared own-plus-parent-text variant diagnostically; A0 remains A's safe reference, not C's graph intervention. Never choose C's intervention using I_C or dev scores. If A4 is selected, g is its document-level structural score rather than a new concept vector; construct the null with the same score-propagation rule. No new selection layer or method family is added. Do not add undefined headroom stops, deadlines, or an oracle.

### Supports and combination

Draw nested 0, 1, 5, and 10-document supports with seeds 17, 29, and 43, identical across graph/no-graph arms. Zero versus ten is primary; one/five describe the curve. Encode each unique support document once.

Record fit-pool size, overlap, and unique support-set count per k. With ten fit documents, all ten-shot draws are identical. Near that size they overlap heavily; sign agreement is not independent replication. Separate sampling variability from document uncertainty.

For a maximum primary, normalize mean window vectors per support document; otherwise use its centroid. Normalize their mean across support documents into a prototype. Document labels do not imply positive evidence in every window.

T is concept text; TG adds graph; TD adds support; TGD adds both. Compute text and prototype document scores using the locked maximum-over-windows or centroid scoring. Compute g with that same scoring for a vector/text intervention, or apply the selected A4 propagation to the resulting document scores. Then calibrate the prototype channel and combine document scores. Do not combine channels within windows before taking a maximum, or renormalize a combined vector as a replacement for this rule. Before/after-maximum combination is a different experiment; calibration alone is not the distinction, since positive affine calibration of an individual channel commutes with maximum. For document-level text/graph/prototype scores t, g, p, combine at positive support as:

TD = t + 0.5(p_cal - t); TGD = g + 0.5(p_cal - t).

At zero, TD=T and TGD=TG. The shared residual preserves g - t instead of mechanically shrinking it. This score change varies by document/concept and can be positive or negative, but is fixed across support levels for that pair. Changes in recall benefit therefore occur through ranking, candidate competition, and cutoff crossings, not a support-dependent graph-score contribution. Fix the primary weight at 0.5; {0, 0.25, 0.5, 0.75} is a common train-side sensitivity, not separate dev optimization.

### Secondary unrelated-neighbour counterpart

After choosing C's graph representation on training data, define one unrelated-neighbour counterpart before dev scoring. Match relation types, neighbour counts, anchor weight, pooling/text construction, and applicable text budgets; exclude self and genuine neighbours. Record the sampling procedure and seed. Use only C's already selected method family: do not add families to accommodate the control. For vector pooling, pool unrelated existing vectors with the same rule; for neighbour text, use a matched unrelated-text construction. Reuse B's control only when its recipe matches C's selected representation; otherwise prepare the required control vectors explicitly. If score propagation is already a permitted selected representation, its counterpart uses the same propagation with unrelated neighbours, not a new C method family.

Let g_null be the resulting document score. At zero support the null graph arm is TG_null = g_null; at positive support use TGD_null = g_null + 0.5(p_cal - t). Run the null comparison at k = 0 and 10; intermediate null levels are not required. Use identical cohort, support draws, prototype scores, frozen calibration, T/TD baselines, lexical channel/fusion, candidate universe, and resampling draws for real/null comparisons. Apply each graph treatment consistently to candidate competitors; non-cohort labels receive no sampled support in either treatment.

Report distributions of g - t and g_null - t, including signs, spread, and baseline-rank strata, rather than only their means. Report positive and nongold pairs separately. Matching average score changes cannot match all threshold behaviour; do not tune the null to dev outcomes or try to build a perfectly matched null. This control adds a bounded comparison and may require new control embeddings, not necessarily scoring alone.

### Calibration and shuffled support

Before dev C scoring, inspect t/g/p distributions on training pseudo-queries, including nongold pairs, bands, and cohort/background. Report raw and calibrated diagnostics separately at k = 1, 5, and 10. Same embedding space does not guarantee comparable score distributions. Differences across levels do not automatically trigger additional fits or experiments.

Run one recorded permutation of support-label assignments within frequency and fit-pool-size strata, preserving k and approximate document lengths. Compare real/shuffled support, score shifts, and cohort entry rates. Generic cohort boosts are not meaningful support use.

Always apply one prespecified global affine calibration in the primary C analysis; remove the conditional mismatch trigger. Fit it only on training pseudo-queries with supports drawn from the fit side of the 80/20 split. Pool k = 1, 5, and 10 with equal weights and use the same recorded nongold-pair sampling rule for text and prototype statistics. Match the pooled prototype nongold mean/SD to the pooled text-score nongold mean/SD: p_cal = mu_t + (sigma_t / sigma_p)(p - mu_p). Freeze this one transform before dev scoring and apply it unchanged at every positive support level, including shuffled-support diagnostics. Leave t/g unchanged and share p_cal across TD/TGD. At k = 0 there is no prototype or calibration; use T and TG.

Report uncalibrated scores as a sensitivity analysis using identical supports and otherwise identical settings. Record fitting samples, parameters, and per-level diagnostics; never refit on dev or automatically introduce per-level transforms. Affine calibration aligns location and scale, not every distributional or ranking effect. If generic shifts still dominate the comparison, report C as unresolved rather than develop a calibration method within this pilot.

All 7,201 concepts compete. Non-cohort labels retain T/TG scores without sampled support. Keep lexical fusion identical. This is a controlled target-cohort experiment, not equal support across the vocabulary.

### Primary interaction and secondary comparison

**Naturally few-shot concepts are primary; frequent concepts are a separate reference.** Do not pool their macro recall into a mixture-dependent headline.

I_C = [R(TG,0) - R(T,0)] - [R(TGD,10) - R(TD,10)],

where R is few-shot macro recall@200 for the same concepts at every level. **Real I_C remains the primary estimand.** Estimate directly with shared document resamples, per support draw and their mean. Positive means graph benefit declines; negative means it grows. Report micro recall, frequent reference, leaf strata, and intermediate levels separately.

Define the two endpoint benefits explicitly as b_0 = R(TG,0) - R(T,0) and b_10 = R(TGD,10) - R(TD,10), so I_C = b_0 - b_10. Report each paired endpoint estimate and document interval on the same few-shot cohort. Add no endpoint practical threshold and do not search k = 1 or 5 for a favourable primary result. These endpoints qualify the interaction's interpretation, not its 2-point criterion.

An endpoint interval entirely above zero supports improvement there; an interval entirely below zero supports harm there. Negative point estimates with intervals crossing zero remain unresolved, not established harm. If usefulness changes from supported benefit to supported harm across conditions, selective graph use is plausible and a learned gate becomes a candidate for later testing. If graph use consistently harms across tested conditions, withholding it everywhere is the simpler baseline; changing loss alone does not justify a learned gate. Such a result can motivate an empirical study of adverse graph effects. Neither an informative interaction nor endpoint improvement alone establishes a deployable method.

For the secondary null comparison, define I_C_null with TG_null and TGD_null replacing the real graph arms in the same formula, keeping T and TD unchanged. Report real and null graph benefits at k = 0 and 10, both interactions, endpoint real-minus-null benefits, and Delta_C = I_C - I_C_null. Estimate Delta_C directly with paired document resamples across every term; do not subtract interval endpoints or use independent support samples. Keep concept-resampling contributions paired in the same way.

If real I_C is near zero but Delta_C is large, report an exploratory comparative result, not a primary Direction 2 success or an automatically hidden real-graph effect. The difference may arise because the null changes while real-graph usefulness is stable; inspect endpoint benefits. Do not move the 2-point threshold from real I_C onto Delta_C.

Use competition diagnostics at zero/ten if needed; no full intermediate diagnostic sweep. C studies marginal graph retrieval usefulness as support increases, not learned supervision transfer. Cutoffs/ceilings can cause recall interactions; the null helps comparative attribution but does not separate semantic knowledge from every generic ranking effect. Neighbour supervision stays fixed, so a negative result does not rule out document-derived neighbour transfer.

## Uncertainty and direction decision

Use 5,000 paired document bootstrap draws shared across methods. For C, report this interval beside a paired concept-resampling interval, preserving the cohort's sampling strata and their sizes. Resample concepts with replacement within those strata, retaining paired per-concept contributions across all conditions and support levels; keep the few-shot primary estimand separate from the frequent reference. Report support overlap and draw-specific estimates; seeds are not independent observations.

Report a paired pseudo-document bootstrap comparison of the selected setting against its runner-up for training-side selections where a runner-up exists, using the relevant selection metric and eligible comparison set. Label it a **post-selection diagnostic**: the same pseudo-query results selected the settings, so an ordinary paired interval does not account fully for selection or confirm the winner's superiority. It describes separation on this pseudo-task and is not a performance gate. Bootstrap the observed document contributions rather than asserting a precision from positive counts or assuming paired differences must be tighter.

The document interval addresses evaluation-document uncertainty within the evaluated cohort, conditional on the chosen support sets and experimental configuration. Apply Direction 2's within-cohort decision criterion to this interval. It does not capture all uncertainty in support availability, concept sampling, or model selection.

The concept interval describes sensitivity to the evaluated concept composition under that resampling scheme; it is not a second performance gate. Its interpretation depends on stratified selection and representativeness. Even stability under concept resampling supports only cautious extension to similarly eligible concepts, not all few-shot concepts, including those excluded for insufficient training or dev support. If the document interval excludes zero but the concept interval does not, report the within-cohort evidence and uncertainty about extension separately; crossing zero in one interval is not a contradiction or automatic rejection. Neither interval alone captures every source of uncertainty. Recompute precision for a later confirmatory study.

Retain proposed practical thresholds: 2 recall points over hybrid, 1 frequent point as a no-harm margin, 3 absolute macro points for I_B, and 2 absolute few-shot macro points for I_C. These allocate effort, not statistical power or equivalence. For a clear interaction result, the point estimate must meet its practical threshold and its direct paired document interval must exclude zero; the interval's lower bound need not exceed the practical threshold. Either sign of I_C can be informative. Concept-resampling results qualify cross-concept interpretation rather than gate the within-cohort decision. Imprecise effects are not automatically absent.

For C, distinguish three claim tiers:

- **Primary operational claim:** the real graph's retrieval usefulness changes with support. Require **|I_C| ≥ 2 percentage points** and its paired document interval to exclude zero, with the existing diagnostics and uncertainty qualifications. Endpoint benefits qualify whether this is improvement, unresolved usefulness, or changing harm; no extra endpoint threshold applies.
- **Secondary comparative claim:** the change differs from the matched null intervention. Require the paired Delta_C interval to exclude zero, in either direction; there is no additional 2-point threshold or same-direction requirement. If this interval is uncertain while real I_C is clear, report the operational result with comparative attribution unresolved.
- **Directional wording:** describe the signs and endpoint benefits, including cases where the absolute real-graph benefit declines while its advantage over the null increases. Sign agreement does not decide whether Direction 2 is pursued. An excluded-zero comparative interval supports a difference under this chosen control, not universal separation of graph semantics from ranking effects.

| Outcome | Evidence and next action |
| --- | --- |
| Direction 1 | A5–A2 meets the full-dev pooled-tail micro gain criterion and same-pair frequent pilot guardrail. B qualifies the follow-up: interpretable two-sided own-change evidence plus fresh-text consistency motivates direction-sensitive adaptation; without it, retain a simpler structural result without asserting the mechanism. Imprecise B leaves the mechanism unresolved, not uniform. Score-displacement findings do not establish vector protection. |
| Direction 2 | Primary few-shot real absolute I_C ≥ 2 points and its paired document interval excludes zero, with calibration/support diagnostics and overlap-aware uncertainty. Interpret endpoint evidence without another threshold: investigate selective use where benefit/harm varies, or an adverse-effects study where harm persists, using graph omission as the simple baseline. Comparative null evidence qualifies attribution, not a blanket gate. This supports studying changing retrieval usefulness, not an automatic graph-benefit method or deployable system. |
| Neither supported | Adequately informative A/B and C support neither opportunity. Stop graph-method expansion and investigate descriptions/other failures. Insufficient evidence is not included here. |

If uncertain, allow one bounded extension in support draws or cohort coverage addressing the uncertainty, then reassess. Unresolved remains inconclusive, not neither. If both directions look promising, choose the more explanatory question rather than automatically merge them.

## Execution order after authorization

| Step | Deliverable |
| --- | --- |
| Setup/reproduction | Separate repo/environment, provenance, fixed dev IDs, training exclusions, graph tables, historical baseline/cache checks. |
| R-lite | Amended MPNet R256-max primary plus four frozen R64 references; retained training sensitivities and amendment record; full-dev baseline tables. |
| A/B | Fixed lexical/hybrid controls, typed graph comparisons, four rankings, I_B, fresh/null text, and 24-case diagnostic. |
| C preparation | Cost/precision review, manageable cohort, overlap manifest, document-level scoring, frozen matched null definition, shuffled support, and frozen calibration. No A/B success prerequisite. |
| C/decision | Primary few-shot real I_C; secondary null interaction, paired difference, and endpoint benefits; frequent reference; overlap-aware uncertainty; qualified direction recommendation or inconclusive result. |

Reuse authenticated existing query/concept embeddings without rerunning inference. New GPU work is missing full-dev R64 reference vectors for both encoders, MPNet R256 primary vectors, and MPNet neighbour/support vectors (support documents use u256). Centroids reuse R64 windows. Full dev has 68,212 audited 64-token windows per encoder: 26,303 cached-subset plus 41,909 additional. These are workload counts, not runtime promises. Scoring/reporting mostly reuse vectors; fresh text/support encoding remains GPU work.

No adapter training, additional vocabulary, long-context encoder, or reranker execution is included. Downstream gain, representation robustness, independent evaluation, and novelty need checking before a final paper claim; they need not all be completed before choosing a direction.

## Project references

- [Direction-aware proposal](<D:/Free Text Mapping/Direction-aware concept adaptation plan v2 (EuroVoc).md>), with the evidence correction above.
- [Original proposal](<D:/Free Text Mapping/Concept-side autoencoder plan and literature check (EuroVoc).md>).
- [Earlier assessment](<D:/Free Text Mapping/Paper1_Methodology_Results_and_Publication_Assessment_2026-11-24.md>) and [manuscript](<D:/Free Text Mapping/Paper1_Empirical_Analysis_Draft_v4_2026-11-24.md>).

Check any full-study novelty claim against Chalkidis 2020, Lu 2020, TAGHN, SemSup-XC, and relevant graph-adapter work under matched task/supervision definitions.


## R256 amendment execution and preservation

Keep the original R64 artifact root intact. Before any frozen selection or dev scoring, create a separate amended run with scripts/amend_r256.py. Copy the exact prepared data and finalized query population, record previous/new plan and configuration identities, and reuse authenticated embeddings by hard links with copy fallback. Do not copy old score matrices or selections into the amended run. Recompute CPU scores/proposals under the new implementation, review the amended report, then freeze the explicitly recorded MPNet u256/max primary. Historical reproduction, 64-token lexical BM25, bands, all 6,000 dev IDs, cohort rules, absolute |I_C| >= 2-point criterion, secondary null comparison and no hard gate before C remain unchanged. Rebuild a data-only handoff pinned to the new Git commit; existing LONI installations migrate locally rather than overwrite their original run or re-transfer/re-encode existing query vectors.
