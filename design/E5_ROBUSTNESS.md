# E5 robustness of the frozen graph/support follow-up

## Scope and preservation

This is a second-encoder robustness check on the same 6,918 documents already evaluated with MPNet. It is not another untouched-document confirmation. Use a separate Git checkout/branch and a new `eurovoc-concept-e5-results` root. Completed Paper 1, pilot and MPNet follow-up code/results remain read-only. Reuse compatible vectors without copying or overwriting scientific outputs. Do not submit jobs automatically.

## Frozen encoder and reason

Use `intfloat/e5-base-v2`, revision `f52bf8ec8c7124536f0efb74aca902b2995e5bcd`, attention-mask mean pooling, L2 normalization and native maximum 512 tokens. Apply the existing literal `query: ` prefix to BOTH concept text and document windows. Freeze this convention in the E5 binding before auditing/encoding.

This convention preserves the pinned E5 pipeline and makes authenticated existing E5 vectors reusable. It is a continuity choice, not a claim that this is E5's optimal asymmetric retrieval configuration. Do not mix `passage: ` vectors or introduce a prompt search. Preserve the frozen source tokenizer, original-character slices, 256-source-token windows, final-overlap rule and max document scoring. Encoder-native tokenization differs; overflow fails instead of silently truncating document windows. Concepts follow the inherited concept-encoding truncation policy, with an audit when newly encoded.

BGE is a contingency only for a documented E5 feasibility problem. Incompatible/missing caches alone call for new E5 encoding, not automatic encoder substitution. A change of encoder/protocol needs a separate amendment/root before evaluation.

## Reuse and cache audit

Reuse exact concept texts/order (7,201), graph tables, the original 2,000 training pseudo-queries, all 6,918 remaining query-partition documents in their frozen order, the query cohort (564 few-shot plus 564 frequent concepts), nested support draws (17, 29, 43), unrelated-neighbour draws, and all split/deduplication policies. The complete MPNet follow-up selection, analysis/start/final records are hashed as provenance; no values from the printed summaries substitute for them.

Audit E5 concept vectors, query u256 vectors, query-cohort support u256 vectors and evaluation u256 vectors in the new root and completed pilot/follow-up roots. Record a per-file ledger with compatible paths and hashes, incompatible reasons, missing counts and exact window counts before encoding. Check pinned model digest, concept IDs/text digest, document text digest, actual window count, 768 dimensions, finite values and unit norms. Prepared source-tokenizer bytes must agree with the completed runs. Existing incompatible source files are preserved; encode replacements only under the new root.

Count the union of support IDs required by this query cohort across all three ten-shot draws. Do not encode the larger 18,149-document union from both pilot cohorts unless the query cohort actually requires it. Nested one/five-shot supports are already included in this ten-shot union. The original query job encoded E5 at u256, but actual remote reuse is established only by the audit. MPNet vector files, prototypes, calibration and dense scores cannot serve as E5 vectors/scores.

Record encoding workload before E5 outcomes; loading cached vectors needs no GPU. Encode only missing E5 vectors, once per unique document. All new files and encoding receipts live under the E5 root. Runtime is measured on site, not inferred from peak GPU memory. No new full-dev, prefix, R64 or A/B sweep is required.

## Fixed retrieval and controls

Keep the 64-source-token BM25 channel, RRF constant 60 and lexical weight 0.5. Keep real all-neighbour score propagation at graph weight 0.25, empty-neighbour identity, all candidate competitors and cohort-only prototype adjustments. Recompute E5 dense/structural/prototype scores; do not import MPNet score matrices.

Retain no-graph as a reference only and the three control families: unrelated neighbours, relation-free shrinkage and shuffled real residuals. Shrinkage remains the PRIMARY comparator regardless of the E5 training ranking or evaluation results. Report all three controls equally prominently as in the completed follow-up. The E5 training ranking and winner/runner-up gap are diagnostics, not comparator selection.

Keep the same five permutation seeds (101, 211, 307, 401, 503) and frequency/cohort strata. Recompute dense-rank strata from E5 scores; never reuse MPNet rank assignments. Average occurrence hits across permutations/support draws, never select the best seed. These seeds are not independent replications.

## E5 training calibration and analysis freeze

Fit one new E5 affine prototype calibration on the original 2,000 pseudo-queries only. Use all nongold query/cohort pairs, fit-side supports, k=1/5/10 with equal level weights and all three fixed support draws, exactly as the pilot procedure. Do not reuse MPNet calibration parameters or use evaluation outcomes for calibration. Write raw/calibrated distribution summaries by support level for inspection, without automatic rescue branches.

Keep primary beta=0.5 and the document-level shared-residual combination: TD=t+beta(p_cal-t), TGD=g+beta(p_cal-t) on cohort columns. Outside the cohort preserve the original channel. Evaluate the existing grid {0,0.25,0.5,0.75} on original training queries for equal-budget secondary comparisons only; choose each arm's weight by training ten-shot few-shot macro recall, ties to the smaller weight. This adds CPU scoring, no additional embeddings. Primary beta and comparator never change. Recompute the full-document beta=0 score/hit identities before freezing: TD=T and TGD=TG, so both interactions are zero.

Freeze order: E5 protocol/code and source provenance; population/cohort/draw checks; compatible-cache audit and encoding workload; missing encoding and byte receipt; train-only calibration and distribution review; training diagnostics/secondary weights and analysis identity; only then E5 evaluation. Code/protocol/calibration changes after preparation require a new E5 root. The analysis freeze binds the calibration, audit, encoding receipt and implementation. Completed MPNet outcome knowledge is disclosed throughout.

## Primary contrast and replication

Let R be few-shot macro candidate recall@200 over the frozen cohort's concepts with at least one evaluation positive. The primary remains

`Delta = [R_real(0)-R_shrinkage(0)] - [R_real(10)-R_shrinkage(10)]`.

Use 5,000 shared paired document-bootstrap resamples, seed 20261201; report stratified concept-resampling sensitivity, draw-specific results, raw-score sensitivity, coverage and frequent reference outcomes. Preserve the existing absolute one-point estimate screen and paired 95% interval excluding zero. A screen pass alone is not replication of the MPNet direction.

* Interaction replication: positive Delta >=1 percentage point and its paired 95% interval entirely above zero. It need not reproduce MPNet's exact effect size. An interval is not required to clear the one-point margin; this is the existing point-estimate screen, not evidence the true effect exceeds one point.
* Full endpoint-pattern replication: interaction replication plus a positive real-minus-shrinkage endpoint at k=0 and a negative endpoint at k=10, each supported by its existing 97.5% endpoint interval. These define the stronger claim, not extra gates on the primary interaction.
* Positive interaction with uncertain/different endpoints: interaction replication only; qualify the endpoint narrative.
* A supported negative interaction: a two-sided screen may pass, but the MPNet interaction direction does not replicate.
* A small/uncertain interaction: replication not established; uncertainty does not establish absence or encoder disagreement.

Other controls' endpoint/interaction results and equal-budget comparisons are prespecified secondaries, not additional primary gates. Do not infer an encoder difference merely because one interval crosses zero and the other does not. A paired cross-encoder difference would be needed for that claim.

The strongest claim remains that relational adjustments behave differently from these specified generic controls across support conditions. This does not universally isolate semantics, establish natural zero-shot performance or justify an automatically learned gate. The eligible concepts have at least ten fit documents; zero support is simulated. Replication would strengthen the empirical-paper direction; ambiguous or encoder-dependent outcomes narrow the claim rather than authorize retuning the completed studies.
