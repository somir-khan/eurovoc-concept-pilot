# Training-informed R256 amendment — December 1, 2026

The user authorized promoting MPNet with 256-source-token windows and maximum concept cosine before new dev scoring. R64 was the prespecified main comparison; R256 and prefix were planned training-only sensitivities. Promotion after inspecting those results is a documented protocol amendment, not the original selection rule or independent confirmation.

The evidence below was supplied by the user from LONI on the unchanged 2,000 training pseudo-queries (1,419 pooled-tail positives). It has not been independently reproduced on this local CPU machine. Recompute the amended R reports from those same cached embeddings on LONI; do not expand the population.

| MPNet configuration | Training pooled-tail micro recall@200 |
| --- | --- |
| R64-max | 41.014799154334036% (582/1,419) |
| R256-max | 43.62226920366455% (619/1,419) |
| Prefix | 42.142353770260745% (598/1,419) |
| R64-centroid | 29.52783650458069% (419/1,419) |

| Paired difference | Band | Points | 95% document-bootstrap interval |
| --- | --- | --- | --- |
| R256-max minus R64-max | pooled tail | 2.607470049330518 | [0.6656300885232219, 4.526166902404527] |
| R256-max minus R64-max | frequent | 0.8308672888686586 | [-0.12496487101080074, 1.7729288519385027] |
| R256-max minus prefix | pooled tail | 1.4799154334038056 | [-0.3008054796131365, 3.2552726180038327] |
| R256-max minus prefix | frequent | 1.4568631914409325 | [0.8084711710758394, 2.0979867069063194] |

All comparisons used 5,000 shared-document bootstrap resamples. These are unadjusted, post-selection training diagnostics; no new significance or frequent-band selection gate is added. The tail advantage over prefix is uncertain. Prefix truncates 1,505 of 2,000 MPNet inputs; its mean retained native-input-token fraction is 0.6905040791744091, including formatting. It is not an untruncated whole-document baseline.

Freeze encoder=mpnet, kind=u256, representation=max for A–C. Carry u256 through document scoring, structural/vector and fresh/null-text scoring, support-document means, prototype scores, calibration, and cohort precision. Keep the fixed 64-token BM25 channel. Keep all four original R64 configurations, their ranking and their centroid recipes as references; do not add R256-centroid or a wider method sweep. Historical E5 396/1,124 reproduction remains R64 on the 982-document subset. All main evaluations retain all 6,000 dev IDs. Real absolute I_C >= 2 points remains primary; the null comparison is secondary, and there is no hard gate before C.

Preserve the original run. Migration is allowed only before frozen selections/dev scoring, copies unchanged prepared data and finalized queries to a separate amended root, authenticates and reuses embeddings, records lineage, and leaves old scores behind. New implementation hashes require recomputing score matrices, not compatible frozen embeddings. Keep the amended primary after dev results; any later representation change is exploratory and needs separate confirmation.

Reviewer-facing description: R64 was the prespecified primary comparison. A planned training-only sensitivity found higher observed tail retrieval with 256-token windows; we promoted MPNet R256-max through a documented amendment before new dev scoring. Development comparisons evaluate this fixed recipe and retain the four R64 references.
