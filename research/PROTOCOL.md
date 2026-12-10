# Research protocol

## Task
For each request recommend up to 10 unique eligible active catalog items in descending relevance, targeting first_text_message within 24 hours after the common cutoff. Aim for exactly 10 whenever eligible supply permits; clarify short-list handling from the platform. Match anchor microcategory and region, exclude anchor and previously contacted items. Previously viewed items are allowed.

## Phase 0: EDA
Inspect schemas, sizes, timestamp direction and units, event coverage, request construction, catalog joins, duplicates, group sizes, and missing values. Confirm whether the catalog denotes active inventory and whether historical active snapshots can be reconstructed. Do not infer unknown availability from future events.

## Phase 1: validation
Use chronological pseudo-cutoffs T and targets in (T,T+24h]. Only use features available at T; test stricter anchor-time features if production timing differs. Construct historical requests as closely as possible to test sampling without using outcomes for anchor selection unless explicitly justified by the evaluation definition. Record zero-target policy, eligibility, coverage and approximation limits. Keep final historical holdout untouched during tuning. Freeze split definitions and metrics before comparing experiments.

## Phase 2: baseline
Compare group popularity, recent user views/favorites and a simple combination. Evaluate NDCG@10 and Recall@100 plus coverage, latency and memory.

## Phase 3: retrieval and ranking
Try time-decayed co-visitation, user history, weighted implicit embeddings, graph/session methods, and category/region popularity fallback. Measure individual and union recall; use a candidate budget. Train learning-to-rank on out-of-time generated candidates; compare against heuristic ranking. Avoid exhaustive pair joins. Add more dependencies only as needed.

## Reproducibility
Version configuration, seed, data fingerprints, code commit and metrics. Record runtime and peak memory. Deterministic tie-break by item ID. Verify CSV schema, request coverage, uniqueness, eligibility and repeatability. Never tune using hidden outcomes or submit automatically. Keep raw data, identifiers, predictions and credentials out of this public repository unless sharing is explicitly permitted.
