# TabPFN Context Engineering Notes

This note summarizes the context-engineering work done in `/home/jovyan/doValueClassifier`, with absolute code references so the patterns can be reused in another project.

## What We Built

TabPFN is an in-context model: it receives labeled training rows as context and predicts test rows without updating weights at inference time. The work in this repo explored how to choose, compress, group, and reuse that context for larger repeated-snapshot tabular data.

The implementation lives mainly in:

- `/home/jovyan/doValueClassifier/inference/tabpfn/local_context_tabPFN.py`
- `/home/jovyan/doValueClassifier/inference/tabpfn/predict_tabpfn.py`
- `/home/jovyan/doValueClassifier/inference/tabpfn/parse_arguments_tabpfn.py`
- `/home/jovyan/doValueClassifier/inference/tabpfn/preprocess_data_tabpfn.py`

## 1. Local Context Retrieval

Instead of passing the full historical training set to TabPFN, we retrieve a local subset of training rows for each group of query rows.

Implementation:

- Class definition: `/home/jovyan/doValueClassifier/inference/tabpfn/local_context_tabPFN.py:227`
- `fit()` stores training rows, labels, classes, missing-value fallbacks, retrieval embeddings/features, and a nearest-neighbor index: `/home/jovyan/doValueClassifier/inference/tabpfn/local_context_tabPFN.py:676`
- `predict_proba()` builds query batches, retrieves nearest context rows, fits one TabPFN on that local context, and predicts that query batch: `/home/jovyan/doValueClassifier/inference/tabpfn/local_context_tabPFN.py:1339`

Reusable pattern:

```text
for each query group:
    anchor = representative(query group)
    context = nearest_train_rows(anchor, k=context_size)
    fit TabPFN(context_X, context_y)
    predict query group
```

## 2. Retrieval Space: Raw Features vs TabPFN Embeddings

Two retrieval spaces were implemented.

### Raw-Feature Retrieval

This path:

- imputes missing values,
- adds missing-value indicators,
- standardizes features,
- runs nearest-neighbor search in that transformed raw-feature space.

Code:

- `/home/jovyan/doValueClassifier/inference/tabpfn/local_context_tabPFN.py:752`

### TabPFN-Embedding Retrieval

This path:

- samples a smaller embedding context,
- fits a fixed TabPFN embedding model,
- calls `get_embeddings()`,
- optionally applies PCA and scaling,
- runs nearest-neighbor search in embedding space.

Code:

- Embedding-model fitting: `/home/jovyan/doValueClassifier/inference/tabpfn/local_context_tabPFN.py:692`
- Embedding preprocessing with scaler/PCA/scaler: `/home/jovyan/doValueClassifier/inference/tabpfn/local_context_tabPFN.py:447`
- Embedding conversion to 2D matrix: `/home/jovyan/doValueClassifier/inference/tabpfn/local_context_tabPFN.py:503`
- Test embedding transform: `/home/jovyan/doValueClassifier/inference/tabpfn/local_context_tabPFN.py:780`

Reusable pattern:

```text
embedding_context = stratified_sample(train_rows, max_n)
embedding_model.fit(embedding_context_X, embedding_context_y)
Z_train = embedding_model.get_embeddings(train_rows)
Z_test = embedding_model.get_embeddings(test_rows)
nearest_neighbors.fit(Z_train)
```

## 3. Embedding Context Sampling

For embedding retrieval, the embedding model is not fit on all training rows. It receives a sampled embedding context.

Implemented modes:

- `random`
- `stratified`

Code:

- `/home/jovyan/doValueClassifier/inference/tabpfn/local_context_tabPFN.py:578`

The stratified mode preserves class proportions while ensuring minority classes are represented when the context budget allows.

## 4. Query Grouping

The expensive operation is fitting one TabPFN per local context. To reduce cost, similar test rows are grouped so they share one retrieved context.

Implemented query grouping modes:

- `sequential`: fixed row-order chunks.
  - `/home/jovyan/doValueClassifier/inference/tabpfn/local_context_tabPFN.py:840`

- `anchor_knn`: greedily forms local batches among test points using nearest neighbors around shuffled anchors.
  - `/home/jovyan/doValueClassifier/inference/tabpfn/local_context_tabPFN.py:855`

- `kmeans`: clusters test rows and uses one local context per cluster.
  - `/home/jovyan/doValueClassifier/inference/tabpfn/local_context_tabPFN.py:1043`

- `spectral`: graph-based clustering over test rows, useful when local neighborhoods are not spherical.
  - `/home/jovyan/doValueClassifier/inference/tabpfn/local_context_tabPFN.py:1060`

- `hdbscan`: density-based grouping, with explicit noise handling.
  - `/home/jovyan/doValueClassifier/inference/tabpfn/local_context_tabPFN.py:1111`

Reusable pattern:

```text
Z_test = retrieval_representation(test_rows)
query_batches = group_queries(Z_test, strategy)

for batch in query_batches:
    anchor = representative(batch)
    context = nearest_train_rows(anchor)
    predict batch with context
```

## 5. Context Anchors

For each query batch, one representative vector is used to retrieve the local context.

Implemented anchors:

- `centroid`: mean vector of all query rows in the batch.
- `medoid`: actual query row with minimum total distance to the rest of the batch.
- `anchor`: the row that seeded the batch.

Code:

- Anchor dispatch: `/home/jovyan/doValueClassifier/inference/tabpfn/local_context_tabPFN.py:1300`
- Medoid computation: `/home/jovyan/doValueClassifier/inference/tabpfn/local_context_tabPFN.py:809`

Reusable guidance:

- Use `centroid` when batches are compact and roughly convex.
- Use `medoid` when you want the retrieval anchor to be a real observed row.
- Use `anchor` for speed and simplicity, especially with `anchor_knn`.

## 6. Temporal Context Boundaries

Separate from local retrieval, we engineered which rows are allowed to become context in time.

The pipeline builds validation windows with:

- a context/training period ending at `train_period_end`,
- an embargo gap,
- a validation/test period,
- rolling or expanding context behavior,
- optional in-sample backfill scoring.

Code:

- Window planner: `/home/jovyan/doValueClassifier/inference/tabpfn/predict_tabpfn.py:325`
- Preprocessing split into train, embargo, and test pools: `/home/jovyan/doValueClassifier/inference/tabpfn/preprocess_data_tabpfn.py:583`
- Backfill window flagged as `in_context=True`: `/home/jovyan/doValueClassifier/inference/tabpfn/predict_tabpfn.py:391`

Reusable pattern:

```text
context rows: observation_date <= train_period_end
embargo rows: train_period_end < observation_date < test_period_start
test rows: observation_date >= test_period_start
metrics: only out-of-sample rows with realized labels
```

## 7. In-Context Backfill

We added a backfill window so early historical rows can receive predictions even when they are part of the model context. These rows are explicitly marked as in-context and excluded from out-of-sample metrics.

Code:

- Backfill window construction: `/home/jovyan/doValueClassifier/inference/tabpfn/predict_tabpfn.py:391`
- Per-row `in_context` flag: `/home/jovyan/doValueClassifier/inference/tabpfn/predict_tabpfn.py:495`
- Metrics exclude `in_context=True`: `/home/jovyan/doValueClassifier/inference/tabpfn/predict_tabpfn.py:526`

Reusable idea:

Use this when you want a complete scored panel for downstream analysis, while keeping validation metrics honest.

## 8. Label-Realization Flags

Rows whose full forward target window is not observable are still scored, but marked as `label_realized=False` and excluded from metrics.

Code:

- Label-realization logic: `/home/jovyan/doValueClassifier/inference/tabpfn/predict_tabpfn.py:485`
- Unrealized labels nulled in output: `/home/jovyan/doValueClassifier/inference/tabpfn/predict_tabpfn.py:993`

Reusable idea:

For rolling portfolio or sports prediction panels, keep predictions for recent rows, but do not evaluate them until the outcome horizon has fully elapsed.

## 9. Point-In-Time Stage History as Context Features

The code joins genuine point-in-time stage history from an external `all_stages` source. This is not local-context retrieval, but it is important context engineering: it adds history known at the observation month without leaking future stage outcomes.

Code:

- Stage-history module: `/home/jovyan/doValueClassifier/inference/tabpfn/stage_history_tabpfn.py`
- Main join call: `/home/jovyan/doValueClassifier/inference/tabpfn/predict_tabpfn.py:696`
- Current stage, stage lags, and migration rates: `/home/jovyan/doValueClassifier/inference/tabpfn/stage_history_tabpfn.py:181`
- Forward point-in-time label: `/home/jovyan/doValueClassifier/inference/tabpfn/stage_history_tabpfn.py:121`

Reusable pattern:

```text
for observation month T:
    features may use values at T or strictly before T
    migration rates use completed transitions before T
    target uses future window (T, T+horizon]
```

## 10. Local-Context Variants We Tried

### Raw kNN Local Context

Launcher:

- `/home/jovyan/doValueClassifier/inference/tabpfn/run_predict_local_tabpfn.sh`

Settings:

- `model_type=local_context`
- `query_grouping=anchor_knn`
- `context_anchor=centroid`
- `use_tabpfn_embeddings=0`
- `context_size=10000`
- `knn_metric=euclidean`

### Raw Spectral Local Context

Launcher:

- `/home/jovyan/doValueClassifier/inference/tabpfn/run_predict_local_embed_tabpfn.sh`

Despite the filename, this sets `use_tabpfn_embeddings=0`, so it is raw-feature spectral retrieval.

Settings:

- `query_grouping=spectral`
- `context_anchor=medoid`
- `batch_n_clusters=20`
- `context_size=10000`
- `knn_metric=cosine`
- `use_tabpfn_embeddings=0`

A/B config:

- `/home/jovyan/doValueClassifier/configs/tabpfn_lc_rawspectral.yaml`

Smoke config:

- `/home/jovyan/doValueClassifier/configs/tabpfn_lc_smoke.yaml`

### Embedding + HDBSCAN Local Context

Launcher:

- `/home/jovyan/doValueClassifier/inference/tabpfn/run_predict_local_tabpfn_hdbscan.sh`

Settings:

- `query_grouping=hdbscan`
- `use_tabpfn_embeddings=1`
- `context_anchor=medoid`
- `max_number_batches=1`
- `embedding_n_estimators=2`

## 11. Porting Checklist

If reusing this in another project, copy the ideas in this order:

1. Build a leakage-safe temporal split first.
2. Encode features train-first, with unknown test categories mapped to missing.
3. Choose a retrieval space:
   - raw standardized features for speed,
   - TabPFN embeddings for semantic retrieval.
4. Choose query grouping:
   - `anchor_knn` for simple local batching,
   - `spectral` when neighborhoods are non-spherical,
   - `hdbscan` when density/noise structure matters.
5. Choose anchor type:
   - `centroid` for compact groups,
   - `medoid` for robust real-row anchors.
6. Retrieve local context rows from training/context rows only.
7. Fit one TabPFN per query group.
8. Store row-level flags:
   - `in_context`,
   - `label_realized`,
   - `window_idx`,
   - any segment/cohort metadata needed for later analysis.

## 12. Known Cleanup Before Reuse

These are not reasons to avoid the strategy, but they should be fixed before porting.

1. `k` is exposed but effectively unused. The actual retrieval size is `context_size`.
   - `/home/jovyan/doValueClassifier/inference/tabpfn/local_context_tabPFN.py:347`
   - `/home/jovyan/doValueClassifier/inference/tabpfn/local_context_tabPFN.py:1377`

2. Outer prediction batching can affect local query grouping.
   - `/home/jovyan/doValueClassifier/inference/tabpfn/predict_tabpfn.py:263`
   - `/home/jovyan/doValueClassifier/inference/tabpfn/local_context_tabPFN.py:1345`

3. Standard TabPFN and local-context TabPFN do not pass exactly the same model-construction arguments.
   - Standard model construction: `/home/jovyan/doValueClassifier/inference/tabpfn/predict_tabpfn.py:108`
   - Local `_make_tabpfn()`: `/home/jovyan/doValueClassifier/inference/tabpfn/local_context_tabPFN.py:435`

4. `context_anchor=random` is stale/inconsistent.
   - YAML comment: `/home/jovyan/doValueClassifier/configs/tabpfn_pipeline.yaml:241`
   - Argparse choices: `/home/jovyan/doValueClassifier/inference/tabpfn/local_context_tabPFN.py:356`
   - Runtime branch: `/home/jovyan/doValueClassifier/inference/tabpfn/local_context_tabPFN.py:1310`

5. There are no normal pytest-style tests for the local-context classifier.

## 13. Additional Context Techniques To Explore

These are ideas to try in a new project.

### 13.1 LoCalPFN-Style Retrieval + Adaptation

Retrieve nearest neighbors as local context, then adapt or calibrate the PFN locally. This is closest to the current implementation but adds local adaptation after retrieval.

Paper:

- LoCalPFN: https://arxiv.org/abs/2406.05207

### 13.2 Active Context Selection

Instead of retrieving by distance only, select context rows by uncertainty, diversity, or a hybrid score.

Useful criteria:

- highest predictive uncertainty,
- diverse coreset coverage,
- rare positive examples,
- disagreement across ensemble contexts,
- uncertainty x diversity.

Paper:

- Active context selection for tabular in-context learning: https://arxiv.org/abs/2603.27385

### 13.3 Group-Balanced Context Selection

Construct contexts that intentionally balance cohorts, protected groups, classes, or rare segments.

This is useful when nearest-neighbor retrieval over-represents the majority cohort.

Paper:

- Fairness in tabular in-context learning / TabICL context strategies: https://arxiv.org/abs/2505.09503

### 13.4 Chunked or Tiled Long Context

Instead of selecting fewer rows, change attention/inference so larger contexts fit.

This is more invasive but directly attacks the context-size bottleneck.

Paper:

- Chunked TabPFN: https://arxiv.org/abs/2509.00326

### 13.5 Bagged or Boosted Context Ensembles

Treat each PFN call over a different context as a weak learner and aggregate predictions.

Variants:

- random context bags,
- stratified context bags,
- nearest-neighbor context bags,
- time-window context bags,
- model disagreement weighting.

Paper:

- PFN boosting / bagging ideas: https://arxiv.org/abs/2503.01256

### 13.6 Interpretable Context Weighting

Make predictions depend on explicit learned or kernel-style weights over context rows. This is valuable when you need to explain which prior rows influenced a prediction.

Paper:

- Kernel-style interpretable tabular in-context learning: https://arxiv.org/abs/2602.02162

### 13.7 Bigger Native Context Models

Instead of heavy local context engineering, use models designed for larger tabular contexts.

Examples:

- TabICL: https://arxiv.org/abs/2502.05564
- TabPFN v2 / newer TabPFN releases: check official Prior Labs docs and release notes before implementation.

