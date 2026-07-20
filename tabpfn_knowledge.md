# What we know about TabPFN (notebook knowledge base)

A handoff brief for another agent. It distills the empirical findings from the teaching notebooks in
this repo, with the mechanisms and the numbers, so you can reason about TabPFN without re-reading every
cell. The audience the notebooks write for is a data scientist fluent in gradient boosting (XGBoost,
LightGBM, CatBoost), so most claims are anchored to a boosting knob the reader already knows.

Everything here is the local `tabpfn` 8.0.3 package, v3 default classifier, on binary classification,
scored by test AUC unless noted. Results come from small self-contained synthetic constructions plus a
few real datasets (Amazon Employee Access, House Prices, Breast Cancer, Santander, Taiwan credit). A
finding is only stated when a runnable cell produced it; numbers below are the ones those cells printed.

Source notebooks: `Parameters.ipynb` (published), `MissingValues.ipynb`, `Categoricals.ipynb`,
`Correlation.ipynb`, `FeatureEngineering.ipynb` (drafts). `Explo.ipynb` is a scratch pad with no prose.

---

## The mental model

TabPFN is a pretrained transformer with frozen weights. There is no train-time fit to tune and no
training loop to overfit. `.fit()` does not learn parameters: it stores your training rows as the
**context** the forward pass conditions on (in-context learning). Predicting a test row means attending
over the training rows. This one fact drives almost every result below.

Two structural consequences worth holding onto:

- **Within a row, TabPFN attends across features.** It can form products, ratios, and interactions
  internally. So a hand-crafted within-row feature mostly recomputes something the model already has.
- **Across rows, it does not pool.** Each prediction attends to training rows as context but does not
  aggregate an entity's other rows into a `groupby` statistic. So a cross-row aggregate is information it
  cannot assemble for itself.

**The "ensemble" is differently-preprocessed views of the same data, averaged.** `n_estimators` (default
8) is how many views; each estimator is the same frozen network on its own preprocessing pipeline. This
is bagging: averaging lowers prediction variance, it does not overfit, and the gain saturates once the
views stop differing.

**Built-in preprocessing replaces most of the classical pre-modeling checklist.** Before the forward
pass TabPFN mean-imputes missing cells and adds a per-feature missing-indicator channel, scales numerics
(squashing scaler or quantile transform depending on the recipe), and ordinal-encodes every non-numeric
column to integer codes. You pass raw columns.

**TabPFN is scale-invariant the way a tree is** (empirically, not by construction). A monotone
per-feature reshape barely moves its ranking, an order of magnitude less than it moves a linear model.

The throughline across all notebooks: TabPFN removes the **representation** decisions (scaling,
imputation, categorical encoding, within-row feature crafting). It does **not** remove the decisions that
add information the model cannot reconstruct (cross-row aggregates, dropping dead columns) or the
monitoring you still owe a deployed model (a changing missingness rule).

---

## Missing values

**Classical reflex:** drop, fill (mean/median/group-wise), flag with an indicator, sentinel-encode
(`-9999`), or model-based imputation (MICE/KNN). For trees, leave NaNs in and let the model route them.
The choice depends on the model and on *why* the value is missing (MCAR / MAR / MNAR).

**What TabPFN does:** mean-impute-plus-indicator by default, baked into the v3 weights. There is **no
setting** to change feature imputation (no constructor arg, no `inference_config` field). The mean-fill
and the indicator channel are architectural.

**Measured results:**

- For native-handling models (TabPFN, trees) the *fill choice barely matters* when the model can already
  see the relevant structure. The sensitive model is the **linear** one: group-wise fill helps it,
  `-9999` sentinel wrecks it (a giant value breaks a linear fit; a tree just splits it off).
- **Group-fill helps exactly when the model cannot already see the grouping.** Strip the segment column
  and every model (TabPFN included) gains ~+0.06 to +0.09 from a segment-wise fill, because then the fill
  is the only channel carrying the segment.
- An indicator adds nothing under **MCAR** (no missingness signal); under **MAR/MNAR** the missing-flag
  correlates with the label and is itself a feature. TabPFN's indicator channel captures this for free.
- **Model-based imputation is the one survivor of the classical toolkit.** For a genuinely complex
  recoverable column, TabPFN's internal reconstruction hits a **complexity ceiling**: even with all
  source columns present, native TabPFN sits clearly below the oracle that never lost the column.
  Explicit imputation still earns its keep there. For easy recoverable columns, leaving the hole,
  mean-filling, and rebuilding it all tie the oracle.

**Failure modes (native handling has a catch that is not specific to TabPFN):**

- **The vendor trap (a column missing only at inference).** A feature never missing in training, then a
  feed drops it in production. TabPFN is **flat**: its prior handles a hole whether or not it saw one in
  this training set. XGBoost and CatBoost **cliff at 0% train-missing** (~ -0.1 AUC); even 1% training
  missingness rescues them, because then they can *learn* the routing direction. This is the clearest
  missing-value win for TabPFN.
- **The default routing direction explains which library cliffs** (it looks random across datasets but is
  not): CatBoost routes a NaN to the *low* end (`nan_mode="Min"`), XGBoost to the *high* end, RandomForest
  and TabPFN to the *middle* (TabPFN by mean-impute). A value sent to an extreme is catastrophic when the
  missingness actually sits at the opposite extreme; a value sent to the middle only loses the column's
  information. Same data, opposite cliffs for CatBoost vs XGBoost. LightGBM is data-dependent (docs do not
  fix the no-training-missing direction).
- **Mechanism shift is the honest limit TabPFN does not escape.** When the missingness-to-label rule
  *changes* between train and test, every native handler collapses and TabPFN is right there with them
  (having relied on the signal most, it has the most to lose). The only model the flip cannot betray is
  the **linear** one, because it never used the missingness. The prior protects you from the *absence* of
  training missingness, not from a *changing* rule. You monitor that (e.g. indicator drift / PSI); you do
  not model your way out.

---

## Categorical variables

**Classical reflex:** pick an encoding by what the column represents (ordinal, one-hot, frequency,
target) and by the model. Target encoding must be cross-fit to avoid leakage.

**What TabPFN does:** you pass the raw column. TabPFN assigns each column a modality, then ordinal-encodes
every non-numeric column to integer codes through one shared encoder before the network sees a value. The
modality is mostly bookkeeping.

**The detection rule (constants in `tabpfn/inference_config.py`):**

```
MAX_UNIQUE_FOR_CATEGORICAL_FEATURES = 30   # >30 unique strings -> TEXT
MIN_UNIQUE_FOR_NUMERICAL_FEATURES   = 4
MIN_NUMBER_SAMPLES_FOR_CATEGORICAL_INFERENCE = 100
```

A string with 30 or fewer unique values is **categorical**, more than 30 is **text**, anything
numeric-looking (including integer codes) is **numerical**. The 30 cap is hard: the string branch never
consults `categorical_features_indices`, so you cannot force a 7000-level column to be categorical.
Integer-coded categoricals (risk grades, zip prefixes) are read as numbers by default.

**Text is identity-only in the local package.** Every non-numeric column, category and text alike, is
ordinal-encoded to integer codes and cast to float; nothing downstream ever asks for the text indices. So
a high-cardinality string becomes arbitrary integer codes with no semantic understanding. Per the Prior
Labs FAQ, the **hosted API** is different: it detects text and embeds its meaning. Same column, meaning
through the API, identity only locally.

**Measured results:**

- Across ordinal / one-hot / frequency / target, TabPFN's AUC lands within a few thousandths at every
  cardinality tried: **the encoding choice barely moves it**, and the gap to the classic models is
  clearest at high cardinality, where every classic model's line climbs (LogReg most encoding-dependent,
  then trees; RandomForest and LightGBM most representation-sensitive once cardinality is high).
- On real high-cardinality data (Amazon Employee Access, RESOURCE ~7,500 levels) TabPFN has the
  **smallest spread** across representations. The honest twist: the single best bar overall is **CatBoost
  native**, which beats TabPFN by a clear margin, and CatBoost also owns one of the worst (ordinal-encoded
  collapses it toward the base rate). The expertise "use CatBoost native, never ordinal-encode it" is
  exactly the decision TabPFN removes.

**Why an arbitrary integer order helps TabPFN but breaks a boosted tree** (the whole mechanism): a tree
makes axis-aligned threshold splits, so on arbitrary codes a threshold only separates a contiguous run of
codes, meaningless for a nominal category. Isolating one level costs ~2 splits; across thousands of levels
the tree runs out of budget and falls toward the base rate. TabPFN is not splitting on the axis; it reads
the values in context, so two rows sharing a code are just two rows with equal feature value, and it can
learn a non-monotonic per-code response. Native CatBoost avoids the trap via ordered target statistics;
ordinal-as-numeric throws that machinery away.

**What you still own:** target-encoding leakage (cross-fit it when you use it elsewhere), frequency
collisions, and knowing a model's best native path. Unseen categories at predict time map to NaN for a
categorical column (then flow into the native missing-value path) or to integer `-1` for a text column;
either way you do not hand-handle it.

---

## Correlated variables

**Classical reflex:** correlation heatmap, find near-duplicate pairs, drop one of each. The most-upvoted
Kaggle EDA notebook (Marcelino, House Prices, 33k+ upvotes) does exactly this.

**The split that is easy to miss:** correlation barely touches **accuracy**; it corrupts **attribution**
(which feature gets credit). The drop-a-twin habit is an *interpretation* fix, not an accuracy fix.

**Measured results:**

- **Accuracy is flat** under added copies for TabPFN, XGBoost, LightGBM, CatBoost, and logistic
  regression. The one mover is **RandomForest**, which sags as copies pile up: its per-split feature
  sampling keeps proposing the redundant copies and crowds out the informative ones.
- Dropping one of each House Prices twin changes test AUC by **ten-thousandths**, in either direction,
  for every model including logistic regression (where multicollinearity is the textbook worry).
- **Attribution breaks, and TabPFN is not immune.** As copies of a feature arrive, the permutation
  importance of the original feature falls toward zero for RandomForest *and TabPFN alike*, while accuracy
  never moves. On Breast Cancer (radius/perimeter/area twins, r > 0.99) a 0.97-AUC model reads as
  "nothing matters" until you keep one feature per correlation cluster, at a tiny accuracy cost. Pruning
  correlated features protects your interpretation, not your accuracy.
- **Real competition check (Santander):** dedup looks like a big TabPFN win, but staged removal shows
  almost all the gain lands at the **constant-column** step, not the correlated one. A zero-variance
  column is a wasted slot TabPFN still normalizes and attends to, while a tree never splits on it.
- **Feature ceiling:** TabPFN shrugs off both noise and correlated padding at the accuracy level (drop
  under 0.01 even at 200 extra columns). Growing toward the **~2,000-feature v3 envelope** is a gentle
  accuracy bleed plus a compute bill, not a cliff. XGBoost is bothered slightly more by noise than by
  correlated copies (copies still carry usable signal).
- **Correlation can hide in the missingness pattern.** Build a label boost when carrier columns go missing
  *together*: impute-and-forget posts zero or negative lift (filling erases the pattern), while native
  handling reads it. Here **both** XGBoost's native NaN routing and TabPFN's indicator channel capture it,
  TabPFN only a hair ahead. Joint missingness is real signal but not a TabPFN exclusive.

**The one genuine TabPFN hygiene rule:** drop **constant** columns. They are dead weight a tree ignores
but TabPFN still pays for.

---

## Feature engineering

**The clean split:** within-row features (a row's own values: interactions, ratios, polynomials, binning)
versus cross-row features (statistics over many rows: group-by aggregates, count/frequency encodings,
target encoding, entity aggregates). TabPFN recovers the first family for free and **genuinely needs the
second**, the opposite of "TabPFN does not need feature engineering."

**The unifying quantity:** the gain from an engineered feature equals its **incremental predictiveness
given what the model already recovers from the raw inputs.** A feature helps only when it carries signal
the model cannot reconstruct on its own.

**Within-row (measured):** make the target depend on an interaction `x0*x1` and dial its variance share
from 0 to 1. Handing each model the explicit `x0*x1`:

- **TabPFN's gain stays flat near zero** at every share: it forms the interaction from `x0` and `x1` via
  attention regardless of how important the interaction is.
- **LightGBM's gain climbs** to about +0.04 when the interaction is the whole target (it does not fully
  form the product among noise features).
- **LogReg gains hugely** (up to +0.3): a linear model cannot form a product at all.
- Real check (Taiwan credit utilization ratio = bill / limit): the ratio adds ~+0.002 over its own
  components and ~+0.007 against the full model. Tiny incremental signal, so it helps no model much. This
  is why within-row FE looks dead on real data.

**Cross-row (measured):** build entities each appearing several times, with a latent quality the target
depends on; the engineered feature is the entity's mean of `x` (a `groupby`, learned on train, mapped to
test, global mean for unseen entities).

- When entities are **high-cardinality and sparsely observed**, the aggregate gives **large gains to both
  TabPFN and LightGBM** (neither can pool an entity's rows from one observation). TabPFN's gain **peaks
  around +0.15** at moderate cardinality (20 rows/entity); at extreme sparsity (5 rows/entity, 1,200
  entities) the two are comparable.
- The gain **vanishes when entities are well sampled** (50 rows each, 120 entities): both recover the
  entity effect from the id itself, so the aggregate is redundant.
- **CatBoost gains nothing throughout:** its native ordered target statistics already encode the entity
  from its id, the one cross-row shortcut TabPFN lacks.
- Real check (Amazon Employee Access): **TabPFN gains ~+0.014 from frequency counts and ~+0.016 from
  combination counts**, real lift from features it cannot compute per row. LightGBM gains most (~+0.024).
  CatBoost loses a little (native target stats already encode the ids; raw counts are redundant noise).

**The single rule:** engineer the features your model cannot reconstruct from your data. For TabPFN that
usually means **cross-row, not within-row**. This is the old Kaggle playbook (Home Credit per-client
aggregates, Santander per-value frequency, IEEE-CIS UID/count features), and TabPFN benefits from it,
often more than a tuned GBM.

**Conditional caveats:** the cross-row gain requires high-cardinality, sparsely-observed entities;
well-sampled low-cardinality ids are recovered from the id alone. Dramatic synthetic gains (+0.16) need
the aggregate to carry most of the signal; on real data with strong existing features the gains are
smaller (+0.016) but in the same direction.

---

## Parameters (inference settings)

There is no hyperparameter *search* because the model is pretrained. You configure inference, and the
defaults are strong almost everywhere. The settings that actually move something:

**`n_estimators` (default 8) is bagging.** More differently-preprocessed views lower the variance of the
average. Two things a boosting practitioner should hold onto: (1) there is no training loop to overfit,
so on a fixed split the metric only wobbles within noise while the expected curve flattens, it does not
bend down; (2) the gain saturates, and *where* it saturates is set by how different the views are.

- On the **default menu**, accuracy is settled by **2 to 4 estimators**; 4 to 16 adds a few thousandths
  at most; time grows roughly linearly. The default 8 sits past saturation for the default menu.
- The saturation point is not a law, it tracks **diversity**. No-diversity (one recipe, shifts off) is
  flat, every n gives the same AUC. A **wider menu** (six recipes) keeps climbing to about 16. It pays off
  most where the default's own recipe fits the data poorly.

**The diversity sources (all in `inference_config`):**

| Source (default) | What varies per estimator |
|---|---|
| `PREPROCESS_TRANSFORMS` (2-recipe menu) | the scaling + categorical recipe |
| `FEATURE_SHIFT_METHOD` (`"shuffle"`) | column order (the main v3 source) |
| `CLASS_SHIFT_METHOD` (`"shuffle"`) | which class is treated first (weakest source) |
| `FEATURE_SUBSAMPLING_METHOD` (`"auto"`) | column subset (only when features > 200) |
| `SUBSAMPLE_SAMPLES` (`None`) | row subset (off by default) |

The default 8-estimator menu is 2 recipes split 4/4: estimators 0-3 use a squashing scaler then append
SVD components with shuffled ordinal categoricals; estimators 4-7 use a quantile-to-uniform transform
with codes-as-numbers. Within one recipe the copies differ mostly by **column order**; turn the feature
shift off (`None`) and same-recipe estimators collapse to **bit-identical** predictions (difference
exactly 0.0000), while the different-recipe pair stays apart. Killing the shift barely moves ensemble AUC
because the recipe-level diversity is what carries the ensemble. Class shift is a real but weak source: on
the full default config the on/off flip moves AUC by about 0.0002 (v3 has no fixed class slots, so
permuting labels and un-permuting is close to a no-op).

**Why preprocessing rarely moves the ranking** (a four-bucket frame for every knob):

- **(a) monotone per-feature reshape** (scalers, outlier clip): a tree is exactly invariant; TabPFN is
  empirically nearly so. Moves **calibration and the tails, not the ranking.** Direct check: across raw vs
  scaled, LogReg swings ~0.10 AUC while RandomForest, HistGBM, and TabPFN move under 0.001. In the sweep,
  `numeric transform off` is the worst knob for calibration (dECE +0.008) while ranking holds.
- **(b) a derived column handed over** (SVD, polynomial): helps only when the model cannot recover that
  signal in context at your sample size. `SVD off` barely moves anything on default data; in the regime
  SVD is built for (signal in one linear combination of many features, small n) it adds a small consistent
  lift and no more.
- **(c) a modality boundary crossed** (categorical-detection thresholds): the encoding flips and the
  prediction changes. This is the categoricals chapter's subject.
- **(d) ensemble decorrelation only** (feature and class shifts): variance down, expected prediction
  unchanged.

Across the sweep, ranking is flat for every knob (dAUC within 0.0015). The exception is the **context-size
knob**: `SUBSAMPLE_SAMPLES` is not a representation choice, it shrinks the in-context training set, so the
sweep is a **learning curve** (e.g. 120 to 500 rows climbs AUC 0.74 to 0.84, flattens past ~800). Reach
for it to trade accuracy for speed on large training sets. It is the opposite end of the trade from
`n_estimators` (more estimators average more views of the same rows; subsampling changes how many rows
each view gets).

**Calibration knobs (`balance_probabilities`, `softmax_temperature`) never change the ranking** because
both are monotone, so AUC and AUPRC are unchanged by construction. They shift where a fixed threshold
bites.

- `balance_probabilities=True` has a **closed form**: divide each class probability by its training
  frequency and renormalize; in log-odds it is `logit(p') = logit(p) - logit(pi)`, a constant shift that
  cannot reorder anything. Thresholding the balanced output at 0.5 is identical to thresholding the
  default output at the base rate. Use it when your action fires at a fixed 0.5 and you want that to mean
  the base rate. It is **not** `scale_pos_weight` for ranking.
- `softmax_temperature` (default 0.9) divides logits before the softmax: below 1 sharpens toward 0/1,
  above 1 softens toward 0.5. Sweeping it finely traces a clean calibration **U-curve** with a single
  minimum near **T = 1.0 to 1.2** on both an easy and a hard task (the pretrained ensemble is slightly
  over-confident, so softening helps a little: ECE ~0.02 vs ~0.03 at the default). The optimum landing in
  the same place on two tasks is why 0.9 is a safe default. Reach for it only when you can measure ECE on
  held-out data.

**Speed and memory (`fit_mode`, none of these change a prediction):** `low_memory` caches nothing and
re-runs preprocessing every predict; `fit_preprocessors` (default) fits preprocessors once and caches the
transformed training data; `fit_with_cache` also pushes the context through the transformer at `.fit()`
to store the key-value cache, so predict skips recomputing the training context and runs roughly twice as
fast at the highest memory cost. Score the same training data many times -> `fit_with_cache`; tight memory
or single prediction -> default. `memory_saving_mode` and `inference_precision` are speed/reproducibility
knobs that also do not move the output.

**Reading what TabPFN inferred:** after a fit, `inference_config_` holds resolved limits/thresholds and
`inferred_feature_schema_` shows the modality assigned to each column. The **envelope** (the hard
checkpoint ceiling) is ~1M rows, ~2,000 features, ~160 classes; `ignore_pretraining_limits` guards a
softer *recommended* range past which accuracy slips. The package ships more than one checkpoint
(`model_path`): a v2.5 family with large-features/large-samples variants, v3 variants for different
numeric priors (low-skew, quantiles), small samples, etc. For almost every use the `"auto"` v3 default is
right. `random_state` is fixed to 0 by default (unlike most sklearn estimators).

---

## Cross-cutting summary

What TabPFN takes off your plate (verified across notebooks):
- Feature scaling and the outlier clip (scale-invariant like a tree).
- Missing-value imputation (mean-impute + indicator baked in), including the vendor trap.
- Categorical encoding (pass raw; the encoding choice barely moves it).
- Within-row feature engineering (attention forms interactions and ratios).
- Hyperparameter search (pretrained; defaults are strong).

What you still own:
- **Cross-row feature engineering** (aggregates/counts on high-cardinality sparse entities): TabPFN
  cannot compute these per prediction and gains real lift from them.
- **Dropping constant columns** (dead weight a tree ignores but TabPFN pays for).
- **Monitoring a changing missingness mechanism** (the prior covers absent training missingness, not a
  rule that drifts).
- **Leakage-safe target encoding** when you use it elsewhere, and knowing a model's best native path
  (CatBoost native is the standing exception that can beat TabPFN at peak accuracy on high-cardinality
  categoricals).

Standing honesty caveats baked into the notebooks: the model roster runs on **default hyperparameters**,
so exact GBM gaps would shift with tuning; synthetic constructions are built to isolate a mechanism, so
the structural direction is trusted but magnitudes are dataset-dependent; per-dataset sign flips can hide
inside an average (e.g. `polynomial on`, `row subsample`), so a near-zero mean can be cancellation rather
than absence.
