# Modeling Handoff: Past-Model Layer for TabPFN Football Predictions

## Scope

Build a modeling-only extension around the current `predict.py` / `validate.py` pipeline. Use the same match-results data already in the repo. Do not add external data-source work here.

The objective is to recreate useful model families from prior international-football forecasting work and use their outputs as features, ensemble members, or stacker inputs alongside TabPFN.

Keep the final prediction pipeline TabPFN-inclusive.

## Existing Baseline

The repo currently:

- Loads `results.csv`.
- Builds chronological no-leakage features in `predict.build_features`.
- Uses TabPFN on features such as Elo, form, H2H, rest, neutral venue, and tournament importance.
- Validates with chronological/tournament folds in `validate.py`.

Preserve the existing canonical class order:

```python
LABELS = ["home_win", "draw", "away_win"]
```

Every model below must output probabilities in this order.

## General Design

Create a new module:

```text
model_zoo.py
```

Use a simple fit/predict interface:

```python
class BaseOutcomeModel:
    def fit(self, train: pd.DataFrame) -> "BaseOutcomeModel":
        ...

    def predict_proba(self, test: pd.DataFrame) -> np.ndarray:
        ...
```

Each model must be trained only on the fold's training rows and then applied to the test/future rows.

Do not compute model parameters once on all played matches and reuse them inside validation folds.

## Model 1: Elo Logistic

Purpose: stable pairwise-strength baseline and useful ensemble member.

Implementation:

- Train multinomial `LogisticRegression`.
- Minimum features:
  - `elo_diff`
  - `neutral`
  - `importance`
- Optional additional low-risk features:
  - `home_elo`
  - `away_elo`
  - `home_rest`
  - `away_rest`

Suggested implementation:

```python
from sklearn.linear_model import LogisticRegression

ELO_LOGIT_FEATURES = ["elo_diff", "neutral", "importance"]

clf = LogisticRegression(
    max_iter=2000,
    multi_class="auto",
    C=1.0,
)
clf.fit(train[ELO_LOGIT_FEATURES].values, train["outcome"].values)
```

Always reorder `clf.predict_proba` into canonical label order.

Output feature names:

- `elo_logit_p_home_win`
- `elo_logit_p_draw`
- `elo_logit_p_away_win`

## Model 2: Poisson Goal Model

Purpose: recreate classic football scoreline models, then aggregate scoreline probabilities into H/D/A probabilities.

Use only completed matches.

Recommended approach:

- Build a two-row-per-match training frame.
- One row predicts home goals.
- One row predicts away goals.
- Fit a regularized Poisson GLM using `sklearn.linear_model.PoissonRegressor`.

Training row schema:

```text
goals
is_home
neutral
importance
elo_diff_for_team
team=<attacking team>
opponent=<defending team>
```

For the home-goals row:

- `goals = home_score`
- `is_home = 1`
- `elo_diff_for_team = elo_diff`
- `team = home_team`
- `opponent = away_team`

For the away-goals row:

- `goals = away_score`
- `is_home = 0`
- `elo_diff_for_team = -elo_diff`
- `team = away_team`
- `opponent = home_team`

Use one-hot encoding for `team` and `opponent`. Keep unknown handling enabled for future/test teams:

```python
OneHotEncoder(handle_unknown="ignore")
```

Suggested sklearn pipeline:

```python
ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), ["is_home", "neutral", "importance", "elo_diff_for_team"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["team", "opponent"]),
    ]
)
```

Then:

```python
PoissonRegressor(alpha=1.0, max_iter=1000)
```

Prediction:

- For each fixture, create one home-goal row and one away-goal row.
- Predict `lambda_home` and `lambda_away`.
- Clip lambdas to a sane range, e.g. `[0.05, 6.0]`.
- Build a score matrix for goals `0..10`.
- Sum matrix cells:
  - home win: `home_goals > away_goals`
  - draw: `home_goals == away_goals`
  - away win: `home_goals < away_goals`
- Renormalize the three probabilities.

Output feature names:

- `pois_home_xg`
- `pois_away_xg`
- `pois_p_home_win`
- `pois_p_draw`
- `pois_p_away_win`

## Model 3: Dixon-Coles-Style Adjustment

Purpose: improve the Poisson model around low-score draws, especially `0-0`, `1-1`, `1-0`, and `0-1`.

Do this after the basic Poisson model works.

Start with a simple static rho parameter tuned by validation, not a full maximum-likelihood Dixon-Coles implementation.

Candidate values:

```python
rho_grid = [-0.20, -0.15, -0.10, -0.05, 0.0]
```

Apply a correction factor to score probabilities:

- `(0, 0)`: `1 - lambda_home * lambda_away * rho`
- `(0, 1)`: `1 + lambda_home * rho`
- `(1, 0)`: `1 + lambda_away * rho`
- `(1, 1)`: `1 - rho`

Then renormalize the full score matrix before aggregating H/D/A.

Pick `rho` using validation folds only.

Output feature names:

- `dc_p_home_win`
- `dc_p_draw`
- `dc_p_away_win`

If Dixon-Coles does not beat plain Poisson in pooled log-loss, do not use it in the final blend.

## Model 4: Elo-Trajectory Features

Purpose: capture prior-model ideas based on rating paths, not just current ratings.

Extend the existing chronological Elo pass to record per-team rating history.

For each row, before updating Elo with the current match, compute:

- current Elo for home and away.
- Elo 30 days ago.
- Elo 90 days ago.
- Elo 180 days ago.
- Elo 365 days ago.
- Elo trend over 90 days.
- Elo trend over 365 days.
- Elo volatility over 365 days.

Suggested feature names:

- `home_elo_lag30`
- `away_elo_lag30`
- `elo_lag30_diff`
- `home_elo_lag90`
- `away_elo_lag90`
- `elo_lag90_diff`
- `home_elo_lag180`
- `away_elo_lag180`
- `elo_lag180_diff`
- `home_elo_lag365`
- `away_elo_lag365`
- `elo_lag365_diff`
- `home_elo_trend90`
- `away_elo_trend90`
- `elo_trend90_diff`
- `home_elo_trend365`
- `away_elo_trend365`
- `elo_trend365_diff`
- `home_elo_vol365`
- `away_elo_vol365`
- `elo_vol365_diff`

Implementation detail:

- Keep `elo_history[team]` as a list of `(date, elo_after_match)`.
- For lag lookup, find the latest entry with `date <= current_date - lag_days`.
- If no historical point exists, use the team's current Elo or default `1500.0`.
- Volatility can be standard deviation of Elo values in the previous 365 days; default `0.0`.

These are ordinary TabPFN features, not standalone probabilities.

## Model 5: Bradley-Terry-Davidson Approximation

Purpose: produce a second pairwise-strength model with explicit draw tendency.

Do not overbuild this. A practical approximation is enough.

Option A, recommended:

- Train multinomial logistic regression with:
  - `elo_diff`
  - `abs_elo_diff`
  - `neutral`
  - `importance`
  - `form10_diff`
  - `gd10_diff`
- The `abs_elo_diff` term helps model draw likelihood, because draws are more likely when teams are close.

Add:

```python
feats["abs_elo_diff"] = feats["elo_diff"].abs()
```

Output feature names:

- `btd_p_home_win`
- `btd_p_draw`
- `btd_p_away_win`

Option B, only if time allows:

- Fit team latent strengths and a global draw parameter by maximum likelihood.
- Probability forms:
  - `p_home proportional to exp(str_home)`
  - `p_away proportional to exp(str_away)`
  - `p_draw proportional to draw_param * sqrt(exp(str_home) * exp(str_away))`
- Add home advantage to home strength when `neutral == 0`.

Option A is likely enough for stacking.

## TabPFN Augmentation

After generating model-zoo features, train TabPFN on:

- existing `FEATURES`
- Elo trajectory features
- base-model probability features from Elo logistic, Poisson, Dixon-Coles if retained, and BTD approximation.

Important:

- In validation, base-model probability features for each test fold must come from base models fit only on that fold's training rows.
- In final prediction, fit base models on all played rows before predicting future rows.

Do not use in-fold fitted base-model probabilities for training rows unless they are out-of-fold. For stacking, use OOF predictions.

## Ensemble Methods

Implement two ensemble options.

### Option 1: Log-Opinion Pool

Blend probabilities multiplicatively:

```python
def log_pool(parts, weights, eps=1e-6):
    logp = np.zeros_like(parts[0])
    for P, w in zip(parts, weights):
        P = np.clip(P, eps, 1.0)
        logp += w * np.log(P)
    out = np.exp(logp)
    return out / out.sum(axis=1, keepdims=True)
```

Start with:

```python
weights = {
    "tabpfn": 0.65,
    "poisson": 0.20,
    "elo_logit": 0.10,
    "btd": 0.05,
}
```

Tune weights on validation folds only.

Use a coarse grid first:

- TabPFN: `0.45, 0.55, 0.65, 0.75`
- Poisson: `0.10, 0.20, 0.30`
- Elo logistic: `0.05, 0.10, 0.20`
- BTD: `0.00, 0.05, 0.10`

Normalize candidate weights to sum to 1 before evaluation.

### Option 2: Stacker

Use OOF base-model predictions to train a multinomial logistic stacker.

Input features:

- logits or clipped probabilities from each base model.
- Prefer logits:

```python
logit_p = np.log(np.clip(P, 1e-6, 1.0))
```

Stacker model:

```python
LogisticRegression(max_iter=2000, C=0.25, multi_class="auto")
```

Validation:

- Report leave-one-fold-out stacker performance.
- For each held-out fold, train the stacker on OOF rows from all other folds, then predict the held-out fold.

Use the stacker only if it beats the best tuned log-opinion pool by pooled log-loss.

## Validation Changes

Extend `validate.py` so each fold reports:

- `tabpfn_base`
- `tabpfn_augmented`
- `elo_logit`
- `poisson`
- `dixon_coles`, if implemented
- `btd`, if implemented
- `log_pool`
- `stacker`, if implemented
- `uniform`
- `base_rate`

The key metric is pooled multi-class log-loss across all selected folds.

Recommended validation command:

```bash
uv run python validate.py --folds wc2026,worldcups,majors,months --months 6 --refresh
```

Write OOF predictions to:

```text
validation_model_zoo_oof.csv
```

Suggested columns:

```text
fold
date
home_team
away_team
outcome
tab_base_p_home_win
tab_base_p_draw
tab_base_p_away_win
tab_aug_p_home_win
tab_aug_p_draw
tab_aug_p_away_win
elo_logit_p_home_win
elo_logit_p_draw
elo_logit_p_away_win
pois_p_home_win
pois_p_draw
pois_p_away_win
btd_p_home_win
btd_p_draw
btd_p_away_win
log_pool_p_home_win
log_pool_p_draw
log_pool_p_away_win
```

## Final Prediction Flow

For `predict.py` production mode:

1. Load data.
2. Build chronological base features.
3. Add Elo trajectory features.
4. Split into played and future.
5. Fit base models on played rows only.
6. Predict base-model probabilities for future rows.
7. Train augmented TabPFN.
8. Predict future rows with augmented TabPFN.
9. Produce final probabilities using either:
   - tuned log-opinion pool, or
   - validated stacker.
10. Pass final probabilities through `clip_normalize`.
11. Validate and write submission.

## Acceptance Criteria

- `uv run pytest` passes.
- `validate.py` prints pooled log-loss for every base model and ensemble.
- At least one ensemble method beats current raw TabPFN on pooled validation before it is used in `predict.py`.
- No model uses future outcomes or same-fold fitted base probabilities.
- Final `predictions_YYYYMMDD.csv` passes `validate_submission`.

