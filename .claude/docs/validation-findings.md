# TabPFN Football: Validation Findings & Baseline

What we know after setting up the environment, locking the data/fixture source, and building
a validation harness for the Prior Labs World Cup game-outcome competition. Captured
2026-06-26, before the first scored bracket opens (27 Jun).

The one-line takeaway: the starter pipeline (TabPFN + 26 engineered features) scores ~0.95
log-loss on World Cup matches and is **statistically tied with a one-feature Elo logistic**,
and post-hoc calibration does not help. To climb the leaderboard we need new signal or
ensembling, not tuning.

## Competition rules that constrain modeling

Source: https://ux.priorlabs.ai/football/terms (full rules pasted into the session).

- **Metric:** average multi-class log-loss over in-scope matches; lower wins. Prize is a DS
  interview at Prior Labs GmbH.
- **Per-bracket rolling submission**, each bracket closing **8h before its kickoff**. Not a
  one-shot. The data has only a `date` (no kickoff time), so we cannot compute the cutoff
  ourselves; the platform enforces it and we submit early. Prize tiebreak favors the earliest
  submission.
- **90-minute result only** (extra time / penalties ignored; 1-1 then penalties = draw). Draw
  mass in knockouts is real.
- **Submission CSV** must match the repo schema (`predictions_example.csv`:
  `date,home_team,away_team,predicted,p_home_win,p_draw,p_away_win`; the team-name strings are
  the "codes"). Each probability strictly `0 < p < 1`, the three sum to 1, no missing matches.
- **A missing match scores as uniform 0.33/0.33/0.33** (log-loss 1.0986). Never omit a match;
  that value is also a floor, so a no-edge match is safer near uniform than confidently wrong.
- **Allowed:** external data (if the repo reproduces predictions from it, it is included or at a
  public URL, and we hold rights to use *and publish* it) and **ensembling/stacking** with
  non-TabPFN models, as long as TabPFN is in the pipeline.
- Abandoned/postponed/forfeited/disputed matches are excluded; organizers' result determination
  is final. Disqualification for manipulation, so leakage discipline is also compliance.

## Environment

uv project (`pyproject.toml` + `uv.lock`, Python 3.11), **local `tabpfn==8.0.8` on the Tesla T4**
(torch 2.12.1+cu130, CUDA 13). `device="auto"` so the same code reproduces on CPU. Local package
is allowed (rules say only "use TabPFN") and is the stronger reproducibility story than the
hosted client. Reproduce with `uv sync`. Note: the lock pulled pandas 3.0.3 (a major version).

## Data and fixtures

- Source: martj42/international_results `results.csv`, 49,477 rows
  (`date, home_team, away_team, home_score, away_score, tournament, city, country, neutral`).
  No kickoff time; `city`/`country` give the venue.
- **Fixtures are martj42's empty-score rows**, rolling ~2 days ahead. As of 26 Jun only the
  26-27 Jun group finale (12 matches) is scheduled; knockout fixtures appear once groups resolve.
  All 24 upcoming teams have long histories under the exact same name, so features are real, not
  defaulted.
- **The whole World Cup is neutral** (`neutral=True`), so the 65-pt home bonus is off. The model
  still learned a home prior from mostly non-neutral history, a small residual miscalibration on
  every match.
- Coverage bug fixed in `predict.py`: fixture selection was `date > TODAY` (dropped same-day
  matches); now `date >= TODAY`.

## Validation harness

Run order: `uv run python validate.py` -> `uv run python calibrate.py` -> `uv run pytest -q`.

- **`validate.py`** — leakage-safe walk-forward + tournament-holdout backtest on log-loss.
  Features built once (single chronological pass), sliced by date per fold; each fold trains only
  on pre-window matches. Baselines: uniform, base-rate, Elo-only (logistic on `elo_diff`).
  Bootstrap CI; saves out-of-fold predictions to `validation_oof.csv`. Headline fold is the
  WC2026 group stage (60 played matches: same teams, same neutral venues we predict).
  Flags: `--folds wc2026,worldcups,majors,months --max-train --n-estimators`.
- **`calibrate.py`** — post-hoc temperature scaling (honest leave-one-fold-out) and base-rate
  balancing, with reliability tables.
- **`gates.py`** — `clip_normalize` (strict 0<p<1 + sum to 1), `validate_submission` (schema,
  bounds, duplicates, coverage vs a fixture list), `provenance`/`write_provenance` for §6.
  Wired into `predict.py`: every run clips, validates (fails closed), and writes a provenance JSON.
- **`tests/test_gates.py`** — 8 tests, all failure modes.

## Baseline findings (measured)

Backtest on 252 matches across WC2014/2018/2022 and the WC2026 group stage, max_train 10000,
n_estimators 8, default settings.

Pooled log-loss (the competition metric):

| method | log-loss |
|---|---|
| TabPFN (current pipeline) | 0.978 |
| Elo-only (logistic on `elo_diff`) | 0.977 |
| base rate | 1.067 |
| uniform | 1.099 |

TabPFN 95% bootstrap CI [0.910, 1.057], Brier 0.578, accuracy 0.552, ECE 0.057.

Per fold (TabPFN vs Elo): WC2026 0.925 vs 0.921 (acc 60%), WC2014 0.918 vs 0.919, WC2018 0.981
vs 0.988, WC2022 1.085 vs 1.076 (upset-heavy, even base-rate beats both).

Calibration (on the out-of-fold predictions):

| method | log-loss | ECE |
|---|---|---|
| raw (default T=0.9) | 0.9780 | 0.057 |
| temperature, global T=1.18 | 0.9746 | 0.054 |
| temperature, leave-one-fold-out (honest) | 0.9806 | 0.043 |
| temperature + balance | 1.031 | 0.066 |

**Reading:** features add no edge over `elo_diff` on tournament matches (the within-row stats are
mostly recoverable; Elo already encodes strength). Calibration is a dead end: the honest LOO
estimate is no better than raw, and `balance_probabilities` hurts; the model is already
well-calibrated, so log-loss is limited by discrimination. The README's 0.861 is optimistic
(mixed easy matches); the WC-specific ~0.95 is the number to trust.

## Strategic implications (how to actually beat Elo)

Tuning and within-row features are dead ends here. The levers, in rough priority:

1. **Market-derived probabilities.** De-vigged bookmaker odds are the standard hardest baseline;
   as a feature and/or an ensemble member they usually beat a pure-strength model. Check rights to
   publish the odds source first.
2. **Ensembling** TabPFN with Elo and/or market (rules allow it explicitly).
3. **Cross-row / external signal** TabPFN cannot reconstruct: FIFA ranking, squad market value,
   per-entity aggregates. Validate each on out-of-fold log-loss, not intuition.
4. **Custom TabPFN context.** Weight or restrict the in-context training set toward tournament /
   neutral matches so in-context learning matches World Cup conditions; consider home/away-swap
   augmentation for the all-neutral setting.

## Open integration items

- Freeze a dated data snapshot at submit time (provenance already records sha256 + source + commit).
- Add an explicit leakage assertion test (currently prevented structurally by the chronological pass).
- Cross-check the generated fixtures against the platform's "missing matches" warning at upload.

## Experiment log

- **Tournament-state features (2026-06-26): null.** `features_tourn.py` adds point-in-time group standings (points/GD/played per team within a finals instance); A/B in `exp_tourn.py`. On the 252-match tournament-level backtest, pooled log-loss 0.978 -> 0.977 (noise); on matchday-3 final group games slightly worse (1.036 -> 1.044, n=60). Not integrated.
- **Custom context by match type (2026-06-26): null.** `exp_context.py` selects the in-context pool by type. Base log-loss: recent 0.978, neutral 0.977 (tie), finals 0.981, worldcup-only 0.992. At comparable size neutral == recent; smaller pools lose to the learning curve. The strength->outcome mapping is type-invariant, so context type alone does not help.
- **Round-by-round per-game context sweep (2026-06-26): per_team context is a real win over recent; Elo still leads.** New harness `validate_rounds.py` (`rounds.py` + `context.py`): predict each past-WC knockout round knowing prior rounds, recency cutoff(2002)+decay(8y half-life), per-fixture context schemes, leave-one-WC-out selection, paired CIs. On 96 recency-weighted knockout matches across WC2002-2022: recent 0.972, data_richness 0.959, **per_team 0.953**, similarity 0.960, **elo 0.923**, base_rate 1.021, uniform 1.099. Paired vs recent: per_team -0.0194 [-0.0348, -0.0045] (CI excludes 0; LOWCV picks per_team in all 6 folds) -> genuine improvement; data_richness/similarity within noise. But TabPFN(per_team) 0.953 still does NOT beat Elo 0.923 on knockouts (closes ~40% of the gap). Per-round: R16 is TabPFN's strongest (0.832 vs Elo 0.798); QF is hard for all (~1.15). Next lever: ensemble TabPFN(per_team) + Elo.
- **Euro + Copa expansion (2026-06-26): per_team holds, ties Elo on the broad set.** Extended `rounds.py` to Euro (2016/2021/2024) and Copa America (2015/2016/2019/2021/2024) knockouts; 181 recency-weighted KO matches across 14 tournaments (cutoff 2002, half-life 8y). recent 0.961, data_richness 0.955, **per_team 0.9515**, similarity 0.960, **elo 0.9539**, base_rate 1.068, uniform 1.099. Paired per_team vs recent -0.0097 [-0.0184, -0.0016] (CI excludes 0; LOWCV picks per_team 14/14). On this broad set per_team slightly *beats* Elo, but on the WC-only slice Elo is still stronger (0.92), so for the 2026 target Elo remains the bar. Per-round: per_team wins QF (1.067 vs Elo 1.093), Elo wins SF/third_place.
- **Ensemble per_team + Elo (2026-06-26): null/negative.** `ensemble.py`, post-hoc log-opinion (geometric) and linear pools on the 181-match OOF, mixing weight chosen by leave-one-tournament-out. Best fixed-weight log-opinion (a~=0.6-0.7) 0.9507, a 0.0008 gain over per_team alone (0.9515) -> within noise; in-sample global-best 0.9506. Honest leave-one-tournament-out selection is *worse* than either component, 0.9638, because the optimal weight is unstable across tournaments (per-fold picks span 0.05-1.0): paired vs per_team +0.0123 [+0.0044, +0.0205] (CI excludes 0, significantly worse), vs Elo +0.0099 [-0.0029, +0.0228] (tied). Mechanism: per_team TabPFN and Elo both encode team strength, so their errors are correlated and a pool cannot decorrelate them; the per-round wins do not aggregate into a stable global edge. The blending ceiling is ~0.001. Lesson: the next lever must be an *orthogonal* signal (match-relevance, market odds), not another strength model.
- **Match relevance / dead-rubber cleaning (2026-06-26): null.** `relevance.py` recovers group assignments from the group-stage schedule by union-find (verified: all 8 WC2018 groups match the published draw; 100 groups of 4 + Copa-2021's two groups of 5, zero malformed) and flags final-matchday group games (the last group game for both teams, where rested-squad dead rubbers concentrate). `exp_relevance.py` drops each team's flagged games from its per_team context on the 181-match KO harness: per_team 0.9515 -> per_team_clean 0.9517, paired +0.0002 [-0.0033, +0.0036] (dead on zero). Why null: true dead rubbers are ~1-2 per tournament (far too sparse to move long-run strength), and form features already add no edge over Elo, so cleaning them can't help. Note this cleans context *exemplars*, not the fixture's own form windows; that fuller variant is untested but the convergent evidence (this null + form-adds-nothing + strength-saturated) makes it very unlikely to differ. Group inference itself is reusable for other features. **Confirms: strength-flavored levers are exhausted near Elo; need orthogonal signal.**
- **Recent head-to-head features (2026-06-26): first feature with a real (if not-yet-significant) gain.** `features_h2h.py` adds last-k h2h count/win-rate/goal-diff/recency-weighted-gd on top of the all-time h2h already in FEATURES; `exp_h2h.py`/`exp_h2h_robust.py` A/B on the 181-match KO harness with per_team context. Window sweep: base 0.9515; rh2h3 0.9504 (-0.0011); **rh2h5 0.9492** (paired -0.0023 [-0.0058, +0.0009]); rh2h10 0.9497 (-0.0018). k=5 best, stable across windows. **0.9492 is the best number measured** (beats Elo 0.9539 by 0.0047, per_team by 0.0023). Diffuse across rounds (best R16 0.861->0.857 n=72; helps final), better on 9/14 tournaments LOWCV. Paired CI still includes 0 -> promising, not conclusive at n=181, but consistent and ~zero downside (CI upper +0.0009). Marginal signal over per_team (which has both teams' full history + all-time h2h) is the *recency of the specific matchup*, partly orthogonal to strength. Recommend integrating (k=5) into `predict.py` for the rolling submission.
- **Integrated into production (2026-06-26).** `predict.py` now generates the submission with the validated config: `predict_per_team` fits one TabPFN per distinct fixture pair on its per_team context (two teams' history + capped recent general pool, n_estimators=8) over `MODEL_FEATURES` = 26 base + 4 recent-h2h (k=5). Replaces the old single global `train(played.tail(MAX_TRAIN))`; `train()` removed. Backtest log-loss is now computed column-aligned by hand (sklearn `log_loss` silently reorders proba columns to lexicographic, which had inflated the printed number to 2.5; correct value 0.523 on the May-2026 sanity month, 85% acc, recent friendlies so easy). Verified: 10/10 tests pass, submission gates pass, provenance written, CSV valid (0<p<1, rows sum to 1). When R32 fixtures populate `results.csv`, `uv run python predict.py` emits the scored-bracket submission.
- **TabPFN version swap + 3-way ensemble is null/negative (2026-07-09, `exp_modelver.py`).** Swept the three cached classifier checkpoints (v2.5 / v2.6 / v3) at the per_team + recent-h2h config on the 201-match KO harness, holding features and context fixed and varying only `model_path` (a bare filename resolves from `~/.cache/tabpfn`; the package infers the version from the name, and `"auto"` = v3). Measured without the confed routing, so v3 lands at the pre-routing h2h number; routing is version-agnostic and does not change the ranking. **v3 is best and is the shipped default:** on the 181-match no-ConfedCup slice v3 reproduces **0.9492** exactly (consistency check against the recent-h2h entry above). Full 201: v3 0.9477, v2.5 0.9593 (paired +0.0116 [+0.0036, +0.0198]), v2.6 0.9583 (+0.0106 [+0.0027, +0.0187]), ens_mean 0.9547 (+0.0070 [+0.0020, +0.0121]). WC-only 96: v3 0.9482 vs v2.5 0.9679 / v2.6 0.9632 / ens 0.9593, so the gap widens on the 2026-relevant slice. Every paired CI excludes 0 the wrong way: the older/smaller checkpoints are reliably worse, and the equal-weight ensemble sits between v3 and the v2.x pair (dilutes the strong model rather than decorrelating). Mechanism = near-zero disagreement: pairwise mean L1 between probability vectors is 0.031-0.042 (max 2.0), so three different model versions on the same inputs are near-copies with no errors to decorrelate. Fourth ensembling null after per_team+Elo, bagged-context, and the GBM family, same root cause. Corollary for input-preprocessing bags: a full version swap disagrees by only ~0.04 L1 and `n_estimators=8` already ensembles TabPFN's internal preprocessing, so external preprocessing perturbations have an even lower ceiling. `--model-path` added to `validate_rounds.py` for future checkpoint A/Bs; production stays on v3 / `"auto"`.
- **n_estimators 8 -> 32 is flat/negative (2026-07-09, `exp_nest.py`).** Direct probe of the input-preprocessing-bag idea, since `n_estimators` IS TabPFN's internal preprocessing ensemble (feature rotations/permutations/power transforms averaged across estimators). On the 201-match KO set at per_team+rh2h/v3, n8 0.9477 vs n32 0.9502, paired +0.0026 [+0.0006, +0.0045] (CI excludes 0 the wrong way). The internal preprocessing ensemble is saturated at 8; 4x more estimators does not help and marginally hurts, so external hand-rolled preprocessing bags have no headroom either. n8 reused from `exp_modelver_oof.csv` (identical config), only n32 fit.
- **90-minute label reconstruction, Stage 0 (2026-07-09, `ninety.py` + 23-agent audit).** The competition scores the 90-minute outcome, but martj42 stores the extra-time-inclusive score, so ET-decided knockouts are labeled as wins/losses that were actually 90-minute draws. `ninety.py` reconstructs the 90-min score from `goalscorers.csv` (running-clock minute <=90 is regulation incl. stoppage; >=100 is unambiguous ET; 91-99 is the golden-goal ambiguous band) cross-checked with `shootouts.csv`. On the 229 backtest KO games (WC/Euro/Copa/Confed 1997-2024) coverage is **100%** and **28 games (12%) carry the wrong 90-min outcome**: 20 with a >=100' ET goal + 8 golden-goal-era games (91-99', all confirmed ET by a one-agent-per-tournament ground-truth workflow; 2005 GER-MEX third place verified via FIFA/ESPN as 3-3 in regulation, Ballack 97' in ET). 53 penalty games are already stored as draws. The audit found 0 false flips and 7 flips our code initially missed (all in the ambiguous band). **Honest re-score (no model rerun):** re-scoring the existing v3 predictions against the corrected labels moves pooled KO log-loss from **0.9477 (ET labels) to 1.0098 (90-min)**, i.e. the backtest was optimistic by **+0.062** on the 25 relabeled games in the 2002+ set; each takes 1.15-1.88 loss because the model put only ~0.15-0.32 on the draw. This is the systematic form of the R32 draw-misses. Whether retraining the context on 90-min labels recovers it (raises KO draw mass) is Stage 2. `goalscorers.csv`/`shootouts.csv` now cached in repo; 8 curated ambiguous resolutions hardcoded in `ninety.py`.
- **90-minute label reconstruction, Stage 2 retrain (2026-07-09, `exp_relabel.py`).** Relabeled all 161 reconstructable extra-time knockouts in the training pool to 90-minute draws (features left ET-based to isolate the label effect), re-ran per_team+rh2h / v3, scored on 90-minute labels, paired against the ET-trained v3 baseline on the same 201 games. **ET-trained 1.0098 -> 90-min-trained 1.0058, paired -0.0040 [-0.0085, +0.0007]** (directionally positive, CI touches 0, same magnitude and shape as the shipped recent-h2h feature). Mechanism: mean p_draw rose ~1pp uniformly (all KO 0.261 -> 0.271; the 75 true draws 0.270 -> 0.279; the 126 non-draws 0.256 -> 0.266), so the model lifts its draw prior rather than learning which games draw, which is why the gain is small. By round it concentrates in the final (-0.027) and QF (-0.013); R16/SF/third are flat-to-slightly-worse. Takeaway: the +0.062 backtest optimism is mostly irreducible (retraining recovers ~6% of it) because knockout draws are genuinely hard to predict, but the relabel is correct, ~zero-downside, and defensive on the exact R32 failure mode, so it clears the bar we used to ship recent-h2h. The comparison excludes 24 games the fresh run added that the reused baseline lacks (2026 R32 + Confed round-label drift). Open follow-ups: Elo computed on 90-min scores (Stage 3), and a knockout-specific draw calibration on 90-min labels (earlier calibration was null but measured on ET labels).
- **Elo / features on 90-minute scores is null (2026-07-09, `exp_elo90.py`).** Recomputed Elo/form/goal features from 90-minute scores (161 extra-time knockouts set to their level 90-min score) on top of the 90-minute labels, isolating the feature effect against the shipped label-only relabel (V1). V1 0.9648 -> V2 0.9644, paired **-0.0004 [-0.0043, +0.0035]** (225 games incl 2026 R32). Dead null: the ET-vs-90 score difference shifts a few teams' Elo by ~30 points on a couple of games, negligible in the strength axis Elo already dominates. Answers the original "Elo on overall vs 90-min" question: the label was the only part that carried the (small) gain; the feature scores do not matter.
- **Knockout draw calibration is a real miscalibration but a non-conclusive log-loss lever (2026-07-09, `exp_kocalib.py`).** On the shipped V1 90-minute OOF the model's mean p_draw is **0.264 vs an actual knockout draw rate of 0.359**, a clear under-prediction. Draw-specific calibration (additive boost to p_draw, honest LOTO-selected delta=0.145, which pulls mean p_draw to 0.362) gives point estimate **-0.0175** (the biggest lever this session) but paired **CI [-0.0545, +0.0178]** spans zero. Generic temperature and base-rate blending do nothing (median param 0), so the miscalibration is draw-specific, not general overconfidence. The gain is noisy because of round heterogeneity: draws are under-predicted in R16 (0.34 actual), QF (0.50), and final (0.65) where the boost helps strongly, but over-predicted in SF (0.24) and third_place (0.16) where it hurts, so a single global boost is blunt and per-round calibration is overfit-prone at n=16-72. Live-relevant: the QF (where we are) has a 0.50 draw rate vs 0.27 predicted, so a boost is strongly justified for the immediate round even though the pooled CI is wide. Not shipped; a judgment call left to the user.
