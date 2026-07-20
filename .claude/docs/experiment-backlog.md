# Experiment Backlog & Status

Single source of truth for every idea raised. Status: DONE (built + measured), NULL (built,
no effect), VALIDATED (built, significant win), PENDING (not built), DEFERRED (parked by
choice). Updated 2026-06-26.

Standing bar to beat: Elo-only logistic. On the 2026-WC-relevant slice Elo ~0.92 log-loss;
on the broad major-KO set Elo ~0.954, where TabPFN(per_team) now ties it.

## 1. Validation framework
- DONE — round-by-round, recency-weighted (cutoff+decay), honest leave-one-tournament-out
  selection, per-round + pooled weighted log-loss, paired Δ vs control, bootstrap CIs.
  Files: `validate_rounds.py`, `rounds.py`, `gates.py`, `calibrate.py`, the older
  `validate.py`. Mirrors how we're scored (knockout brackets).
- DONE — tournament expansion to Euro + Copa knockouts (14 tournaments, 181 KO matches).
- PENDING — Olympics (U-23 population, flagged cautious; not added).

## 2. Context engineering (`context.py`, `tabpfn-context-engineering.md`)
- VALIDATED — `per_team` (a fixture's two teams' own history + general pool): beats `recent`
  significantly (paired −0.0097 [−0.018,−0.002]; picked in all 14 LOWCV folds).
- NULL/within-noise — `data_richness`, `similarity` (raw-feature kNN), context-by-type
  (finals/neutral/worldcup), calibration (temperature/balance).
- NULL/negative — **bagged context ensemble** (`exp_ctxbag.py`, 2026-06-30): pool TabPFN fit on
  per_team + similarity + recent contexts (same MODEL_FEATURES), equal weight, linear and log
  pools. per_team alone 0.9493 beats every pool: bag2(per_team+sim) 0.9543 (paired +0.0051
  [-0.0004,+0.0108], 3/14), bag3 0.9561 (paired +0.0068 [+0.0011,+0.0130] -- CI excludes 0 the
  WRONG way, 4/14). similarity 0.9607 / recent 0.9601 are far weaker members, so averaging dilutes
  the strong per_team context instead of decorrelating it. Same failure as per_team+Elo: pooling
  needs members that are both good AND independent. Closes the last non-odds structural lever.
- PENDING (from the context doc, all LOW-EV now) — TabPFN-embedding retrieval (vs raw kNN);
  cluster-based query grouping (kmeans/spectral/hdbscan); active/diversity-based context selection;
  group-balanced context; chunked long context; bigger-context models (TabICL).

## 3. Group / qualifier points & match relevance
- NULL — finals group standings as raw features (`features_tourn.py`), tested null on the old
  252-match harness.
- DONE — group inference (`relevance.py`, union-find on the group-stage schedule; verified
  exactly against WC2018). Reusable foundation.
- NULL — dead-rubber relevance cleaning (`exp_relevance.py`): dropping each team's final-matchday
  group games from its per_team context, 0.9515 -> 0.9517, paired +0.0002 [-0.0033, +0.0036].
  Dead rubbers too sparse (~1-2/tournament) and form adds no edge over Elo. Confirms strength
  levers exhausted near Elo.
- PENDING but LOW-EV given the null above — explicit relevance-as-feature flags (moot for the
  KO-scored target since every KO game is max-relevance) and qualifier points. Only revisit if a
  fuller form-window recomputation is wanted; not recommended over orthogonal signal.

## 4. Model zoo (`modeling_handoff.md`) — DEFERRED by your earlier choice ("validation framework only")
- PENDING — Elo-logistic (full handoff version: elo_diff+neutral+importance; current baseline
  is elo_diff only), Poisson goal model, Dixon-Coles low-score adjustment, Bradley-Terry-
  Davidson, TabPFN augmentation with base-model probabilities, stacker. This is the next major
  workstream once the eval is locked. (Elo-trajectory features now DONE/NULL, see section 5.)
- NULL/negative — **Elo-trajectory (momentum) + strength-of-schedule** (`features_eloform.py`/
  `exp_eloform.py`, 2026-07-04). Two families read from the Elo *history* (not the level), the last
  untested non-redundant within-strength idea: Elo trend over last 5/10 games (home/away/diff) and
  mean pre-match opponent Elo over last 10 (home/away/diff). base 0.9493 vs base+eloform(9) 0.9533
  (paired +0.0040 [-0.0021, +0.0106], 5/14) vs base+lite(3 diffs) 0.9568 (paired +0.0075
  [+0.0006, +0.0145] -- CI excludes 0 the WRONG way, 5/14). Both worse; base wins 9/14. Trend/SoS are
  functions of Elo (already in as a level) and football momentum is weak/noisy, so they add input
  dimensionality near a saturated strength axis without orthogonal signal. Leakage-safe: reads
  pre-match home_elo/away_elo columns, played-only history, NaN on debut. Closes the Elo-trajectory
  stone left PENDING in the model-zoo handoff below.
- NULL — score MARGIN as a richer TabPFN target (`exp_margin.py`, 2026-06-27). Replace the
  3-class outcome with 5- or 7-bucket goal-margin classes, fit TabPFN (per_team + h2h, n_est=8),
  marginalize back to home/draw/away (floor 1e-4). result3 0.9492 vs margin7 0.9497
  (paired +0.0004 [-0.011,+0.012], 6/14) vs margin5 0.9513 (paired +0.0020, 5/14). Both within
  noise but on the worse side, win <half the tournaments. The scoreline is already extracted on
  the INPUT side (Elo uses a FIFA goal-difference multiplier; gf5/ga5/gd10/h2h_gd carry margin),
  so re-encoding magnitude in the target only adds sparser classes/variance, no new signal.
  Implication: the Poisson/Dixon-Coles goals model (same idea, stronger form) is LOW-EV now and
  still a strength model -- spend the window on orthogonal signal (odds/lineups), not B.

## 4b. Context SIZE — small query-local contexts: NULL/worse (`exp_ctxsize.py`, 2026-06-27)
- NULL/worse — kNN-in-standardized-feature-space contexts (nearest historical rows to each
  fixture, pool = all history), swept k in {25,50,100,200,400}. per_team(~5k) 0.9515 stays best;
  knn400 0.9777 (+0.0262 [+0.003,+0.049]), knn200 0.9784, knn100 0.9996, knn50 1.0581, knn25
  1.0695 -- monotonically WORSE the smaller/more-local the context, never beats per_team at any
  size. Small contexts are sparse + class-imbalanced (miss draws/away wins -> floored -> punished);
  team-identity context beats raw-feature proximity. Answers the "contexts too big/generic" critique:
  no, structured team context wins. Untested stone: kNN in TabPFN-embedding space (parked, low-EV
  given how clean this curve is).

## 5. External data sources — all PENDING
- Market / bookmaker odds (de-vigged): highest orthogonal signal; needs historical-international
  coverage check + rights to publish.
- External FIFA / World-Football-Elo ratings: likely redundant with our Elo (cheap to confirm).
- Lineups (age, caps, World-Cup experience): high leverage; openfootball CC0 for past WCs
  (backtest), live rights-clean source needed for 2026.
- NULL — squad strength (`features_squad.py`/`exp_squad.py`, 2026-06-28): Wikipedia squad avg
  age/caps + home-away diffs, asof-joined. base 0.9492 vs base+squad 0.9502, paired +0.0010
  [-0.0030, +0.0051], 6/14. Within-strength (older/more-capped squads ~ stronger teams ~ Elo);
  null. Data is compliant (CC BY-SA, cached squad_html/ + provenance) and available at predict
  time, but adds no edge.
- NULL — travel/climate burden (`geo.py`/`features_travel.py`/`exp_travel.py`, 2026-06-30): the
  FIRST orthogonal-to-strength lever tested. Great-circle distance home->venue, |Δlon|/15 jet-lag
  proxy, venue altitude + per-side altitude gap, plus home-away diffs (10 feats; a 4-feat "lite"
  variant). base 0.9493 vs base+travel 0.9493 (paired +0.0000 [-0.0038, +0.0039], 9/14) vs
  base+lite 0.9533 (worse). Dead-flat. Host-nation travel is already in `neutral`+HOME_ADV, and
  at n=181 KO the away/neutral travel asymmetry is swamped by the strength gap Elo already encodes.
  Coordinates are public facts (reproducible, no rights issue). KO coverage 1.0.
- Squad market value (low priority, not built).
- SMALL WIN — recent head-to-head (`features_h2h.py`, last-5 meetings, recency-weighted):
  best config measured, 0.9492 vs base 0.9515 / Elo 0.9539; paired -0.0023 [-0.0058, +0.0009]
  (promising, not significant at n=181), 9/14 tournaments LOWCV, ~zero downside. Integrate at k=5.
- VALIDATED + SHIPPED — **confederation matchup, applied by routing** (`features_group.py`,
  `exp_group.py`, `exp_confed.py`, 2026-07-04). Best add-on of the project and the first cross-row /
  cross-sectional signal (all prior features were within-team, already in the per_team context).
  Team->confed map is a public fact (hardcoded, ~98% coverage). Two parts tested: (a) cross-row Elo
  aggregates (global pctile, gap-to-top10, confederation mean Elo, team-minus-confed-mean) = NULL;
  (b) confederation matchup (same_confed + home/away confed codes) = REAL but only on inter-confed
  matches, carried by the *codes* (confed identity), consistent with "Elo is unreliable across
  confederations that rarely meet." Because the feature is near-constant on intra-confed games it
  HURTS there (+0.005), so shipping it naively nets ~0. Fix = **route**: use the confed-aware model
  only when confederations differ, base otherwise. Routed(confed) on the KO harness (201 matches incl.
  Confederations Cup, added for inter-confed power): -0.0058 [-0.0120, +0.0005] all-KO, -0.0109 on WC
  KO (the competition slice). Between recent-h2h (-0.0023) and per_team (-0.0097) in strength, no
  downside (intra-confed byte-identical to base). Now in `predict.predict_per_team` (fits base +
  confed-aware per context, routes per fixture). Encoding: `confed` (flag + both codes) beat codes-only
  and flag-only. Emitted the R16 submission (7/8 ties inter-confed -> confed model, Portugal-Spain -> base).
- Compliance for every source: raw snapshot + timestamp + URL + sha256 + license note
  (`gates.write_provenance` already does the hash/source/commit part).

## 6. Ensembling
- NULL/negative — **TabPFN(per_team) + Elo** log-opinion/linear pool (`ensemble.py`). Blending
  ceiling ~0.001 (within noise); honest leave-one-tournament-out weight selection (0.9638) is
  *worse* than either component because the optimal weight is unstable across tournaments. The
  two are correlated strength models, so a pool can't decorrelate their errors. See findings doc.
- NULL/negative — **TabPFN(per_team) + CatBoost/LightGBM** model-family ensemble (`exp_ensemble_gbm.py`,
  2026-07-04). GBMs fit on the full recency pool with decay-weighted samples, same MODEL_FEATURES,
  equal-weight linear + log pools. Every pool is worse than tab_pt 0.9493: best is tab+cat 0.9612
  (+0.0119 [-0.0002, +0.0237], 2/14); tab+lgb 0.982, tab+cat+lgb 0.979, all-four 0.972. The two
  diagnostics explain it: standalone the GBMs are weak members (cat 0.9797, lgb 1.0548, and
  tab_full 0.9601), and the only member decorrelated from TabPFN (lgb, per-match log-loss corr 0.77)
  is the weakest, while the competitive one (cat) is highly correlated (0.93). No member is both good
  AND independent, so no pool clears the base; a learned-weight stacker would send GBM weight ->0.
  Third ensembling null in a row (after per_team+Elo and bagged-context), same root cause: correlated
  members. Side result: TabPFN+per_team cleanly beats a tuned CatBoost and TabPFN-on-full-pool on the
  same features, validating the base model in the small-n KO regime.
- NULL/negative — **TabPFN version swap + 3-way ensemble** (`exp_modelver.py`, 2026-07-09). Cached
  classifier checkpoints v2.5/v2.6/v3 at per_team+rh2h, only `model_path` varied (`"auto"` = v3). v3
  is best and reproduces 0.9492 on the 181-match slice (consistency check); older/smaller checkpoints
  are reliably worse (full-set v3 0.9477 vs v2.5 0.9593 +0.0116 [+0.0036,+0.0198], v2.6 0.9583 +0.0106
  [+0.0027,+0.0187]; WC-only gap wider, 0.9482 vs 0.9679/0.9632). Mean-pool ensemble 0.9547 is worse
  than v3 alone (+0.0070 [+0.0020,+0.0121]). Cause: the versions barely disagree (pairwise mean L1
  0.031-0.042 of max 2.0), nothing to decorrelate. Fourth ensembling null, same root cause. Also caps
  the input-preprocessing-bag idea (smaller perturbation than a full version swap, and n_estimators=8
  already bags TabPFN's internal preprocessing). `--model-path` added to `validate_rounds.py`.
- PENDING — stacker on OOF base-model logits, worthwhile only once a genuinely *orthogonal* member
  exists (odds, relevance, xG-form), not another strength model or model family.

## Recommended order (subject to your call)
1. ~~Ensemble per_team + Elo~~ DONE, null (two strength models don't decorrelate).
2. Match-relevance flags + relevance-weighted form (your top pick), tested on group folds.
3. Recent-h2h and confederation features (cheap, orthogonal).
4. Model zoo (Poisson / DC / BTD / Elo-trajectory) + stacker.
5. External data: odds first, then lineups.

Key lesson so far: within-strength levers (features, calibration, context, and every ensembling
variant tried -- strength-on-strength, context-bagging, CatBoost/LightGBM model-family, and
TabPFN version-swap/ensemble) are exhausted near Elo, now including the last non-redundant feature,
Elo-trajectory/momentum +
strength-of-schedule (2026-07-04, null/negative). Ensembling keeps failing for one reason: no
available member is both competitive with TabPFN(per_team) AND decorrelated from it. Orthogonal signal is necessary but
not sufficient: the first orthogonal lever we built (travel/climate, 2026-06-30) was also null at
n=181 KO, because the effect is small and swamped by the strength gap Elo already encodes. The
orthogonal signals with plausible magnitude (market odds, xG-form, lineups) all fail the same wall:
no source with deep historical coverage AND a live-2026 feed AND publish rights. Treat further
single-feature additions as low-EV. The exceptions that ever moved the metric: recent-h2h and the
routed confederation matchup (the latter is the one *cross-sectional* signal -- population structure
the per_team context lacks -- and the strongest add-on). Both are in production.

PRODUCTION STATE (2026-07-04): `predict.py` ships per_team context + recent-h2h(k=5), n_estimators=8,
plus the **routed confederation matchup**: `predict_per_team` fits a base model (30 feats) and a
confed-aware model (+ same_confed + confed codes) on each per_team context, and routes inter-confed
fixtures to the confed model, all others to base (`add_confed_matchup`, `features_group.CONFED`).
Old global-recent model removed. Generates a valid, gated, provenance-stamped submission. Emitted the
R16 bracket (`predictions_20260704.csv`) on 90-minute-corrected R32 data. Next submission is the QF
bracket; remaining high-ceiling levers (odds, xG-form, lineups) stay blocked on publish-rights.
