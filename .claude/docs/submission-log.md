# Submission log — 2026 Football Forecast (TabPFN)

Competition metric: average multi-class log-loss over the World Cup knockout games, submitted
bracket by bracket, each bracket closing ~8h before its first kickoff. Only the **90-minute
result** counts (extra time and penalties are draws). Matching is **teams-only** since the date was
dropped from scoring on 2026-07-09 (home/away order and spelling still matter). Missing match = ln(3)
= 1.0986.

Scored on `results.csv` (martj42), with 2026 knockout scorelines corrected to their 90-minute value
before scoring/feature-building. All prediction files pass `gates.clip_normalize` + `validate_submission`
(0<p<1, rows sum to 1).

## Rounds

| Round | File | Data snapshot | Modeling state | Result |
|---|---|---|---|---|
| Group MD3 | `predictions_20260626.csv` (12) | rows 49477, latest 2026-06-27 | per_team context + recent-h2h | 0.7383, argmax 8/12 |
| **R32** | `predictions_20260628.csv` (16) | rows 49493, latest 2026-07-03 | per_team + recent-h2h | **0.8033**, argmax 11/16 |
| **R16** | `predictions_20260704.csv` (8) | rows 49501, latest 2026-07-06 | + routed confederation matchup (shipped 2026-07-04) | **0.8221**, argmax 6/8 |
| **QF** | `predictions_20260709.csv` (4) | rows 49505, latest 2026-07-11 | + 90-min historical relabel (shipped 2026-07-09); draw calibration **rejected** via odds check | **0.9005**, argmax 2/4 |
| **SF** | `predictions_20260713.csv` (2) | rows 49507, latest 2026-07-15 | pure model; market blend **rejected** (28-game backtest) | **0.9899**, argmax 2/2 |
| **3rd** | `predictions_20260716.csv` (1) | rows 49507, latest 2026-07-15 | third-place draw-**deflation** (λ=0.40) | **1.1213**, argmax 0/1 |
| **Final** | `predictions_20260718.csv` (1) | rows 49507, latest 2026-07-15 | pure model, no draw adjustment | **1.1594**, argmax 0/1 |

Rolling knockout score: R32+R16+QF (28 games) **0.8226**; +SF (30) **0.8338**; +3rd place (31) **0.8430**; **+final (32 games) 0.8529** (final leaderboard number).

QF outcomes: France 2-0 Morocco (win), Spain 2-1 Belgium (win), Norway-England and Argentina-Switzerland both **level at 90** (won in extra time) = **90-minute draws**. We predicted the two draws as wins, so both scored ~1.2-1.35. The draw boost we rejected would have scored better on this bracket: cal08 0.8513, cal145 0.8266 vs the raw 0.9005. Two of four draws (0.50) matches the historical QF draw rate; across all 28 KO games the realized draw rate is 0.286, close to the model's ~0.27, so the QF was a high-draw round more than a calibration error, but the boost was the right hedge for this bracket. Lesson carried to SF/final: lean toward a modest draw boost.

SF outcomes: France 0-2 Spain (regulation Spain win), England 1-2 Argentina (regulation Argentina win). We were the contrarian on both, leaning Spain against the market's France and Argentina against the market's England; both came in. Per-game 90-min log-loss vs de-vigged market: FRA-ESP 0.977 vs 1.235, ENG-ARG 1.003 vs 1.140 (NEXUS beat us only on ENG-ARG, 0.902, leaning Argentina harder). Both toss-ups, so ~0.99 each is close to the 1.10 floor; the point is we did not blend toward a market that lost both.

Third-place outcome: England beat France 6-4, an **England 90-minute win** (not a draw). We favored France (deflated file France 0.516 / draw 0.159 / England 0.326) so the argmax missed, but the deflation *helped*: it moved mass off the draw onto both teams, so England's cell was 0.326 (scored 1.121) instead of the raw 0.263 (would have scored 1.334). The draw-deflation saved ~0.21 on this game even though the favorite lost, because third-place games almost never draw and the mass that would have sat on the draw was redistributed to the winner's side too.

Final outcome: Spain 0-0 Argentina, a **90-minute draw**. We submitted the pure model (Spain 0.431 / draw 0.314 / Argentina 0.256), no draw adjustment, scoring 1.159 on the draw cell (just above uniform's 1.099). This is the one round where the finals-draw base rate (finals draw ~0.41-0.50 at 90 min, our OOF finding) pointed the right way and we set it aside: four independent conditional estimates for this specific matchup all clustered at ~0.26-0.32 draw (us 0.314, 20-book market 0.315, Opta 0.290, NEXUS 0.256), so we held with the consensus. The draw came in and every model-based source lost to uniform on this game; ranked on the drawn final, market 1.156 ≈ us 1.159 < Opta 1.238 < NEXUS 1.365. Not chasing NEXUS's Argentina lean was still correct (it took the worst hit), but a modest draw boost (λ≈1.25, draw→0.36) would have saved ~0.15 here. The honest read: defensible process, single-game realization against the median, and the base-rate lever we had prepared would have paid off.

Group MD3 is the final group matchday; listed for completeness. The tracked competition metric is the
knockout rounds.

## Per-round misses (all were 90-minute draws unless noted)

- **Group MD3** (4 misses): Cape Verde-Saudi Arabia, Egypt-Iran, Colombia-Portugal, Algeria-Austria — all draws we put ~0.29 on.
- **R32** (5 misses): Germany-Paraguay, Netherlands-Morocco, Belgium-Senegal, Argentina-Cape Verde (p_draw 0.087), Australia-Egypt — all 90-min draws (penalty/ET games). The model never picks the draw as argmax for a favorite.
- **R16** (2 misses): Brazil-Norway (Norway won 2-1, we had Brazil favored), Switzerland-Colombia (0-0 draw, we had Colombia).

The recurring failure mode is the knockout draw: favorites that fail to win in regulation. This is the
measured miscalibration behind the 90-min relabel and the draw-calibration work.

## Key decisions

- **90-minute scoring (throughout).** Every 2026 knockout that went to extra time or penalties is scored as a 90-minute draw. Applied manually to `results.csv` each round; the historical pool relabel shipped into `predict.py` for the QF.
- **Confederation-matchup routing (R16 onward).** Confed-aware model on inter-confederation ties, base model otherwise. Shipped 2026-07-04.
- **QF: raw model over a draw boost.** The model under-draws knockouts on average, so a draw-additive boost (cal08 δ=0.08, cal145 δ=0.145) was prepared. The de-vigged 90-minute market draw for the four specific QF ties averaged ~0.257 (France-Morocco 0.248, Spain-Belgium 0.241, Norway-England 0.269, Argentina-Switzerland 0.271), right where the raw relabel file already sat (avg 0.269, mean abs dev 0.024). Both boosts overshot the market (cal08 dev 0.066, cal145 0.104), so the raw file was sent. Lesson for SF/final: check the 90-min 1X2 odds first, boost only a game the model genuinely sits below market on.
- **SF: pure model over a market blend.** A 28-game backtest on this tournament's own played knockouts (R32/R16/QF) had the routed TabPFN at 0.8226 vs de-vigged market 0.8308-0.8456 and NEXUS 0.8737; log-loss rose monotonically with any market weight (ex-post optimum w_model=1.0). Submitted pure via `blend_market.py --w-model 1.0`: France-Spain 0.306/0.318/0.376 (lean Spain), England-Argentina 0.308/0.325/0.367 (lean Argentina). Both contrarian calls came in; the 1/3 blend we rejected would have added +0.14 to FRA-ESP alone. Caveat: N=28, paired 95% CI for (market-model) ~ [-0.03,+0.08] crosses zero.
- **3rd place: draw-deflation (λ=0.40).** Third-place playoffs almost never draw at 90 minutes (1/20 historical; WC 0/7). The model puts ~0.32 draw on them, a dead-rubber effect the Elo/form features do not encode. Multiplied the draw cell by 0.40 (draw 0.320 -> 0.159), leave-one-out validated over the 20 thirds (pooled 0.950 raw -> 0.841 honest LOO, 19/20 improve). England won 6-4, so the argmax (France) missed, but the deflation still saved ~0.21 by redistributing draw mass onto both teams. Apply only to consolation fixtures, not other rounds.
- **Final: pure model, draw held.** The finals-draw base rate (~0.41-0.50 at 90 min, OOF-measured) argued for a boost, but four independent conditional estimates for Spain-Argentina specifically (us 0.314, 20-book market 0.315, Opta 0.290, NEXUS 0.256) all clustered at ~0.30, the market line had not drifted, and draw-underpricing evidence is weak/non-systematic. Held the pure model (Spain 0.431/draw 0.314/Argentina 0.256). The game drew 0-0; a modest boost (λ≈1.25) would have saved ~0.15. This is the one round where the prepared base-rate lever was correct and we did not pull it, a defensible-but-losing single-game call.
