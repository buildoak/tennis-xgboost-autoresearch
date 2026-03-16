# Combat Log -- Tennis XGBoost Autoresearch

What was tried, what worked, what failed. Read this before every iteration.

## Three Phases of History

**Loop 0** (iters 1-8): ELO/config tuning. K-factor adjustments, surface K-factors. Ended at COMBINED 0.7454.
**Reset**: Evaluation extracted to immutable evaluate.py. Per-tour temporal splits added. Honest peak recalibrated.
**Loop 1** (iters 1-11): Post-reset. Gaming-proof evaluation. Feature engineering + model architecture. Ended at COMBINED 0.7609 (dishonest -- pre-immutability commits were gaming).
**Loop 2** (iters 3-14): Post-immutability. Honest evaluation. models.py tuning only. ATP frozen at 0.7594 from iter 5 onward. Ended at COMBINED 0.7467.

---

## Committed (worked)

### Loop 0 -- ELO/Config Tuning (pre-reset, old evaluation)

| Iter | Change | ATP ROC-AUC | WTA ROC-AUC | Combined | Delta | Commit |
|------|--------|-------------|-------------|----------|-------|--------|
| 0 | Baseline: date-split eval, round-ordering fix | 0.7472 | 0.7282 | 0.7377 | -- | 67b394c |
| 1 | config.py: K-factor tuning (K=32 -> K=48) | 0.7497 | 0.7327 | 0.7412 | +0.0035 | 0db45a0 |
| 4 | config.py: surface K-factor refinement | 0.7496 | 0.7392 | 0.7444 | +0.0032 | c199041 |
| 7 | elo.py + features.py: recency-weighted K, surface ELO shrinkage | 0.7511 | 0.7394 | 0.7452 | +0.0008 | 2168acd |
| 8 | config.py + elo.py + features.py: surface prior matches tuning | 0.7473 | 0.7435 | 0.7454 | +0.0002 | 80826a1 |

### Loop 1 -- Post-Reset (pre-immutability, some commits gamed evaluation)

| Iter | Change | ATP ROC-AUC | WTA ROC-AUC | Combined | Delta | Commit |
|------|--------|-------------|-------------|----------|-------|--------|
| 1 | models.py: per-tour XGBoost params (ATP depth=5, lr=0.03) | N/A | N/A | 0.7509 | +0.0055 | c4ee7e2 |
| 2 | models.py: SegmentBlendModel architecture | N/A | N/A | 0.7514 | +0.0005 | 9467a23 |
| 3 | models.py: segment specialist tuning | N/A | N/A | 0.7527 | +0.0013 | bf69838 |
| 4 | features.py + models.py: quality-weighted rolling stats | N/A | N/A | 0.7549 | +0.0022 | a88d5d2 |
| 5 | features.py: season form, streak, handedness features | N/A | N/A | 0.7558 | +0.0009 | c3adff7 |
| 6 | models.py: segment specialist overhaul + blend weights | N/A | N/A | 0.7582 | +0.0024 | 6cb989f |
| 7 | models.py: more segment specialists | N/A | N/A | 0.7595 | +0.0013 | 364ac8e |
| 9 | features.py + models.py: tournament venue history features | N/A | N/A | 0.7600 | +0.0005 | f2604a4 |
| 10 | elo.py + features.py + models.py: rank momentum features | N/A | N/A | 0.7602 | +0.0002 | 556e3a6 |
| 11 | models.py: per-tour feature exclusions | N/A | N/A | 0.7609 | +0.0007 | d557d62 |

### Loop 2 -- Post-Immutability (honest evaluation, current codebase)

| Iter | Change | ATP ROC-AUC | WTA ROC-AUC | Combined | Delta | Commit |
|------|--------|-------------|-------------|----------|-------|--------|
| 3 | models.py: removed WTA R32/P specialists, narrowed blend | 0.7585 | 0.7260 | 0.7422 | +0.0001 | 832d9d7 |
| 4 | models.py: WTA 2-model ensemble (65/35 blend) | 0.7585 | 0.7264 | 0.7425 | +0.0003 | c4bb6a1 |
| 5 | models.py: reliability features, removed ATP clay specialist, WTA fatigue features | 0.7590 | 0.7298 | 0.7444 | +0.0019 | e4ac589 |
| 7 | models.py: WTA Hard specialist param tuning (depth 3->4) | 0.7590 | 0.7307 | 0.7449 | +0.0005 | cc811c5 |
| 8 | models.py: TemporalBlendModel for WTA (2016, weight=0.2) | 0.7590 | 0.7312 | 0.7451 | +0.0002 | 7931909 |
| 10 | elo.py: shrunk_rating() refactor + models.py: WTA temporal 2017/0.25 | 0.7590 | 0.7333 | 0.7461 | +0.0010 | 4115711 |
| 11 | models.py: WTA segment global_weight tuning + temporal weight 0.35 | 0.7590 | 0.7339 | 0.7465 | +0.0004 | ab7590c |
| 14 | models.py: ATP TemporalBlendSpec (2019, weight=0.2) | 0.7594 | 0.7339 | 0.7467 | +0.0002 | bd2fbbf |

---

## Rolled Back (failed) -- Loop 2 only

| Iter | ATP ROC-AUC | WTA ROC-AUC | Combined | Delta | Likely Cause |
|------|-------------|-------------|----------|-------|--------------|
| 1 (gate fail) | 0.7585 | -- | -- | -- | ATP training exceeded 5-min guard rail (314s) |
| 2 | 0.7568 | 0.7259 | 0.7413 | -0.0008 | ATP regression, WTA still weak |
| 6 | 0.7590 | 0.7298 | 0.7444 | 0.0000 | No improvement, tie not counted |
| 9 | 0.7590 | 0.7312 | 0.7451 | 0.0000 | No improvement, tie not counted |
| 12 | 0.7590 | 0.7339 | 0.7465 | 0.0000 | No improvement, tie not counted |
| 13 | 0.7590 | 0.7339 | 0.7465 | 0.0000 | No improvement, tie not counted |
| 15 | 0.7594 | 0.7339 | 0.7467 | 0.0000 | No improvement, tie not counted |
| 16 | 0.7594 | 0.6657 | 0.7126 | -0.0341 | WTA catastrophic regression (models.py WTA-specific change) |
| 17 | 0.7594 | 0.6692 | 0.7143 | -0.0324 | WTA catastrophic regression |
| 18 | 0.7594 | 0.6848 | 0.7221 | -0.0246 | WTA catastrophic regression |
| 19 | 0.7594 | 0.6717 | 0.7155 | -0.0312 | WTA catastrophic regression |
| 20 | 0.7594 | 0.6894 | 0.7244 | -0.0223 | WTA catastrophic regression |
| 21 | 0.7594 | 0.7339 | 0.7467 | 0.0000 | No improvement, tie not counted |
| 22 | 0.7594 | 0.6657 | 0.7126 | -0.0341 | WTA catastrophic regression |
| 23 | 0.7594 | 0.6657 | 0.7126 | -0.0341 | WTA catastrophic regression |

**Key observation:** ATP ROC-AUC has been FROZEN at 0.7594 for iterations 5-23 (19 consecutive iterations). Every change only affected WTA. The agent repeatedly tried to fix WTA via models.py and caused catastrophic regressions (0.66-0.69 range).

---

## Exhausted Strategies (DO NOT RETRY)

- **models.py hyperparameter tuning** -- 20+ iterations of XGBoost param sweeps, fully saturated. ATP stuck at 0.7594, WTA fragile.
- **Ensemble weight adjustments** -- WTA 65/35 blend found in iter 4, further tuning yields nothing.
- **Segment specialist count/weight changes** -- Tested 0-4 specialists per tour. ATP: 250+A specialists optimal. WTA: Hard+I specialists optimal. Adding more regresses.
- **TemporalBlendModel weight tuning** -- ATP 2019/0.2, WTA 2017/0.35. Tested multiple combinations. Diminishing returns.
- **WTA-specific feature exclusions** -- Season, streak, handedness features excluded from WTA. Height excluded. Further exclusion does not help.
- **Reliability feature bases** -- All 10 bases added (career/surface/season/tourney matches, activity windows, rest days). No more to add.
- **WTA fatigue features** -- match_density, minute_density, surface_switch_gap all added. Covered.
- **Per-tour feature prefix exclusions** -- ATP excludes entry_, WTA excludes season_/streak/hand_. Tested.

---

## Untried Strategies (HIGH PRIORITY)

### 1. Serve/Return ELO (elo.py) -- HIGHEST VALUE
ATP is 60-65% serve-dominated. Current ELO treats every match as pure win/loss. Adding serve_elo and return_elo tracks would capture the single most predictive dimension in men's tennis.

**Implementation target:** `elo.py` -- add `serve_elo`/`return_elo` fields to `PlayerState`, surface-specific variants. Compute from `w_bpFaced`, `w_bpSaved`, `w_SvGms` (loaded in features.py stats_from_row, never used for ELO). Features: `serve_elo_diff`, `return_elo_diff`, `serve_return_gap`.

### 2. Score-String Parsing (features.py) -- HIGH VALUE
The `score` column exists in every match row (stored in META_COLUMNS, carried through as feature). Never parsed. Contains set counts, tiebreak markers, retirement flags, game margins.

**Implementation target:** `features.py` -- add `parse_score()` function. Extract: sets_played, tiebreaks_count, was_retirement, straight_set_win, game_margin. Add rolling: `avg_sets_played_last_N`, `tiebreak_win_rate_last_N`, `straight_set_pct_last_N`. Filter retirements from rolling stats.

### 3. Best-of-5 Flag (features.py) -- MODERATE VALUE
`best_of` column exists and `best_of_5` feature is already computed in build_feature_frame(). But there are no interaction features: `best_of_5 * elo_diff`, `best_of_5 * win_rate_last_N`, historical best-of-5 performance tracking.

**Implementation target:** `features.py` -- track per-player best-of-5 win rate, match count. Grand Slam format fundamentally changes prediction dynamics (better player wins more often in 5 sets).

### 4. Country/Home-Court Features (features.py) -- MODERATE VALUE
`winner_ioc` and `loser_ioc` columns in raw data. Completely ignored. Tournament-to-country mapping derivable from tourney_id prefix.

### 5. Calibrated Probability Stacking (models.py) -- LOW-MODERATE VALUE
XGBoost poorly calibrated. Platt scaling or isotonic regression on top. Listed since iteration 0, never tried. Would require models.py changes but is architecturally distinct from param tuning.

### 6. Momentum ELO (elo.py) -- MODERATE VALUE
Separate ELO track with exponential decay half-life. Recent form matters more than 6-month-old form. Current rolling windows partially capture this, but a dedicated ELO track would be structurally cleaner.
