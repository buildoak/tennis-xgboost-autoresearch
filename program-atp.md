# program-atp.md -- ATP-Only Tennis Match Prediction Auto-Research

## MANDATORY CONSTRAINTS

1. **models.py is FROZEN.** Hyperparameters, ensemble weights, and segment specialists are EXHAUSTED after 20+ iterations of tuning. Any iteration that only touches models.py will be rolled back. You MUST modify elo.py or features.py.
2. **Read COMBAT_LOG.md first.** It contains everything that was tried across 3 loops and 40+ iterations. Repeating a failed strategy wastes an iteration.
3. **ATP ROC-AUC baseline: 0.7594.** You must beat this. Target: 0.77+.
4. **One change per iteration.** Isolate variables. If you add serve ELO AND score parsing in the same iteration and it regresses, you learn nothing.

## Objective

Maximize `ATP_ROC_AUC` on a 2026 date-split validation set. Higher is better. Single scalar. That is the only number that matters.

**Current best:** ATP ROC-AUC = 0.7594 (frozen for 19 consecutive iterations)
**Baseline:** 0.7472 (initial build)
**Target:** 0.77+. Stretch: 0.79+. Theoretical ceiling ~0.80-0.82 (intrinsic match variance).

## Evaluation

```bash
bash gate-atp.sh
# Outputs: ATP_ROC_AUC=0.XXXX
# Runs ATP pipeline only, extracts ROC-AUC, enforces all guard rails
# Deterministic: XGBoost random_state=42, tree_method="hist"
# Must complete in < 5 minutes
```

## What You Can Change

| File | Arena | Hard Constraints |
|------|-------|-----------------|
| `src/tennis_predict/config.py` | K-factors, windows, priors, constants | Keep `META_COLUMNS`, `TARGET_COLUMN`, `TOURS`, `RepoPaths` |
| `src/tennis_predict/elo.py` | Rating system -- algorithms, K-logic, state tracking, new rating approaches (Glicko, TrueSkill, etc.) | Keep function signatures: `elo_expected()`, `updated_elo()`, `apply_match_result()`. `PlayerState` stays a dataclass |
| `src/tennis_predict/features.py` | Features -- add, remove, transform, combine. This is where most wins live | Keep `build_feature_frame()` signature. Keep player A/B orientation. Keep strict temporal ordering (pre-match snapshot, post-match update) |
| `pyproject.toml` | Dependencies only | Do not change package name, Python version, or build system |

## What You Cannot Change

`data.py`, `cli.py`, `evaluate.py`, `gate-atp.sh`, `run-research-atp.sh`, `COMBAT_LOG.md`, `data/raw/**`, `data/validation/**`, `tests/**`. These are structural. Touching them invalidates everything.

**Why `evaluate.py` is immutable:** It contains all scoring/metric computation (`evaluate_model`, `extract_feature_importances`, metric calculations). Previously this logic lived in `models.py` (mutable), which allowed agents to inject post-hoc probability adjustments into the evaluation path to game validation scores. Extracting evaluation into an immutable file closes that attack vector. `gate-atp.sh` enforces immutability via git diff check and also runs prediction sanity checks (probability range, mean, std) to catch gaming attempts in the model's predict path.

## The System You Are Improving

Tennis match prediction via XGBoost with ELO-based features. ATP model only. ~132K ATP training matches spanning 1985-2025.

**Validation split:** ATP matches after 2025-12-31 (~607 test matches). Configured in `config.py` via `CUTOFF_DATES_BY_TOUR`.

**Current architecture:**
- ELO engine: K=48, surface-specific K (Hard=32, Clay=28, Grass=36), tournament-level K, recency-weighted K, Bayesian surface shrinkage (prior=20 matches)
- Features (~230 after one-hot): ELO diffs, surface ELO, career stats, rolling windows (10/25/50/100), surface form, recent activity, rank momentum, H2H, age/height/seed diffs, categoricals (surface, tourney_level, round), reliability features, tournament venue history
- Model: XGBoost 900 trees, depth=5, lr=0.03, subsample=0.85. Segment specialists for tourney_level 250 and A. Temporal blend (2019, weight=0.2).

**Read the source files.** Understand what is there before changing anything. Profile what is weak. Form your own hypotheses. Implement what you believe will improve ROC-AUC.

## CRITICAL: Plateau Diagnosis

ATP ROC-AUC has been FROZEN at 0.7594 for 19+ consecutive iterations. **The current feature set is saturated within the models.py configuration space.** The next tier of improvement requires NEW SIGNAL in elo.py and features.py.

Do not waste iterations on: ensemble weight tuning, segment specialist adjustments, XGBoost hyperparameter sweeps, blend ratio changes, per-tour feature exclusion tweaks, reliability feature bases, temporal blend weight tuning. These are all exhausted.

## Research Directives (Priority Order)

These are not suggestions. These are the highest-value directions based on 40+ iterations of evidence. Implement them in elo.py and features.py.

### Directive 1: Serve/Return ELO (elo.py) -- HIGHEST PRIORITY

ATP is 60-65% serve-dominated. The current ELO treats every match as pure win/loss. A separate ELO track for serve and return performance captures the single most predictive dimension in men's tennis.

Implementation sketch:
- Add `serve_elo` and `return_elo` fields to `PlayerState` (start at ELO_START)
- Add surface-specific variants: `surface_serve_elo`, `surface_return_elo` (dicts like `surface_elo`)
- Compute hold rate from service game data already extracted in `stats_from_row()`:
  - `service_points_won_rate` is already computed from `w_1stWon`, `w_2ndWon`, `w_svpt`
  - `break_save_rate` is already computed from `w_bpSaved`, `w_bpFaced`
  - Use `service_points_won_rate` as the "score" for serve ELO updates
- Update serve ELO after each match: `serve_elo_new = serve_elo + K * (hold_rate - expected_hold_rate)`
- Where `expected_hold_rate` is derived from serve_elo vs opponent return_elo
- Features to add in `player_snapshot()`: `serve_elo`, `return_elo`, `serve_elo_shrunk`, `return_elo_shrunk`
- Diff features: `serve_elo_diff`, `return_elo_diff`, `serve_return_gap` (player's serve_elo minus their return_elo)

Why: big servers dominate grass, clay grinders dominate clay. Serve-specific ELO captures this structural dimension beyond what surface ELO alone knows. This is genuinely new signal that does not exist in any current feature.

### Directive 2: Score-String Feature Engineering (features.py)

The `score` column is loaded in every match row but never parsed. It contains set scores, tiebreak results, and retirement markers. This is FREE high-quality signal.

Implementation sketch:
- Add `parse_score(score_str)` that extracts:
  - Number of sets played (2 or 3 for best-of-3, 3-5 for best-of-5)
  - Tiebreaks count (indicated by parenthetical scores like "7-6(4)")
  - Retirement flag ("RET", "W/O", "DEF" in score string)
  - Game margin (total games won minus total games lost)
  - Straight-set win flag (won in minimum sets)
- Add to `MatchStats`: `sets_played`, `tiebreaks_won`, `was_retirement`, `game_margin`
- Add rolling window features: `avg_sets_played_last_N`, `tiebreak_win_rate_last_N`, `game_margin_avg_last_N`, `straight_set_win_pct_last_N`
- Filter retirements from rolling stats to avoid contaminating form signals

Why: a player who consistently wins in straight sets has fundamentally different predictive signal than one who barely scrapes through. Match closeness history is a direct form indicator.

### Directive 3: Best-of-5 Performance Tracking (features.py)

The `best_of_5` feature already exists as a binary flag. But there are no historical performance features specific to match format.

Implementation sketch:
- Track per-player: `best_of_5_matches`, `best_of_5_wins`, `best_of_5_win_rate`
- Track: `best_of_3_win_rate` for comparison
- Feature: `bo5_vs_bo3_win_rate_gap` (some players systematically outperform in longer formats)
- Rolling: `best_of_5_win_rate_last_N` where N is smaller (5-10, since Grand Slams are sparse)

Why: Grand Slam format fundamentally changes prediction dynamics. The better player wins more often over 5 sets (variance reduction). Players like Djokovic historically outperform in 5-setters. This is a known tennis domain effect that the model has no access to.

## Previous Research Directions (lower priority)

**Rating system:** Glicko-2 (rating deviation as uncertainty), margin-of-victory adjustments, ELO volatility tracking, temporal decay toward mean for inactive players, momentum-weighted K.

**Features:** H2H on specific surfaces, tournament venue affinity (Nadal at Roland Garros), fatigue (days since last match, matches in 7 days), win/loss streaks, age-surface interactions, draw difficulty.

**Model (DO NOT TOUCH models.py):** Listed for context only. LightGBM comparison, feature selection, per-surface specialized models, calibrated probability stacking.

**Data engineering:** Indoor/outdoor proxy, country/home-court features.

## Dead Ends -- Do Not Retry

| Approach | Why |
|----------|-----|
| Post-match ELO as feature | Temporal leakage. CRITICAL -- inflates by 5-10% |
| match_num for ordering | Convention changed in 2025. Fixed in data.py |
| Height features on ATP | Already included, marginal signal |
| ELO_START tuning (1400-1600) | Cancels out in diffs. No impact |
| MLP / RandomForest / DecisionTree | XGBoost dominates. Tested |
| Removing one-hot categoricals | Surface/tourney_level/round matter |
| models.py hyperparameter sweeps | 20+ iterations, fully saturated at 0.7594 |
| Segment specialist tuning | 250 + A specialists optimal, more regresses |
| Ensemble blend weight changes | ATP single model, no ensemble to tune |
| Temporal blend weight changes | 2019/0.2 is stable, further tuning no-ops |

## Guard Rails

- Training time < 5 min
- Model size < 100MB
- Feature count < 500 after one-hot
- `pytest` must pass
- No test rows in training, no training rows in test
- Memory < 8GB during pipeline

## Combat Log

Read `COMBAT_LOG.md` before every iteration. It contains the full history of what was tried across all loops, what worked, what failed, and what is exhausted. Learn from it. Do not repeat failures. Build on successes.

Your changes will be evaluated by `gate-atp.sh`. If ATP ROC-AUC improves over 0.7594, your change is committed. If not, it is rolled back. Make every iteration count.
