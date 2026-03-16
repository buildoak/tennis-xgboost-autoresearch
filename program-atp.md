# program-atp.md -- ATP-Only Tennis Match Prediction Auto-Research

## MANDATORY CONSTRAINTS

1. **models.py is FROZEN.** Hyperparameters, ensemble weights, and segment specialists are EXHAUSTED after 20+ iterations of tuning. Any iteration that only touches models.py will be rolled back. You MUST modify elo.py or features.py.
2. **Read COMBAT_LOG.md first.** It contains everything that was tried across 3 loops and 40+ iterations. Repeating a failed strategy wastes an iteration.
3. **ATP ROC-AUC baseline: 0.7594.** You must beat this. Target: 0.77+.
4. **One change per iteration.** Isolate variables. If you add serve ELO AND score parsing in the same iteration and it regresses, you learn nothing.

## Objective

Maximize `ATP_ROC_AUC` on a 2026 date-split validation set. Higher is better. Single scalar. That is the only number that matters.

**Current best:** ATP ROC-AUC = 0.7592 (after serve ELO + score parsing + best-of-5 features)
**Baseline:** 0.7530 (ATP-only loop start)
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

**EXPLORE THE DATA.** The raw CSV columns contain untapped signal. Run `head -1` on a match CSV and read every column. `winner_ioc`, `loser_ioc`, `score`, `minutes`, `w_ace`, `w_df`, `w_svpt`, `w_1stIn`, `w_1stWon`, `w_2ndWon`, `w_SvGms`, `w_bpSaved`, `w_bpFaced` — and their loser equivalents — are all loaded but many are underutilized. Do not limit yourself to the directives below. If you see signal in the data, use it.

### Directive 1: Serve/Return ELO -- COMPLETED (iter 1, +0.0026)
Implemented. Serve/return ELO with surface-specific variants and Bayesian shrinkage. Do not reimplement.

### Directive 2: Score-String Parsing -- COMPLETED (iter 4, +0.0004)
Implemented. Sets played, tiebreaks, game margin, retirement detection, straight-set win rate. Do not reimplement.

### Directive 3: Best-of-5 Performance -- COMPLETED (iter 5, +0.0032)
Implemented. Format-specific win rates with Bayesian shrinkage. Do not reimplement.

### Directive 4: Nationality Features (features.py) -- HIGH PRIORITY

`winner_ioc` and `loser_ioc` columns exist in every match row — 3-letter IOC country codes. They are completely unused by the feature pipeline. This is FREE signal.

Implementation sketch:
- Add `same_nationality` flag: `player_a_ioc == player_b_ioc` (same-country matchups may have different dynamics)
- Add per-player rolling win rate vs each nationality bucket (top-10 most common IOC codes, rest grouped as "OTHER")
- Add per-player rolling win rate vs same-nationality opponents
- Surface the raw IOC diff as a categorical or hash feature

Why: nationality correlates with playing style (ESP → clay baseline, USA/AUS → serve-heavy), travel/timezone effects, and crowd dynamics. The data is already there — just wire it through.

### Directive 5: Home-Court Advantage (features.py + config.py) -- HIGH PRIORITY

Tournament country is NOT in the CSVs but can be derived. Build a static lookup dict mapping `tourney_name → country_ioc` in `config.py`. ~200 modern ATP tournaments — names are unambiguous (e.g., "Roland Garros" → "FRA", "Wimbledon" → "GBR", "Australian Open" → "AUS", "Indian Wells" → "USA", "Rome" → "ITA").

Implementation sketch:
- Create `TOURNEY_COUNTRY: dict[str, str]` in `config.py` mapping tournament names to IOC codes
- Cover all tournament names that appear in the last 10 years of data (run `df['tourney_name'].unique()`)
- Feature: `is_home_court = (player_ioc == tourney_country)` boolean
- Feature: rolling `home_court_win_rate` and `away_win_rate` per player
- Feature: `home_court_diff` (player A home advantage minus player B)
- Use `.get(tourney_name, None)` — unknown tournaments get NaN, which XGBoost handles natively

Why: home-court advantage is one of the strongest effects in sports prediction. ATP players from the host country get crowd support, familiar conditions, no jet lag. This signal exists nowhere in the current model.

### Directive 6: Retirement/Injury Proxy Features (features.py)

The pipeline already parses retirements from score strings (iter 4 added `was_retirement` to `MatchStats`). But this is never surfaced as a pre-match player feature. A player who retired in their last match is a fundamentally different prediction target.

Implementation sketch:
- Add rolling features: `retirement_count_last_N`, `matches_since_last_retirement`
- Add: `opponent_retirement_rate_last_N` (some players push opponents to retire)
- Use retirement as a weight modifier for form features (recent retirement → discount recent form)

Why: injury-prone players have higher upset variance. This captures a structural risk factor currently invisible to the model.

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
| Score closeness rolling features | Tested by 2 independent agents, -0.003 regression |
| Hold-rate-based serve ELO | Strictly worse than service-point-based, -0.002 |
| Momentum/decayed ELO | Tested by 2 agents, -0.0014 to -0.002 regression |
| Rating-form interaction features | -0.0045 regression |
| Best-of interaction features | -0.0034 regression |
| Serve/return probability transforms | ELO win-prob features, -0.001 regression |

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
