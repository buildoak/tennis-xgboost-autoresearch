# Auto-Research Program: Tennis Match Prediction

Karpathy-style auto-research specification for iterative improvement of tennis match prediction models.

## Objective

Maximize ROC-AUC on held-out tournament prediction using strict temporal split.

- **Holdout:** Australian Open 2024
- **Cutoff:** 2023-12-31 (all training data before this date)
- **Metric:** ROC-AUC (primary), accuracy (secondary)
- **Tours:** ATP and WTA trained independently

## Baseline

Established by initial training run. See `models/{tour}/xgboost/metrics.json` for exact values.

## File Mutability

### Mutable (auto-research can modify)
- `src/tennis_predict/elo.py` — ELO engine parameters, shrinkage formula
- `src/tennis_predict/features.py` — feature engineering, new features, window sizes
- `src/tennis_predict/models.py` — XGBoost hyperparameters, preprocessor
- `src/tennis_predict/config.py` — K-factor, rolling windows, prior matches

### Immutable (never modify during auto-research)
- `src/tennis_predict/data.py` — temporal integrity is sacred
- `gate.sh` — verification gate must not be gamed
- Raw data files — no data fabrication
- Test split definition — holdout is fixed

## Search Space

### ELO Parameters
- K-factor: 16 to 64 (current: 32)
- Surface K-factor: could differ from overall K
- Shrinkage prior (SURFACE_PRIOR_MATCHES): 5 to 50 (current: 20)
- ELO start rating: 1400 to 1600 (current: 1500)

### Rolling Window Sizes
- ROLLING_WINDOWS: subsets of (5, 10, 15, 25, 50, 75, 100, 150)
- SURFACE_FORM_WINDOWS: subsets of (5, 10, 15, 25, 50)
- RECENT_ACTIVITY_WINDOWS_DAYS: subsets of (7, 14, 21, 30, 60)
- RANK_MOMENTUM_WINDOWS_DAYS: subsets of (14, 28, 56, 91, 182)

### New Features (not yet implemented)
- Head-to-head surface record (h2h on current surface)
- Tournament level interactions (Grand Slam vs 250 performance)
- Rest days between matches within a tournament
- Recent performance at specific venue/tournament
- Opponent quality weighting in rolling stats
- Age-surface interaction (veteran clay advantage)
- Handedness matchup features

### XGBoost Hyperparameters
- n_estimators: 100 to 1000 (current: 500)
- max_depth: 3 to 8 (current: 4)
- learning_rate: 0.01 to 0.3 (current: 0.05)
- subsample: 0.6 to 1.0 (current: 0.85)
- colsample_bytree: 0.5 to 1.0 (current: 0.8)
- reg_lambda: 0.1 to 10.0 (current: 1.0)
- min_child_weight: 1 to 20 (current: 5)

## Known Dead Ends

Do NOT try these — they have been explored and confirmed harmful:
- **Post-match ELO in features** — causes temporal leakage, inflates metrics artificially
- **Merged ATP/WTA model** — gender differences in match dynamics add noise
- **Features using future data** — any feature computed from data after the match date
- **Leaky ELO mode** — removed entirely, confirmed inferior to strict
- **Multiple model types** — MLP/RF/DT added complexity without meaningful improvement over XGBoost

## Gate Protocol

```bash
bash gate.sh {tour}
# Outputs: ROC_AUC=0.XXXX
```

### Ratchet Rule
- Commit only on improvement (new ROC_AUC > current best)
- Never degrade — roll back any change that doesn't improve

### Circuit Breaker
- Alert after 10 consecutive non-improvements
- Review search strategy and consider:
  - Changing search direction
  - Increasing perturbation magnitude
  - Trying a completely different feature family

## Budget

- 50 iterations per research loop
- Each iteration: modify mutable files, run gate, commit or rollback
- Log every attempt in RESEARCH_LOG.md (outcome, what changed, metric delta)

## Research Log Format

Each entry in RESEARCH_LOG.md should follow:

```
## Iteration N — [IMPROVED|NO_CHANGE|DEGRADED]
- **Change:** Brief description of what was modified
- **Hypothesis:** Why this change should help
- **ROC_AUC:** 0.XXXX (delta: +/-0.XXXX from baseline)
- **Accuracy:** 0.XXXX
- **Committed:** yes/no
```
