# tennis-xgboost-autoresearch

ATP/WTA tennis match prediction using custom ELO features and XGBoost, designed for automated research iteration.

## Quick Start

```bash
make install          # Create venv + install
make train-wta        # Sync WTA data, build features, train XGBoost
make train-atp        # Same for ATP
make test             # Run unit tests
```

## Architecture

- **Separate models** for ATP and WTA — trained independently, separate output folders
- **XGBoost only** — clean, single model type
- **Strict temporal ordering** — all features use pre-match data only, no leakage
- **ELO engine** — overall + per-surface ratings with Bayesian shrinkage

## Project Structure

```
src/tennis_predict/
  cli.py        # CLI with --tour atp|wta
  config.py     # Constants, paths, tour definitions
  data.py       # Sackmann repo sync + CSV loading (ATP + WTA)
  elo.py        # ELO engine: overall, surface, shrinkage
  features.py   # Feature engineering (tour-agnostic)
  models.py     # XGBoost training + evaluation + reporting
```

## Commands

```bash
tennis-predict --tour wta run-pipeline          # Full pipeline
tennis-predict --tour atp run-pipeline          # Full pipeline for ATP
tennis-predict --tour wta sync-data --refresh   # Pull latest data
tennis-predict --tour wta build-features        # Build feature parquet
tennis-predict --tour wta train                 # Train from existing parquet
```

## Validation

- **Holdout:** Australian Open 2024
- **Cutoff:** 2023-12-31
- **Metric:** ROC-AUC (primary), accuracy (secondary)

## Auto-Research

See `program.md` for the auto-research specification. The loop:

1. Read `program.md` for search space and constraints
2. Modify mutable files (elo.py, features.py, models.py, config.py)
3. Run `bash gate.sh {tour}` — outputs `ROC_AUC=0.XXXX`
4. Commit on improvement, rollback on degradation
5. Log to `RESEARCH_LOG.md`

```bash
bash gate.sh wta      # Single scalar output
bash gate.sh atp
```
