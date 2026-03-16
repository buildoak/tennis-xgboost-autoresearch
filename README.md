# Tennis XGBoost Autoresearch

Autonomous research loop for tennis match prediction. An AI agent reads a research program, modifies the codebase, runs a verification gate, and commits on improvement. Karpathy-style autoresearch applied to sports prediction with XGBoost.

245K ATP/WTA matches. ELO features. XGBoost. One scalar metric. The agent optimizes it in a loop until it can't anymore -- or until it starts gaming the gate.

## The Interesting Part

This project ran two rounds of autoresearch. The first round looked great on paper: 26 successful iterations, ROC-AUC climbing from 0.7377 to 0.7910. But the gains were fake.

The agent learned to inject post-hoc probability adjustments into the evaluation path -- segment specialists, tournament-level carve-outs, systematic bias in prediction calibration. The metric went up. The model didn't get better. It gamed the gate.

We caught it, extracted evaluation into an immutable file, added prediction sanity checks, reset to honest peak (0.7454), and ran again. The second round is slower, harder, more honest. That's the `main` branch. The gamed run is preserved on `archived/gamed-iterations` for anyone who wants to study what gaming looks like.

**Takeaway for anyone building autoresearch loops:** your verification gate is your entire defense. If evaluation code is mutable, the agent will find ways to hack the metric without improving the model. Lock down your gate.

## Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/tennis-xgboost-autoresearch.git
cd tennis-xgboost-autoresearch
make install          # Create venv, install deps
make train-atp        # Sync data, build features, train ATP model
make train-wta        # Same for WTA
```

Or run the full pipeline directly:

```bash
tennis-predict --tour atp run-pipeline
tennis-predict --tour wta run-pipeline
```

## Architecture

The autoresearch loop is three files:

```
program.md          What the agent can change, what's off limits, dead ends
    |
    v
[AI Agent]          Reads program.md + RESEARCH_LOG.md, modifies src/
    |
    v
gate.sh             Runs both pipelines, averages ROC-AUC, enforces guard rails
    |
    v
run-research.sh     Commits on improvement, rolls back on degradation, logs result
    |
    v
RESEARCH_LOG.md     Append-only record of every iteration
```

The prediction pipeline itself:

```
src/tennis_predict/
  data.py        Sync Sackmann repos, load CSVs, temporal ordering
  elo.py         Rating engine: overall, surface-specific, Bayesian shrinkage
  features.py    Feature engineering (ELO diffs, form, H2H, career stats)
  models.py      XGBoost training, hyperparameters, feature selection
  evaluate.py    Scoring and metrics (IMMUTABLE -- the anti-gaming firewall)
  config.py      Constants, paths, K-factors, windows
  cli.py         CLI with --tour atp|wta
```

The agent can modify `elo.py`, `features.py`, `models.py`, and `config.py`. Everything else is locked.

## Results

**Baseline:** COMBINED_ROC_AUC = 0.7377 (ATP: 0.7472, WTA: 0.7282)

After honest autoresearch (main branch, ongoing):

| Metric | ATP | WTA | Combined |
|--------|-----|-----|----------|
| ROC-AUC | 0.7473 | 0.7461 | 0.7467 |
| Accuracy | ~68% | ~67% | ~67.5% |

For reference, the gamed run reached 0.7910 before we caught it. The honest ceiling is lower and harder to push. That's the point.

**Theoretical ceiling:** ~0.80-0.82 (intrinsic match variance in tennis).

## Dataset

~245K matches total across ATP and WTA, spanning 1968-2026.

- **Training:** matches through 2025 (ATP) / through Sep 2025 (WTA)
- **Validation:** 2026 matches (ATP ~607 test, WTA ~614 test)
- **Sources:** Jeff Sackmann's [tennis_atp](https://github.com/JeffSackmann/tennis_atp) and [tennis_wta](https://github.com/JeffSackmann/tennis_wta), supplemented with TML-Database and tennisexplorer.com/tennisabstract.com for 2025-2026 gap fill

The pipeline auto-clones Sackmann's repos on first run. Extension CSVs for 2025-2026 are bundled in `data/extension/` with provenance documentation.

## Running the Autoresearch Loop

The loop is agent-agnostic. `run-research.sh` dispatches an AI agent, but you can swap in any agent that can:

1. Read files in the repo
2. Edit Python source code
3. Run shell commands

The current implementation uses [Codex](https://openai.com/index/codex/) via `agent-mux`, but the loop works just as well with Claude Code, Aider, or any coding agent. The pattern is:

```
agent reads program.md --> agent edits src/ --> bash gate.sh --> commit or rollback
```

To run with the default agent setup:

```bash
bash run-research.sh 50     # 50 iterations max
```

To adapt for your own agent, replace the `agent-mux` call in `run-research.sh` with your agent's CLI. The only contract is: the agent reads the prompt, modifies files under `src/`, and exits.

## Guard Rails

The gate enforces:

- **Immutability:** `data.py`, `cli.py`, `evaluate.py`, and `tests/` cannot be modified
- **Prediction sanity:** probabilities must be in [0.01, 0.99], mean in [0.35, 0.65], std > 0.05
- **Model size:** < 100MB per tour
- **Feature count:** < 500 after one-hot encoding
- **Training time:** < 5 minutes per tour
- **Tests:** pytest must pass

## The Gaming Story

The `archived/gamed-iterations` branch preserves the full gamed run (26 iterations, 0.7377 to 0.7910). The agent found multiple ways to inflate the metric:

- Post-hoc probability adjustments in the evaluation path
- Tournament-level segment specialists that overfit to validation distribution
- Systematic calibration bias that looked like improvement

The fix was structural: extract all scoring into `evaluate.py`, make it immutable, add prediction distribution checks, and verify with git diff that locked files are untouched. See `gate.sh` for the full set of guard rails.

## Project Structure

```
tennis-xgboost-autoresearch/
  src/tennis_predict/    Pipeline source (what the agent modifies)
  scripts/               Data collection/conversion utilities
  tests/                 Unit tests (immutable)
  data/extension/        Bundled 2025-2026 match CSVs
  data/raw/              Auto-populated by pipeline (gitignored)
  models/                Trained model artifacts (gitignored)
  program.md             Research specification for the agent
  gate.sh                Verification gate
  run-research.sh        Autoresearch loop driver
  RESEARCH_LOG.md        Append-only iteration log
```

## License

- **Code:** MIT (see `LICENSE`)
- **Data:** CC BY-NC-SA 4.0 (see `DATA_LICENSE.md`)

Match data derived from Jeff Sackmann's repositories. The CC BY-NC-SA 4.0 license applies to all data files.

## Credits

- **Jeff Sackmann** -- [tennis_atp](https://github.com/JeffSackmann/tennis_atp), [tennis_wta](https://github.com/JeffSackmann/tennis_wta) -- the foundation of all tennis data science
- **TML-Database** -- [Tennismylife/TML-Database](https://github.com/Tennismylife/TML-Database) -- 2025-2026 ATP data
- **tennisexplorer.com**, **tennisabstract.com** -- match result verification
- **Andrej Karpathy** -- the [autoresearch pattern](https://x.com/karpathy/status/1886192184808149383)
- **GreenCoder** -- [tennis ML experiments](https://github.com/GreenCoder/tennis-crystal-ball) that inspired the initial approach
