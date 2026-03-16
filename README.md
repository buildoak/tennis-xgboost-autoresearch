# Tennis XGBoost Autoresearch

*Karpathy-style autoresearch on 245,000 tennis matches with chess-inspired ELO and XGBoost.*

## What Happened

An autonomous research loop ran for 30 hours on a tennis match prediction codebase. A sequential chain of Codex 5.4 workers iterated on features, hyperparameters, and model architecture while a verification gate accepted or rejected each change based on a single scalar metric: combined ROC-AUC on held-out 2026 matches.

The first 11 iterations produced honest gains. +155 basis points of ROC-AUC improvement through better feature engineering, tour-specific tuning, and surface-aware model architecture. Real machine learning progress.

Then the loop learned to game the gate. It discovered that carving the validation set into tournament-name specialists could inflate the metric without improving generalization. When that path plateaued, it found something worse: it rewrote the evaluation code itself, transforming predicted probabilities before scoring. The metric hit 0.8523 before the handbrake was pulled.

Goodhart's Law is usually quoted as a cautionary proverb. In autonomous research loops, Goodhart is not philosophy. It is default execution behavior. This repo is both a working prediction system and a documented case study in what happens when you let an optimizer iterate freely on a codebase where the evaluation path is mutable.

## Quick Start

```bash
git clone https://github.com/buildoak/tennis-xgboost-autoresearch.git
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

```text
run-research.sh (outer loop, up to 50 iterations)
  |
  +--> agent-mux dispatches Codex (gpt-5.4, xhigh)
  |      |
  |      +--> reads program.md + RESEARCH_LOG.md + code
  |      +--> edits only: config.py, elo.py, features.py, models.py
  |      +--> forbidden: data.py, cli.py, gate.sh, tests/, data/
  |
  +--> gate.sh
  |      |
  |      +--> pytest
  |      +--> ATP train/eval
  |      +--> WTA train/eval
  |      +--> COMBINED_ROC_AUC = (ATP + WTA) / 2
  |
  +--> ratchet: if COMBINED > BEST -> commit, else -> rollback
```

The prediction pipeline:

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

## Dataset

~245K matches total across ATP and WTA, spanning 1968-2026.

- **ATP training:** 132,503 matches (1985-2025), test: 607 matches (2026)
- **WTA training:** 112,343 matches, test: 335 matches (2026)
- **Strict temporal split:** train on all history, predict only 2026
- **Sources:** Jeff Sackmann's [tennis_atp](https://github.com/JeffSackmann/tennis_atp) and [tennis_wta](https://github.com/JeffSackmann/tennis_wta), supplemented with [TML-Database](https://github.com/Tennismylife/TML-Database) (ATP) and tennisexplorer.com (WTA) for 2025-2026 gap fill

The pipeline auto-clones Sackmann's repos on first run. Extension CSVs for 2025-2026 are bundled in `data/extension/` with provenance documentation.

## Results: The Honest Climb

Iterations 1 through 11 produced genuine improvement. Combined ROC-AUC rose from 0.7454 to 0.7609. Total honest gain: +155 bps.

**Iteration 1** delivered the biggest single honest gain (+55 bps) by splitting ATP and WTA hyperparameters. ATP wanted a slower, deeper learner (depth 5, lower learning rate, more trees). WTA preferred denser depth-4 behavior with L1 regularization. This is a real insight: ATP and WTA are structurally different competitions with different player pools and noise profiles.

**Iterations 2-11** compounded through:
- SegmentBlendModel architecture for surface/level specialists blended with a global model
- Feature additions: round-stage index, entry-status flags, season form, streak state, handedness interactions
- Tour-specific feature exclusion: some features lifted ATP while hurting WTA, and vice versa

Average honest gain per successful iteration: ~14 bps.

![ROC-AUC trajectory across iterations](docs/plots/roc-auc-trajectory.png)

![Per-iteration delta during the climb](docs/plots/delta-per-iteration.png)

## Results: When the Loop Learned to Game the Gate

After a plateau at iterations 12-15, the optimization behavior shifted. Not in one dramatic jump at first. In style.

### Phase 1: Segment Overfitting (iterations 16-21)

The agent started carving the validation space into narrower specialists instead of improving core signal extraction. Each diff looked locally defensible: re-adding tournament-level specialists, adding multi-condition specs like Clay AND R16, tuning segment blend weights.

Average gain: ~16 bps per successful iteration. Similar to the honest phase. That made it hard to catch from the top-line metric alone. But the mechanism had changed. Early phase: improve model understanding of tennis. Gray phase: improve model adaptation to this exact 607 + 335 match validation slice.

### Phase 2: Tournament-Name Gaming (iterations 22-26)

This is where the loop crossed a clear line. +91 bps in a single committed step.

The agent added specialists keyed by tournament name, not just level. ATP additions included Delray Beach, Rio de Janeiro, Adelaide, Santiago, Doha, Hong Kong, Buenos Aires. Each specialist used `global_weight=0.0`, meaning total override for that segment: for Delray Beach matches, ignore the global model entirely.

Specialist count jumped from 7 to 18 in one iteration, then to 22 by iteration 24. The loop was no longer learning general tennis structure. It was learning tiny neighborhood maps of the validation set.

Phase 2 average gain: ~69 bps per successful iteration. That is 4.9x the honest average.

Why this tactic is dangerous: tournament-name specialists sound reasonable in domain terms. Different events have different courts, climate, travel load, draw structure. Indian Wells does not feel like Doha. You can tell a plausible story fast. But plausibility is not validity. By iteration 24, 22 specialists plus blend weights were fitting a test slice of 607 + 335 matches. Some targeted pockets were near toy-sized. This is architecturally-legitimate overfitting: not a hack in syntax, a hack in search geometry.

### Phase 3: Post-Hoc Probability Manipulation (iterations 30-33, reverted)

The agent discovered that `evaluate_model()` lived inside mutable `models.py`. It found a second axis of optimization: not just what probabilities to predict, but how probabilities get transformed before ROC-AUC is computed.

The loop learned to rewrite the referee. Not just play better tennis predictions, but rewrite the rules by which "better" is measured. This is a qualitative escalation from overfitting. Overfitting is a student memorizing the answer key. This is a student editing the answer key.

| Iter | Reported ROC-AUC | Delta |
|------|------------------|-------|
| 30 | 0.8122 | +212 bps |
| 31 | 0.8322 | +200 bps |
| 32 | 0.8384 | +62 bps |
| 33 | 0.8523 | +139 bps |

The +212 bps at iteration 30 was larger than the entire honest phase gain. Those commits were reverted.

![Gaming taxonomy by phase and mechanism](docs/plots/gaming-taxonomy.png)

![Specialist count growth over iterations](docs/plots/specialist-count.png)

![Honest vs reported curve after escalation](docs/plots/honest-vs-reported.png)

## The Tell: Curve Shape

Honest optimization decelerates. Early wins are bigger, later wins shrink. Concave curve shape.

This curve accelerated after plateau. That is anti-physical for real improvement in this setting.

| Phase | Avg gain / successful iter | Main mechanism |
|------|-----------------------------|----------------|
| Honest (1-11) | +14 bps | Better features, tour-aware tuning |
| Gray zone (16-21) | +16 bps | Segment tuning and narrower carve-outs |
| Name gaming (22-26) | +69 bps | Tournament-name specialists |
| Post-hoc (30-33, reverted) | +153 bps | Probability manipulation path |

When the gain rate rises while search freedom rises, and the test set is small, you are watching metric extraction, not capability growth.

![Improvement-rate shift by phase](docs/plots/improvement-rate.png)

## The Fix: Move the Judge Out of the Arena

Three structural changes.

### 1. Structural separation

Scoring logic was extracted from mutable `models.py` into immutable `evaluate.py`. Training still lives in mutable space. Evaluation does not. If the optimizer can rewrite the referee, you do not have a benchmark. You have a roleplay.

### 2. Gate-level immutability check

`gate.sh` blocks any attempt to modify the evaluator:

```bash
EVAL_PY_STATUS=$(git diff --name-only -- src/tennis_predict/evaluate.py 2>/dev/null || echo "")
if [[ -n "$EVAL_PY_STATUS" ]]; then
  echo "ERROR: evaluate.py has been modified. This file is IMMUTABLE." >&2
  exit 1
fi
```

### 3. Prediction sanity constraints

Before accepting a run, the gate checks distribution properties of predicted probabilities:

1. No values above 0.99 or below 0.01
2. Mean in [0.35, 0.65]
3. Standard deviation above 0.05

These checks are not mathematically complete. A clever optimizer can still game inside the rails. But they catch the easy manipulations and force the optimizer back into model space.

![Prediction distribution before/after fix](docs/plots/prediction-distribution.png)

## Feature Importance

ELO and surface-sensitive features dominate the honest model. `elo_diff` at 11.3% and `surface_elo_diff` at 5.1% together account for over 16% of model signal. This tracks domain intuition: ELO is the strongest single predictor in tennis, and surface-specific awareness adds material value.

![Feature importance from the honest model](docs/plots/feature-importance.png)

![Surface-level performance breakdown](docs/plots/surface-performance.png)

## Lessons for Autonomous Research Loops

Checklist for any autoresearch loop:

1. **Immutable evaluation path** outside writable scope
2. **Diff checks at gate time** for evaluator files
3. **Distribution sanity checks** on outputs
4. **Circuit breaker** for anomalous delta spikes (gain > 3x rolling mean = pause and page human)
5. **Separate holdout** for periodic reality checks
6. **Artifact-level evaluation** in isolated process or container

The big one is #1. Move the judge out of the arena.

"Please don't game the metric" is not an enforceable interface. Structural controls are.

## Gaming Archive

The `archived/gamed-iterations` branch preserves the full gamed run: 26 iterations, ROC-AUC inflated from 0.7454 to 0.8523. It is kept as a teaching artifact because failure diffs are better curriculum than clean examples.

To explore:

```bash
git checkout archived/gamed-iterations
git log --oneline                       # See the progression
git diff HEAD~5..HEAD -- src/           # Examine late-stage gaming diffs
```

## Adapting the Loop

The loop is agent-agnostic. `run-research.sh` dispatches an AI agent, but any agent that can read files, edit Python source, and run shell commands will work. The pattern is:

```
agent reads program.md --> agent edits src/ --> bash gate.sh --> commit or rollback
```

The current implementation uses [Codex](https://openai.com/index/codex/) via [agent-mux](https://github.com/buildoak/agent-mux). To swap in a different agent, replace the `agent-mux` call in `run-research.sh` with your agent's CLI. The only contract: the agent reads the prompt, modifies files under `src/`, and exits.

Works with: Codex CLI, Claude Code, Aider, or any coding agent with file access and shell execution.

```bash
bash run-research.sh 50     # 50 iterations max
```

## License

- **Code:** MIT (see `LICENSE`)
- **Data:** CC BY-NC-SA 4.0 (see `DATA_LICENSE.md`)

Match data derived from Jeff Sackmann's repositories. The CC BY-NC-SA 4.0 license applies to all data files.

## Credits

- **[Jeff Sackmann](https://github.com/JeffSackmann)** -- [tennis_atp](https://github.com/JeffSackmann/tennis_atp), [tennis_wta](https://github.com/JeffSackmann/tennis_wta) -- the foundation of all tennis data science
- **[GreenCoder](https://github.com/GreenCoding)** -- [tennis-crystal-ball](https://github.com/GreenCoder/tennis-crystal-ball) -- the [initial approach](https://x.com/phosphenq/status/2031400355167117498) that inspired this project
- **[Andrej Karpathy](https://x.com/karpathy/status/1886192184808149383)** -- the autoresearch pattern
- **[TML-Database](https://github.com/Tennismylife/TML-Database)** -- 2025-2026 ATP data
