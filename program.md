# Auto-Research Program: Tennis XGBoost Prediction Pipeline

50-iteration structured search to maximize ROC-AUC on tennis match prediction.

---

## 1. Objective

Maximize the average ROC-AUC across ATP and WTA tours on a strict 2026 date-split validation set.

- **Primary metric:** `(ATP_ROC_AUC + WTA_ROC_AUC) / 2` -- a single scalar
- **Secondary metrics:** accuracy (per tour), Brier score (calibration quality)
- **Direction:** higher is better
- **Ratchet:** never commit a change that degrades the combined ROC-AUC below baseline

### Baselines (2026-03-14, commit HEAD)

| Tour | Accuracy | ROC-AUC | Brier | Log Loss | Test Rows |
|------|----------|---------|-------|----------|-----------|
| ATP  | 0.6870   | 0.7472  | 0.2052 | 0.5948  | 607 (17 tournaments) |
| WTA  | 0.6657   | 0.7282  | 0.2126 | 0.6118  | 335 (7 tournaments) |
| **Combined** | **0.6764** | **0.7377** | **0.2089** | **0.6033** | 942 |

### Split Definition

- **Cutoff:** `2025-12-31` -- all training data on or before this date
- **Test mode:** `date` -- all matches after cutoff
- **Data source:** Sackmann repos + scraped validation CSVs (Indian Wells 2026, etc.)
- **Tours:** ATP and WTA trained independently, scores averaged for the gate

### Target

Realistic target: combined ROC-AUC of 0.76+ (roughly +2.2 points). Stretch: 0.78+.

Tennis prediction has a theoretical ceiling around 0.80-0.82 ROC-AUC because of intrinsic match variance (injuries, motivation, conditions). Marginal gains compound.

---

## 2. Search Space -- 50 Iterations in 5 Phases

Each phase attacks a different dimension of the problem. Phases are sequential -- later phases build on the best findings from earlier ones.

### Phase A: ELO System Tuning (iterations 1-10)

The ELO system is the backbone of prediction. K-factor, surface priors, and rating dynamics have outsized impact. This phase explores the rating engine in isolation.

| Iter | Change | Hypothesis | Mutable Files |
|------|--------|------------|---------------|
| 1 | K-factor = 24 | Lower K smooths ratings, may reduce noise for well-established players | `config.py` |
| 2 | K-factor = 20 | Further reduction -- test whether prediction improves monotonically with lower K | `config.py` |
| 3 | K-factor = 40 | Higher K makes ratings more reactive -- may help capture recent form better | `config.py` |
| 4 | K-factor = 48 | Extreme reactivity -- test ceiling on K sensitivity | `config.py` |
| 5 | SURFACE_PRIOR_MATCHES = 10 | Less Bayesian shrinkage -- trust surface-specific performance earlier | `config.py` |
| 6 | SURFACE_PRIOR_MATCHES = 40 | More shrinkage -- reduce noise for players with few surface matches | `config.py` |
| 7 | Time-varying K: `K = base_K * (1 + 0.5 * recency_factor)` where recency_factor decays from 1.0 (most recent year) to 0.0 (10+ years ago) | Newer matches should update ratings more aggressively than old matches | `elo.py`, `features.py` (pass match_date context) |
| 8 | Surface-specific K: Hard=32, Clay=28, Grass=36, Indoor=32 | Different surfaces may have different volatility. Grass has fewer events so higher K compensates for sparse data | `elo.py`, `config.py` |
| 9 | K modulated by tournament level: GS=40, M1000=32, 500=28, 250=24 | Grand Slam matches are higher signal (best-of-5 in ATP, peak motivation) -- should carry more weight | `elo.py`, `features.py` (pass tourney_level) |
| 10 | Margin-of-victory ELO adjustment: K * (1 + 0.1 * sets_won_margin) | Blowout wins (3-0 in sets) should move ratings more than tight wins (3-2). Captures dominance vs lucky wins | `elo.py`, `features.py` (parse score for set counts) |

**Phase A success criterion:** Find optimal K-factor/surface prior combination. Commit the best and carry forward.

### Phase B: Feature Engineering (iterations 11-20)

New features that capture tennis-specific patterns not yet in the model. Each iteration adds one feature family (not multiple -- isolate the signal).

| Iter | Feature | Hypothesis | Mutable Files |
|------|---------|------------|---------------|
| 11 | H2H surface-specific record: wins/losses between these two players on the current surface | General H2H already exists but surface-specific H2H captures clay-specialist dominance patterns | `features.py` |
| 12 | Tournament affinity: player's historical win rate at this specific tournament (by tourney_name) | Some players thrive at specific venues (Nadal at Roland Garros, Djokovic at AO). Venue-specific edges are real | `features.py` |
| 13 | Fatigue / scheduling: days since last match within the tournament (0 = back-to-back), total matches in last 7 days | Fatigue is a real factor, especially in later rounds. Players with a bye or walkover have rest advantage | `features.py` |
| 14 | Win/loss streak: current consecutive wins and losses entering the match | Momentum and confidence are real in tennis. Hot streaks and cold streaks have predictive power beyond ELO | `features.py` |
| 15 | Age-surface interaction: `age * is_clay`, `age * is_grass`, etc. | Older players tend to perform better on clay (less physical demand) and worse on grass (requires explosive movement). Peak age differs by surface | `features.py` |
| 16 | Ranking trajectory: rank change over 7 days, 14 days (shorter windows than current 28/91) | Current rank momentum uses 28-day and 91-day windows. Shorter windows capture sharper form changes | `config.py`, `features.py` |
| 17 | Opponent quality in recent form: weighted win rate where wins against top-50 count more | Current rolling stats treat all opponents equally. Beating #5 and beating #200 shouldn't count the same | `features.py` |
| 18 | Set-level performance proxy: historical average sets dropped per match | Players who consistently win in straight sets vs. players who grind through 3-setters have different profiles | `features.py` (parse scores) |
| 19 | Retirement/walkover filter: flag matches where opponent retired, exclude from rolling stats or down-weight | Retirement wins inflate win rates artificially. Cleaning this noise from rolling stats may improve signal | `features.py` |
| 20 | Draw difficulty: average ELO of opponents faced so far in this tournament | A player who beat 3 top-20 players to reach QF is in better form than one who beat 3 qualifiers | `features.py` |

**Phase B success criterion:** Identify 3-5 features that individually improve ROC-AUC. Stack them.

### Phase C: Model Architecture & Hyperparameters (iterations 21-30)

With the best ELO config and features from Phases A-B locked in, tune the model itself.

| Iter | Change | Hypothesis | Mutable Files |
|------|--------|------------|---------------|
| 21 | Hyperparameter sweep: depth=3, lr=0.03, n_estimators=800 | Shallower trees with more of them and slower learning rate -- standard regularization move | `models.py` |
| 22 | Hyperparameter sweep: depth=6, lr=0.05, n_estimators=500, subsample=0.7 | Deeper trees capture interactions but need more regularization via subsampling | `models.py` |
| 23 | Hyperparameter sweep: depth=5, lr=0.02, n_estimators=1000, min_child_weight=10 | Very slow learning with many trees -- tests whether current 500 trees is under-fitting | `models.py` |
| 24 | reg_lambda=3.0, reg_alpha=0.1 | Add L1 regularization alongside existing L2. May help prune noisy features automatically | `models.py` |
| 25 | Feature selection: drop features with importance < 0.001 (bottom 30%) | Removing noise features reduces overfitting. XGBoost feature importance identifies dead weight | `models.py` (add selection step to pipeline) |
| 26 | LightGBM comparison: swap XGBClassifier for LGBMClassifier with equivalent params | LightGBM handles categorical features natively and may find different splits. Same pipeline, different engine | `models.py`, `pyproject.toml` (add lightgbm dep) |
| 27 | Calibration: add CalibratedClassifierCV(method='isotonic') as wrapper | XGBoost probabilities may be miscalibrated. Isotonic regression on a calibration fold can improve Brier/AUC | `models.py` |
| 28 | Calibration: Platt scaling (method='sigmoid') | Simpler calibration -- logistic regression on top of XGBoost scores. Less prone to overfitting than isotonic | `models.py` |
| 29 | Class weight balancing: scale_pos_weight based on label distribution | If the oriented label is imbalanced (player_a wins more/less than 50%), balancing may help | `models.py` |
| 30 | colsample_bylevel=0.7 + colsample_bynode=0.8 | More aggressive feature subsampling at each tree level and node -- forces diverse feature usage | `models.py` |

**Phase C success criterion:** Find the hyperparameter configuration that best complements Phases A-B features.

### Phase D: Advanced Features & Signals (iterations 31-40)

Higher-complexity features that require structural changes. Only attempt if Phases A-C have shown the model can absorb more signal.

| Iter | Feature | Hypothesis | Mutable Files |
|------|---------|------------|---------------|
| 31 | Indoor/outdoor proxy: map known tournaments to indoor/outdoor + surface combo | Indoor hard ≠ outdoor hard. Wind, altitude, court speed vary. Some players specialize in indoor conditions | `features.py`, `config.py` (add venue mapping) |
| 32 | Best-of-3 vs best-of-5 feature: binary flag for Grand Slams (ATP only) | Best-of-5 favors higher-ranked players (more sets = less variance). This structural difference matters | `features.py` |
| 33 | Handedness matchup: lefty-vs-righty, lefty-vs-lefty features | Left-handed players have a statistical advantage in tennis. The matchup matters | `features.py` (use Sackmann hand column) |
| 34 | Ranking trajectory: fit linear slope to last 6 ranking snapshots, use slope as feature | Rising stars (negative rank change = improving) vs declining veterans captured as a continuous signal | `features.py` |
| 35 | Cross-surface transfer: performance_on_other_surfaces weighted average | A player who dominates on hard but is untested on clay may still be strong. Cross-surface signal as prior | `features.py` |
| 36 | Career phase features: years_on_tour, matches_per_year_career_average | Rookies, peak players, and veterans have different profiles. Career arc features capture this | `features.py` |
| 37 | ELO volatility: standard deviation of ELO changes over last 25 matches | High-volatility players are less predictable. This captures consistency vs streakiness | `features.py`, `elo.py` |
| 38 | Serve dominance composite: (ace_rate - df_rate) * first_serve_win_rate | A single composite that captures serve quality better than individual stats | `features.py` |
| 39 | Return pressure composite: break_conversion_rate * return_points_won_rate | Analogous composite for return game quality | `features.py` |
| 40 | Temporal ELO decay: reduce ELO toward 1500 by 0.5% per inactive month | Players who haven't played in months should have their ELO partially regressed to the mean | `elo.py` |

**Phase D success criterion:** Add 2-3 high-value advanced features. If a feature hurts, revert and move on.

### Phase E: Refinement & Ensembling (iterations 41-50)

Combine the best findings from all prior phases. This is the compounding phase.

| Iter | Change | Hypothesis | Mutable Files |
|------|--------|------------|---------------|
| 41 | Stack all winning features from Phases A-D into a single configuration | Verify that improvements compound (they should if features are orthogonal) | all mutable |
| 42 | Ablation study: remove each Phase B/D feature one at a time, measure ROC-AUC drop | Identify which features are truly load-bearing vs. riding on others' coattails | `features.py` |
| 43 | Final hyperparameter polish: Bayesian-inspired sweep around Phase C winner | Narrow the search around the best hyperparams found. Fine-tuning after feature changes | `models.py` |
| 44 | Per-surface model: train separate XGBoost models for hard/clay/grass, blend predictions | Surface-specific models may capture patterns a unified model misses | `models.py` |
| 45 | Per-round model: separate models for early rounds (R128-R32) vs late rounds (QF+) | Early rounds have more upsets from unknowns; late rounds are more predictable. Different dynamics | `models.py` |
| 46 | Ensemble: average predictions from top 3 model configurations | Simple averaging of diverse models is the most robust ensemble method | `models.py` |
| 47 | Stacking: train a logistic regression meta-learner on base model predictions | Meta-learner can learn which base model is stronger in which contexts | `models.py` |
| 48 | Tour-specific tuning: separate hyperparameters for ATP and WTA | ATP and WTA have different dynamics (sample size, best-of-5, player depth). Separate tuning may help | `models.py`, `config.py` |
| 49 | Final calibration on the best ensemble/stack | Ensure probabilities are well-calibrated after all modifications | `models.py` |
| 50 | Cleanup: remove dead features, simplify code, document final architecture | Ship-ready. The winning configuration should be clean and reproducible | all mutable |

**Phase E success criterion:** The final combined ROC-AUC exceeds the Phase A-D rolling best.

---

## 3. Mutable vs Immutable Files

### Mutable (agents can modify)

| File | What can change | Constraints |
|------|-----------------|-------------|
| `src/tennis_predict/config.py` | K-factor, ELO_START, rolling windows, surface priors, new constants | Do not remove `META_COLUMNS`, `TARGET_COLUMN`, `TOURS`, or `RepoPaths` class |
| `src/tennis_predict/elo.py` | ELO update formula, K-factor logic, new rating algorithms (Glicko, etc.), `PlayerState` fields | Must maintain `elo_expected()`, `updated_elo()`, `apply_match_result()` function signatures. `PlayerState` must remain a dataclass |
| `src/tennis_predict/features.py` | Add/remove features, change window sizes, modify `player_snapshot()`, add new snapshot functions | Must maintain `build_feature_frame()` signature (matches, config, rankings) -> DataFrame. Must keep oriented player A/B pattern. Must keep strict temporal ordering (pre-match snapshot, post-match update) |
| `src/tennis_predict/models.py` | XGBoost hyperparameters, preprocessor configuration, add LightGBM/ensemble, add calibration, feature selection | Must maintain `train_and_report()` signature. Must maintain `evaluate_model()` returning dict with `roc_auc`, `accuracy`, `brier_score`, `log_loss` keys. Must output `ROC_AUC=X.XXXX` on final line via cli.py |
| `pyproject.toml` | Add dependencies (lightgbm, etc.) | Do not change package name, Python version, or build system |

### Immutable (agents must NEVER modify)

| File | Why |
|------|-----|
| `src/tennis_predict/data.py` | Temporal integrity is sacred. The match ordering, date parsing, round-ordinal sorting, and deduplication logic prevent data leakage. Any change here risks silent leakage that inflates metrics artificially |
| `src/tennis_predict/cli.py` | The CLI is the stable interface between gate.sh and the pipeline. Changing argument parsing or output format breaks the gate |
| `gate.sh` | The verification gate must not be gamed. If the agent can modify the gate, improvements are meaningless |
| `run-research.sh` | The loop controller is not a research variable |
| `RESEARCH_LOG.md` | Append-only by the loop controller, not by agents |
| `data/raw/**` | Raw Sackmann data must not be fabricated or modified |
| `data/validation/**` | Validation CSVs are ground truth |
| `tests/**` | Test suite is a safety net, not a research variable |

---

## 4. Gate Script

The gate runs both tours, averages their ROC-AUC, and outputs a single scalar.

### Specification

```
Input:  (none -- gate.sh takes no arguments)
Output: COMBINED_ROC_AUC=0.XXXX (single line on stdout)
Exit:   0 on success, 1 on any failure
Time:   Must complete in < 5 minutes total (both tours)
```

### What the gate does

1. Activate `.venv`
2. Run `tennis-predict --tour atp run-pipeline` -- capture `ROC_AUC=X.XXXX`
3. Run `tennis-predict --tour wta run-pipeline` -- capture `ROC_AUC=X.XXXX`
4. Average the two ROC-AUC values
5. Print `COMBINED_ROC_AUC=X.XXXX`
6. Print individual scores to stderr for diagnostics

### Temporal integrity check

The gate relies on `data.py` (immutable) to enforce temporal ordering. Additionally, the gate should verify:
- Training set contains zero rows with `match_date > cutoff_date`
- Test set contains zero rows with `match_date <= cutoff_date`
- These checks are embedded in `split_frame()` in models.py

### Determinism

XGBoost with `random_state=42` and `tree_method="hist"` is deterministic on the same hardware. No stochastic variation between runs. The gate returns the same number for the same code.

---

## 5. Known Dead Ends

Do NOT attempt any of these. They have been explored and confirmed harmful or dangerous.

| Dead End | Why It Fails | Risk Level |
|----------|-------------|------------|
| **Post-match ELO in features** | Temporal leakage -- using updated ELO as a feature for the match that caused the update. Inflates metrics by 5-10% but is pure cheating | CRITICAL |
| **match_num as ordering key** | Sackmann's match_num convention flipped in 2025 (finals = 1 instead of highest). Using match_num for chronological sort causes leakage. Fixed in data.py via round ordinals | CRITICAL |
| **Height features on WTA** | ~40% missing data in WTA height column. Imputation adds noise that hurts more than the feature helps. ATP height is denser and usable | MEDIUM |
| **Merged ATP/WTA model** | Gender differences in match dynamics (best-of-3 vs best-of-5, power profiles, tour structure) add noise. Separate models are strictly better | MEDIUM |
| **Multiple model types (MLP, RF, DT)** | Tested in earlier phase. XGBoost dominates. MLP was close but not worth the complexity. Random Forest and Decision Tree were strictly worse | LOW |
| **Features using future data** | Any feature computed from data after the match date. Includes future ELO, future rankings, future head-to-head. The temporal ordering in features.py prevents this structurally | CRITICAL |
| **Leaky ELO mode** | An earlier version had a "leaky" mode that used post-match ELO. Removed entirely. Do not reintroduce | CRITICAL |
| **ELO_START tuning** | Tried 1400, 1450, 1550, 1600. No meaningful impact -- all players start at the same value so it cancels out in diffs. Leave at 1500 | LOW |
| **Removing one-hot encoding of categoricals** | Surface, tourney_level, round as one-hot are important features. Removing them degrades accuracy | MEDIUM |

---

## 6. Guard Rails

Hard constraints that every iteration must satisfy. If any guard rail is violated, the iteration is automatically rejected regardless of ROC-AUC improvement.

| Guard Rail | Limit | Why |
|------------|-------|-----|
| **Training time** | < 5 minutes per tour (10 min total) | Keeps iteration velocity high. If training takes 10+ min, the 50-iteration budget becomes 8+ hours |
| **Model size** | < 100MB per tour (joblib dump) | Prevents tree explosion. A 1000-tree depth-8 model can hit 500MB |
| **Feature count** | < 500 columns after one-hot encoding | Prevents feature explosion from combinatorial feature engineering. Currently ~230 |
| **Temporal ordering** | Zero test-set rows in training, zero training rows in test | Verified by split_frame() assertions. Any violation is immediate reject |
| **Data integrity** | data.py checksum unchanged | Agents must not touch data.py. The gate can verify this via git diff |
| **Dependencies** | Only add packages available on PyPI with wheels for macOS arm64 | No custom C extensions, no packages that require compilation from source |
| **Memory** | < 8GB RAM during pipeline run | Prevents OOM from feature explosion or massive ensemble stacking |
| **Test suite** | `pytest` must pass | Existing tests catch regressions in feature engineering and ELO logic |

---

## 7. Research Log Format

Each iteration appends one entry to `RESEARCH_LOG.md`. The format must be machine-parseable for the agent to learn from history.

### Entry format

```markdown
## Iteration N -- [IMPROVED|NO_CHANGE|DEGRADED]
- **Phase:** A/B/C/D/E
- **Change:** One-sentence description of what was modified
- **Hypothesis:** Why this change should help (one sentence)
- **Files modified:** comma-separated list
- **ATP ROC-AUC:** 0.XXXX (delta: +/-0.XXXX)
- **WTA ROC-AUC:** 0.XXXX (delta: +/-0.XXXX)
- **Combined ROC-AUC:** 0.XXXX (delta: +/-0.XXXX from best)
- **ATP Accuracy:** 0.XXXX
- **WTA Accuracy:** 0.XXXX
- **Brier (avg):** 0.XXXX
- **Training time:** XXs
- **Committed:** yes/no (sha if yes)
- **Notes:** Any observations about why it worked or didn't
```

### Mode collapse detection

The orchestrator should watch for these patterns and escalate:

1. **Repeated mutation:** Same parameter tweaked 3+ times consecutively with diminishing returns. Signal: move to next phase.
2. **Stuck at plateau:** 5+ consecutive NO_CHANGE results. Signal: try a qualitatively different approach or skip to next phase.
3. **Oscillation:** Iteration N improves, N+1 reverts, N+2 re-applies N's change. Signal: the improvement from N was noise.
4. **Feature bloat:** Feature count approaching 500 with no ROC-AUC improvement. Signal: prune before adding more.
5. **Overfitting signal:** Training accuracy >85% but test accuracy stagnant or declining. Signal: add regularization, not features.

### After completion

At iteration 50 (or early termination), append a summary section:

```markdown
## Summary
- **Starting combined ROC-AUC:** 0.7377
- **Final combined ROC-AUC:** 0.XXXX
- **Total improvement:** +0.XXXX
- **Iterations that improved:** N/50
- **Top 3 changes by impact:**
  1. [description] (+0.XXXX)
  2. [description] (+0.XXXX)
  3. [description] (+0.XXXX)
- **Dead ends discovered:** [list]
```

---

## 8. Execution Protocol

### Per-iteration agent instructions

The Codex agent receives:
1. This `program.md` (full)
2. Current `RESEARCH_LOG.md` (full -- so it sees what was tried)
3. The current iteration number and phase
4. The specific iteration's planned change from the table above

The agent must:
1. Read the relevant mutable source files
2. Implement the change described in the iteration table
3. Ensure `pytest` passes after modification
4. NOT modify any immutable files
5. Commit atomically with message: `auto-research iter N: [description]`

### Adaptation rules

The iteration table is a plan, not a contract. The agent (or orchestrator) may:
- **Skip** an iteration if the research log shows a similar approach already failed
- **Substitute** a different change within the same phase if a prior iteration suggests a better direction
- **Carry forward** the best configuration from a phase even if later iterations in that phase regress
- **Merge** two small changes into one iteration if they are clearly orthogonal (e.g., K-factor + surface prior)

The agent must NOT:
- Jump ahead to a later phase before completing or explicitly skipping the current phase
- Re-try a dead end from Section 5
- Modify immutable files for any reason
- Remove features that are currently contributing (importance > 0.01)

---

## 9. Expected Trajectory

Based on similar auto-research campaigns on prediction models:

| Phase | Expected Improvement | Confidence | Rationale |
|-------|---------------------|------------|-----------|
| A (ELO tuning) | +0.005 to +0.015 | High | K-factor optimization is almost always productive. Current K=32 is a default, not tuned |
| B (Features) | +0.005 to +0.020 | Medium-High | H2H, fatigue, and streaks have proven predictive in tennis literature. Some will be noise |
| C (Hyperparams) | +0.003 to +0.010 | Medium | Diminishing returns from hyperparameter tuning, but depth/lr/n_estimators have room |
| D (Advanced) | +0.002 to +0.010 | Medium-Low | Higher complexity, higher risk of overfitting. 2-3 out of 10 will stick |
| E (Ensemble) | +0.005 to +0.015 | Medium | Ensembling typically adds 1-3% on top of best single model |
| **Total** | **+0.020 to +0.060** | -- | Combined ROC-AUC target: 0.757 to 0.797 |

The 50-iteration budget is calibrated to cover meaningful exploration without diminishing returns. Karpathy's experience (700 iterations, 20 keepers = ~3% keep rate) suggests we should expect 5-10 keepers from 50 iterations.
