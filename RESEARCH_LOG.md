# Research Log

Append-only log of auto-research iterations. Each entry records what changed, why, and whether it improved the metric.

---

## Iteration 0 -- BASELINE
- **Phase:** Setup
- **Change:** Initial baseline established with date-split evaluation (train <=2025, test 2026), round-ordinal ordering fix, validation CSVs, 2025-2026 data pipeline
- **Hypothesis:** Establish honest baseline with strict temporal integrity for the auto-research ratchet
- **Files modified:** all (initial build)
- **ATP ROC-AUC:** 0.7472
- **WTA ROC-AUC:** 0.7282
- **Combined ROC-AUC:** 0.7377
- **ATP Accuracy:** 0.6870
- **WTA Accuracy:** 0.6657
- **Brier (avg):** 0.2089
- **Training time:** ~180s
- **Committed:** yes (8b00a9f)
- **Notes:** K=32, n_estimators=500, max_depth=4, lr=0.05. ELO diff is top feature (14.6% ATP, 12.1% WTA). WTA 90.5% accuracy bug caught and fixed (match_num ordering reversal in 2025+ data). See docs/baseline-methodology.html for full write-up.
