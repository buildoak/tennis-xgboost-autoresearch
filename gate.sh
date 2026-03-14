#!/bin/bash
# =============================================================================
# Verification Gate: Tennis XGBoost Auto-Research
# =============================================================================
#
# Runs the full pipeline for BOTH tours (ATP + WTA), averages ROC-AUC,
# and outputs a single scalar for the ratchet.
#
# Usage:   bash gate.sh
# Output:  COMBINED_ROC_AUC=0.XXXX  (stdout, single line)
# Exit:    0 on success, 1 on any failure
# Time:    < 5 minutes total (both tours)
#
# Individual tour scores are printed to stderr for diagnostics.
# The ONLY stdout output is the final COMBINED_ROC_AUC line.
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# --- Pre-flight checks ---

if [[ ! -d ".venv" ]]; then
    echo "ERROR: .venv not found. Run 'make install' first." >&2
    exit 1
fi

# Verify data.py has not been modified (immutable guard rail)
DATA_PY_STATUS=$(git diff --name-only -- src/tennis_predict/data.py 2>/dev/null || echo "")
if [[ -n "$DATA_PY_STATUS" ]]; then
    echo "ERROR: data.py has been modified. This file is IMMUTABLE." >&2
    echo "Revert changes to data.py before running the gate." >&2
    exit 1
fi

# Verify cli.py has not been modified (immutable guard rail)
CLI_PY_STATUS=$(git diff --name-only -- src/tennis_predict/cli.py 2>/dev/null || echo "")
if [[ -n "$CLI_PY_STATUS" ]]; then
    echo "ERROR: cli.py has been modified. This file is IMMUTABLE." >&2
    echo "Revert changes to cli.py before running the gate." >&2
    exit 1
fi

# --- Run tests first (fast gate) ---

echo "Running pytest..." >&2
if ! (. .venv/bin/activate && pytest -q 2>&1) >&2; then
    echo "ERROR: pytest failed. Fix tests before running the gate." >&2
    exit 1
fi
echo "Tests passed." >&2

# --- Run ATP pipeline ---

echo "Running ATP pipeline..." >&2
START_ATP=$(date +%s)

ATP_OUTPUT=$(. .venv/bin/activate && tennis-predict --tour atp run-pipeline 2>&1) || {
    echo "ERROR: ATP pipeline failed:" >&2
    echo "$ATP_OUTPUT" >&2
    exit 1
}

END_ATP=$(date +%s)
ATP_TIME=$((END_ATP - START_ATP))

ATP_ROC_LINE=$(echo "$ATP_OUTPUT" | grep "^ROC_AUC=" | tail -1)
if [[ -z "$ATP_ROC_LINE" ]]; then
    echo "ERROR: No ROC_AUC output from ATP pipeline" >&2
    echo "$ATP_OUTPUT" >&2
    exit 1
fi

ATP_ROC=$(echo "$ATP_ROC_LINE" | sed 's/ROC_AUC=//')
echo "ATP: ROC_AUC=$ATP_ROC (${ATP_TIME}s)" >&2

# Guard rail: training time < 5 min per tour
if [[ $ATP_TIME -gt 300 ]]; then
    echo "ERROR: ATP training exceeded 5-minute guard rail (${ATP_TIME}s)" >&2
    exit 1
fi

# --- Run WTA pipeline ---

echo "Running WTA pipeline..." >&2
START_WTA=$(date +%s)

WTA_OUTPUT=$(. .venv/bin/activate && tennis-predict --tour wta run-pipeline 2>&1) || {
    echo "ERROR: WTA pipeline failed:" >&2
    echo "$WTA_OUTPUT" >&2
    exit 1
}

END_WTA=$(date +%s)
WTA_TIME=$((END_WTA - START_WTA))

WTA_ROC_LINE=$(echo "$WTA_OUTPUT" | grep "^ROC_AUC=" | tail -1)
if [[ -z "$WTA_ROC_LINE" ]]; then
    echo "ERROR: No ROC_AUC output from WTA pipeline" >&2
    echo "$WTA_OUTPUT" >&2
    exit 1
fi

WTA_ROC=$(echo "$WTA_ROC_LINE" | sed 's/ROC_AUC=//')
echo "WTA: ROC_AUC=$WTA_ROC (${WTA_TIME}s)" >&2

# Guard rail: training time < 5 min per tour
if [[ $WTA_TIME -gt 300 ]]; then
    echo "ERROR: WTA training exceeded 5-minute guard rail (${WTA_TIME}s)" >&2
    exit 1
fi

# --- Guard rail: model size < 100MB per tour ---

for TOUR in atp wta; do
    MODEL_FILE="models/${TOUR}/xgboost/model.joblib"
    if [[ -f "$MODEL_FILE" ]]; then
        MODEL_SIZE=$(wc -c < "$MODEL_FILE" | tr -d ' ')
        MAX_SIZE=$((100 * 1024 * 1024))  # 100MB
        if [[ $MODEL_SIZE -gt $MAX_SIZE ]]; then
            echo "ERROR: ${TOUR} model exceeds 100MB guard rail ($(( MODEL_SIZE / 1024 / 1024 ))MB)" >&2
            exit 1
        fi
    fi
done

# --- Guard rail: feature count < 500 ---

for TOUR in atp wta; do
    PARQUET_FILE="data/processed/${TOUR}_features_strict.parquet"
    if [[ -f "$PARQUET_FILE" ]]; then
        NCOLS=$(. .venv/bin/activate && python -c "
import pandas as pd
from tennis_predict.config import META_COLUMNS
df = pd.read_parquet('${PARQUET_FILE}')
feature_cols = [c for c in df.columns if c not in set(META_COLUMNS)]
print(len(feature_cols))
" 2>/dev/null || echo "0")
        if [[ $NCOLS -gt 500 ]]; then
            echo "ERROR: ${TOUR} feature count ($NCOLS) exceeds 500 guard rail" >&2
            exit 1
        fi
        echo "${TOUR}: ${NCOLS} features" >&2
    fi
done

# --- Compute combined score ---

COMBINED=$(python3 -c "
atp = float('${ATP_ROC}')
wta = float('${WTA_ROC}')
combined = (atp + wta) / 2.0
print(f'{combined:.4f}')
")

TOTAL_TIME=$((ATP_TIME + WTA_TIME))
echo "Total time: ${TOTAL_TIME}s" >&2
echo "Combined: (${ATP_ROC} + ${WTA_ROC}) / 2 = ${COMBINED}" >&2

# --- Extract additional diagnostics ---

ATP_ACC=$(echo "$ATP_OUTPUT" | grep "accuracy:" | head -1 | awk '{print $2}' || echo "N/A")
WTA_ACC=$(echo "$WTA_OUTPUT" | grep "accuracy:" | head -1 | awk '{print $2}' || echo "N/A")
echo "Accuracy: ATP=${ATP_ACC}, WTA=${WTA_ACC}" >&2

# --- Output the single scalar (ONLY stdout output) ---

echo "COMBINED_ROC_AUC=${COMBINED}"
