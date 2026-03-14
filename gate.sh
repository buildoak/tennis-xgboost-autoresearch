#!/bin/bash
# Verification gate: runs the full pipeline and outputs a single scalar (ROC-AUC).
# Usage: bash gate.sh [atp|wta]
# Exit code: 0 on success, 1 on failure.

set -euo pipefail

TOUR=${1:-wta}

if [[ ! -d ".venv" ]]; then
    echo "ERROR: .venv not found. Run 'make install' first." >&2
    exit 1
fi

# Activate venv and run pipeline, capture last line
OUTPUT=$(. .venv/bin/activate && tennis-predict --tour "$TOUR" run-pipeline 2>&1)
ROC_LINE=$(echo "$OUTPUT" | grep "^ROC_AUC=" | tail -1)

if [[ -z "$ROC_LINE" ]]; then
    echo "ERROR: No ROC_AUC output found" >&2
    echo "$OUTPUT" >&2
    exit 1
fi

echo "$ROC_LINE"
