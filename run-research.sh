#!/bin/bash
# Auto-research loop skeleton (Karpathy-style).
# Iterates up to MAX_ITERS times, running gate.sh after each change.
# Commits on improvement, rolls back on degradation.
#
# This is a DRAFT. The actual iteration logic (what to change between runs)
# should be driven by an LLM agent that reads program.md and RESEARCH_LOG.md.
#
# Usage: bash run-research.sh [atp|wta]

set -euo pipefail

TOUR=${1:-wta}
MAX_ITERS=${2:-50}
CONSECUTIVE_FAILURES=0
CIRCUIT_BREAKER=10

echo "=== Auto-Research Loop ==="
echo "Tour: $TOUR"
echo "Max iterations: $MAX_ITERS"
echo ""

# Get baseline
echo "--- Establishing baseline ---"
BASELINE=$(bash gate.sh "$TOUR")
BASELINE_VALUE=$(echo "$BASELINE" | sed 's/ROC_AUC=//')
echo "Baseline: $BASELINE"
BEST=$BASELINE_VALUE

for i in $(seq 1 "$MAX_ITERS"); do
    echo ""
    echo "--- Iteration $i / $MAX_ITERS ---"

    # TODO: Insert LLM-driven modification step here.
    # The agent should:
    # 1. Read program.md for search space and constraints
    # 2. Read RESEARCH_LOG.md for what's been tried
    # 3. Propose a change to mutable files
    # 4. Apply the change
    echo "PLACEHOLDER: No automated changes yet. Wire up an LLM agent here."
    echo "Skipping remaining iterations."
    break

    # Run gate
    RESULT=$(bash gate.sh "$TOUR" 2>&1) || {
        echo "Gate FAILED: $RESULT"
        git checkout -- src/  # Roll back
        CONSECUTIVE_FAILURES=$((CONSECUTIVE_FAILURES + 1))
        if [[ $CONSECUTIVE_FAILURES -ge $CIRCUIT_BREAKER ]]; then
            echo "CIRCUIT BREAKER: $CIRCUIT_BREAKER consecutive failures. Stopping."
            break
        fi
        continue
    }

    CURRENT=$(echo "$RESULT" | sed 's/ROC_AUC=//')

    # Compare (using bc for float comparison)
    IMPROVED=$(echo "$CURRENT > $BEST" | bc -l)
    if [[ "$IMPROVED" == "1" ]]; then
        echo "IMPROVEMENT: $BEST -> $CURRENT"
        BEST=$CURRENT
        CONSECUTIVE_FAILURES=0

        # Log and commit
        echo "[$i] $TOUR ROC_AUC: $BEST (improved from $BASELINE_VALUE)" >> RESEARCH_LOG.md
        git add -A
        git commit -m "auto-research: $TOUR ROC_AUC $BEST (iter $i)"
    else
        echo "No improvement: $CURRENT <= $BEST"
        git checkout -- src/  # Roll back
        CONSECUTIVE_FAILURES=$((CONSECUTIVE_FAILURES + 1))
        if [[ $CONSECUTIVE_FAILURES -ge $CIRCUIT_BREAKER ]]; then
            echo "CIRCUIT BREAKER: $CIRCUIT_BREAKER consecutive failures. Stopping."
            break
        fi
    fi
done

echo ""
echo "=== Done ==="
echo "Best ROC_AUC: $BEST (baseline was $BASELINE_VALUE)"
