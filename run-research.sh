#!/bin/bash
# =============================================================================
# Auto-Research Loop: Tennis XGBoost Prediction Pipeline
# =============================================================================
#
# Karpathy-style auto-research loop. Dispatches a Codex agent for each
# iteration, runs gate.sh to verify, commits on improvement, rolls back on
# degradation.
#
# Usage: bash run-research.sh
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MAX_ITERS=${1:-50}
CONSECUTIVE_FAILURES=0
CIRCUIT_BREAKER=10

# --- Agent dispatch configuration ---
AGENT_MUX="${AGENT_MUX:-/Users/otonashi/.bun/bin/agent-mux}"
ENGINE="codex"
MODEL="gpt-5.4-xhigh"
EFFORT="xhigh"
SANDBOX="workspace-write"

echo "=== Auto-Research Loop ==="
echo "Max iterations: $MAX_ITERS"
echo "Engine: $ENGINE / $MODEL / $EFFORT"
echo "Repo: $SCRIPT_DIR"
echo ""

# --- Establish baseline ---
echo "--- Establishing baseline ---"
BASELINE=$(bash gate.sh)
BASELINE_VALUE=$(echo "$BASELINE" | grep "COMBINED_ROC_AUC=" | sed 's/COMBINED_ROC_AUC=//')
echo "Baseline: COMBINED_ROC_AUC=$BASELINE_VALUE"
BEST=$BASELINE_VALUE

# --- Read program and log once (they change between iterations) ---

for i in $(seq 1 "$MAX_ITERS"); do
    echo ""
    echo "=========================================="
    echo "--- Iteration $i / $MAX_ITERS ---"
    echo "=========================================="

    # Snapshot current state for rollback
    SNAPSHOT_SHA=$(git rev-parse HEAD)

    # Read current program and research log for the agent prompt
    PROGRAM=$(cat program.md)
    RESEARCH_LOG=$(cat RESEARCH_LOG.md)

    # Determine which phase and iteration plan entry applies
    # Phase A: 1-10, Phase B: 11-20, Phase C: 21-30, Phase D: 31-40, Phase E: 41-50
    if   [[ $i -le 10 ]]; then PHASE="A (ELO System Tuning)"
    elif [[ $i -le 20 ]]; then PHASE="B (Feature Engineering)"
    elif [[ $i -le 30 ]]; then PHASE="C (Model Architecture & Hyperparameters)"
    elif [[ $i -le 40 ]]; then PHASE="D (Advanced Features & Signals)"
    else                       PHASE="E (Refinement & Ensembling)"
    fi

    # --- Construct agent prompt ---
    AGENT_PROMPT=$(cat <<PROMPT_EOF
You are a tennis prediction ML researcher running iteration $i of a 50-iteration auto-research campaign.

## Current Phase: $PHASE

## Current Best: COMBINED_ROC_AUC=$BEST (baseline was $BASELINE_VALUE)

## Your Task

1. Read the program.md section for iteration $i to understand what change to make
2. Read the RESEARCH_LOG.md to see what has been tried and what worked
3. Read the relevant mutable source files (see program.md Section 3 for which files you can modify)
4. Implement the change described for iteration $i (or adapt based on research log learnings)
5. Run \`pytest\` to verify tests pass after your modification
6. Do NOT modify any immutable files (data.py, cli.py, gate.sh, run-research.sh, RESEARCH_LOG.md, data/raw/**, data/validation/**, tests/**)

## Key Constraints
- The gate measures COMBINED_ROC_AUC = (ATP_ROC_AUC + WTA_ROC_AUC) / 2
- Training time must be < 5 minutes per tour
- Feature count must be < 500
- Model size must be < 100MB per tour
- XGBoost random_state must remain 42
- All features must use pre-match data only (temporal integrity)

## Program (full)

$PROGRAM

## Research Log (full)

$RESEARCH_LOG
PROMPT_EOF
    )

    echo "Dispatching Codex agent for iteration $i (Phase: $PHASE)..."

    # --- Dispatch via agent-mux ---
    AGENT_OUTPUT=$("$AGENT_MUX" \
        --engine "$ENGINE" \
        --model "$MODEL" \
        --effort "$EFFORT" \
        --sandbox "$SANDBOX" \
        --cwd "$SCRIPT_DIR" \
        "$AGENT_PROMPT" 2>&1) || {
        echo "AGENT DISPATCH FAILED for iteration $i"
        echo "$AGENT_OUTPUT" | tail -20
        CONSECUTIVE_FAILURES=$((CONSECUTIVE_FAILURES + 1))
        if [[ $CONSECUTIVE_FAILURES -ge $CIRCUIT_BREAKER ]]; then
            echo "CIRCUIT BREAKER: $CIRCUIT_BREAKER consecutive failures. Stopping."
            break
        fi
        continue
    }

    echo "Agent completed. Running gate..."

    # --- Run gate ---
    GATE_OUTPUT=$(bash gate.sh 2>&1) || {
        echo "GATE FAILED after iteration $i"
        echo "$GATE_OUTPUT" | tail -10
        # Roll back all mutable files
        git checkout -- src/ pyproject.toml
        CONSECUTIVE_FAILURES=$((CONSECUTIVE_FAILURES + 1))

        # Log failure
        echo "" >> RESEARCH_LOG.md
        echo "## Iteration $i -- GATE_FAILED" >> RESEARCH_LOG.md
        echo "- **Phase:** $PHASE" >> RESEARCH_LOG.md
        echo "- **Change:** (see agent output)" >> RESEARCH_LOG.md
        echo "- **Gate output:** ${GATE_OUTPUT:0:200}" >> RESEARCH_LOG.md
        echo "- **Committed:** no (rolled back to $SNAPSHOT_SHA)" >> RESEARCH_LOG.md

        if [[ $CONSECUTIVE_FAILURES -ge $CIRCUIT_BREAKER ]]; then
            echo "CIRCUIT BREAKER: $CIRCUIT_BREAKER consecutive failures. Stopping."
            break
        fi
        continue
    }

    # --- Extract combined ROC-AUC ---
    CURRENT=$(echo "$GATE_OUTPUT" | grep "COMBINED_ROC_AUC=" | sed 's/COMBINED_ROC_AUC=//')

    if [[ -z "$CURRENT" ]]; then
        echo "ERROR: Could not extract COMBINED_ROC_AUC from gate output"
        git checkout -- src/ pyproject.toml
        CONSECUTIVE_FAILURES=$((CONSECUTIVE_FAILURES + 1))
        continue
    fi

    # --- Compare (using python for float comparison) ---
    IMPROVED=$(python3 -c "print(1 if float('$CURRENT') > float('$BEST') else 0)")

    if [[ "$IMPROVED" == "1" ]]; then
        DELTA=$(python3 -c "print(f'+{float(\"$CURRENT\") - float(\"$BEST\"):.4f}')")
        echo "IMPROVEMENT: $BEST -> $CURRENT ($DELTA)"
        PREV_BEST=$BEST
        BEST=$CURRENT
        CONSECUTIVE_FAILURES=0

        # Extract per-tour metrics from gate stderr (captured in GATE_OUTPUT)
        ATP_ROC=$(echo "$GATE_OUTPUT" | grep "ATP: ROC_AUC=" | sed 's/.*ROC_AUC=//' | sed 's/ .*//')
        WTA_ROC=$(echo "$GATE_OUTPUT" | grep "WTA: ROC_AUC=" | sed 's/.*ROC_AUC=//' | sed 's/ .*//')
        ATP_ACC=$(echo "$GATE_OUTPUT" | grep "Accuracy:" | sed 's/.*ATP=//' | sed 's/,.*//')
        WTA_ACC=$(echo "$GATE_OUTPUT" | grep "Accuracy:" | sed 's/.*WTA=//' | sed 's/ .*//')

        # Commit
        git add src/ pyproject.toml
        git commit -m "$(cat <<EOF
auto-research iter $i: COMBINED_ROC_AUC=$BEST ($DELTA)

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>
EOF
        )"
        COMMIT_SHA=$(git rev-parse --short HEAD)

        # Append to research log
        cat >> RESEARCH_LOG.md <<LOG_EOF

## Iteration $i -- IMPROVED
- **Phase:** $PHASE
- **ATP ROC-AUC:** ${ATP_ROC:-N/A} (delta from baseline)
- **WTA ROC-AUC:** ${WTA_ROC:-N/A} (delta from baseline)
- **Combined ROC-AUC:** $BEST (delta: $DELTA from previous best $PREV_BEST)
- **ATP Accuracy:** ${ATP_ACC:-N/A}
- **WTA Accuracy:** ${WTA_ACC:-N/A}
- **Committed:** yes ($COMMIT_SHA)
LOG_EOF

    else
        DELTA=$(python3 -c "print(f'{float(\"$CURRENT\") - float(\"$BEST\"):.4f}')")
        echo "No improvement: $CURRENT <= $BEST ($DELTA)"
        # Roll back
        git checkout -- src/ pyproject.toml
        CONSECUTIVE_FAILURES=$((CONSECUTIVE_FAILURES + 1))

        # Extract per-tour metrics
        ATP_ROC=$(echo "$GATE_OUTPUT" | grep "ATP: ROC_AUC=" | sed 's/.*ROC_AUC=//' | sed 's/ .*//')
        WTA_ROC=$(echo "$GATE_OUTPUT" | grep "WTA: ROC_AUC=" | sed 's/.*ROC_AUC=//' | sed 's/ .*//')

        # Append failure to research log
        cat >> RESEARCH_LOG.md <<LOG_EOF

## Iteration $i -- NO_CHANGE
- **Phase:** $PHASE
- **ATP ROC-AUC:** ${ATP_ROC:-N/A}
- **WTA ROC-AUC:** ${WTA_ROC:-N/A}
- **Combined ROC-AUC:** $CURRENT (delta: $DELTA from best $BEST)
- **Committed:** no (rolled back)
LOG_EOF

        if [[ $CONSECUTIVE_FAILURES -ge $CIRCUIT_BREAKER ]]; then
            echo "CIRCUIT BREAKER: $CIRCUIT_BREAKER consecutive failures. Stopping."
            break
        fi
    fi
done

echo ""
echo "=== Auto-Research Complete ==="
echo "Best COMBINED_ROC_AUC: $BEST (baseline was $BASELINE_VALUE)"
echo "Improvement: $(python3 -c "print(f'+{float(\"$BEST\") - float(\"$BASELINE_VALUE\"):.4f}')")"
