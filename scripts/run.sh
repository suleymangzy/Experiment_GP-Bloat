#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python}"
if [[ -x ".venv/Scripts/python.exe" ]]; then
    PYTHON=".venv/Scripts/python.exe"
fi

RESULTS_DIR="${RESULTS_DIR:-results/vjm_comparison}"
LOG="$RESULTS_DIR/logs/experiment.log"
PID_FILE="$RESULTS_DIR/logs/experiment.pid"
mkdir -p "$(dirname "$LOG")"

if [[ "${1:-}" == "--worker" ]]; then
    printf '[%s] Starting VJM comparison experiment\n' "$(date -Is)"
    "$PYTHON" -u -m gpfc.experiment.run_all --workers 1 --results "$RESULTS_DIR"
    printf '[%s] Experiment complete; starting analysis\n' "$(date -Is)"
    "$PYTHON" -u -m gpfc.analysis.statistics --results "$RESULTS_DIR" --output "$RESULTS_DIR"
    printf '[%s] Analysis and REPORT.md complete\n' "$(date -Is)"
    exit 0
fi

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "VJM comparison experiment is already running with PID $(cat "$PID_FILE")."
    echo "Monitor with: tail -f $LOG"
    exit 1
fi

nohup bash "$0" --worker >> "$LOG" 2>&1 < /dev/null &
PID=$!
printf '%s\n' "$PID" > "$PID_FILE"
echo "Started VJM comparison experiment in the background (PID $PID)."
echo "Monitor with: tail -f $LOG"
echo "Run checkpoints and results are written under $RESULTS_DIR/."
