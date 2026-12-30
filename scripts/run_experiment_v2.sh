#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python}"
if [[ -x ".venv/Scripts/python.exe" ]]; then
    PYTHON=".venv/Scripts/python.exe"
fi

LOG="results_v2/logs/experiment_v2.log"
PID_FILE="results_v2/logs/experiment_v2.pid"
mkdir -p results_v2/logs

if [[ "${1:-}" == "--worker" ]]; then
    printf '[%s] Starting V2 experiment\n' "$(date -Is)"
    "$PYTHON" -u -m shm_gp.runner --workers 1
    printf '[%s] Experiment complete; starting analysis\n' "$(date -Is)"
    "$PYTHON" -u -m shm_gp.analysis
    printf '[%s] Analysis and REPORT_V2.md complete\n' "$(date -Is)"
    exit 0
fi

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "V2 experiment is already running with PID $(cat "$PID_FILE")."
    echo "Monitor with: tail -f $LOG"
    exit 1
fi

nohup bash "$0" --worker >> "$LOG" 2>&1 < /dev/null &
PID=$!
printf '%s\n' "$PID" > "$PID_FILE"
echo "Started V2 experiment in the background (PID $PID)."
echo "Monitor with: tail -f $LOG"
echo "Run checkpoints and results are written under results_v2/."
