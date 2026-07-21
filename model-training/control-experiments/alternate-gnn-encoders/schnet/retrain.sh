#!/usr/bin/env bash
# Restart train.py whenever it crashes (non-zero exit), up to MAX_RETRIES times.
set -u

MAX_RETRIES=50
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

attempt=0
while (( attempt < MAX_RETRIES )); do
    attempt=$(( attempt + 1 ))
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting train.py (attempt ${attempt}/${MAX_RETRIES})"

    ( cd "${SCRIPT_DIR}" && uv run python train.py "$@" )
    status=$?

    if (( status == 0 )); then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] train.py completed successfully (exit 0). Done."
        exit 0
    fi

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] train.py crashed with exit code ${status}."

    if (( attempt < MAX_RETRIES )); then
        echo "Restarting in 5s..."
        sleep 5
    fi
done

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Reached ${MAX_RETRIES} attempts without success. Giving up."
exit 1
