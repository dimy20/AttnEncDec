#!/bin/sh
set -e

terminate_pod() {
    if [ -n "$RUNPOD_POD_ID" ] && [ -n "$RUNPOD_API_KEY" ]; then
        echo "run finished (or failed), terminating pod $RUNPOD_POD_ID"
        uv run scripts/pods.py terminate "$RUNPOD_POD_ID" \
            || echo "failed to terminate pod $RUNPOD_POD_ID, check it manually"
    fi
}
trap terminate_pod EXIT

uv run scripts/build_vocab.py
uv run scripts/make_embedding.py
"$@"
