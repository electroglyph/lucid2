#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
set -eu
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 USE_HUB_KERNELS=NO HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONPATH=$HOME/heretic2/src
py="$HOME/.local/share/raven-research/mini2-env/bin/python"
for step in fold controls suppression; do
    for model in LFM3-1.7B MiniCPM5-2B; do
        "$py" -u "$step.py" "$model" fold > "$model-$step.log" 2>&1
    done
done
"$py" check_fold.py
