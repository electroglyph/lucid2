#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
set -eu
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 USE_HUB_KERNELS=NO HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONPATH=$HOME/heretic2/src
for method in S3 LiberARA ARA; do
    "$HOME/.local/share/raven-research/mini2-env/bin/python" -u compare.py "$1" "$method" > "$1-$method.log" 2>&1
done
