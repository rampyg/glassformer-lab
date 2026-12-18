#!/usr/bin/env bash
# Arm C: 4 folds x 3 seeds, one GPU job at a time. Run from the repo root with the gf-agentdojo env active.
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_VERBOSITY=error
PY=${PY:-python}
for seed in 0 1 2; do
  for fold in workspace travel banking slack; do
    nvidia-smi --query-gpu=memory.used --format=csv,noheader
    echo "=== fold=$fold seed=$seed $(date -u +%H:%M:%S)"
    $PY -m src.v2.finetune --fold "$fold" --seed "$seed" 2>&1 | grep -v -i warn | tail -3
  done
done
