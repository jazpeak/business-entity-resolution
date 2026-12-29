#!/bin/bash
# M001: wait for blocking, then features, then train + decode + holdout evaluation. Stops on the first failure.
cd /path/to/Entity/experiments/m001_pipeline
E=/path/to/miniconda3/envs/entity/bin/python
while pgrep -f blocking_all.py >/dev/null; do sleep 20; done
grep -q "done" blocking.log || { echo "BLOCKING FAILED"; exit 1; }
echo "[chain] features start $(date +%T)"
$E features.py > features.log 2>&1 || { echo "FEATURES FAILED"; exit 1; }
echo "[chain] train/decode start $(date +%T)"
$E train_decode.py > train_decode.log 2>&1 || { echo "TRAIN/DECODE FAILED"; exit 1; }
echo "[chain] all done $(date +%T)"
