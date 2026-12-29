#!/bin/bash
# M001 test run: embed + block (GPU 0) -> features -> score + decode + write + official validator. Stops on first failure.
cd /path/to/Entity/experiments/m001_pipeline
E=/path/to/miniconda3/envs/entity/bin/python
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "[test] blocking start $(date +%T)"
$E test_blocking.py > test_blocking.log 2>&1 || { echo "TEST BLOCKING FAILED"; exit 1; }
echo "[test] features start $(date +%T)"
M001_MODE=test $E features.py > test_features.log 2>&1 || { echo "TEST FEATURES FAILED"; exit 1; }
echo "[test] predict start $(date +%T)"
$E predict_test.py > test_predict.log 2>&1 || { echo "TEST PREDICT FAILED"; exit 1; }
echo "[test] all done $(date +%T)"
