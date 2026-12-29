#!/bin/bash
cd /path/to/Entity/experiments/m011_ensemble
until grep -q "k7 score rc" k7_score.log 2>/dev/null; do sleep 30; done
grep -q "rc=0" k7_score.log || { echo "K7 SCORING FAILED" > run.log; exit 1; }
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 /path/to/miniconda3/envs/entity/bin/python m011.py > run.log 2>&1
echo "m011 exit $?" >> run.log
