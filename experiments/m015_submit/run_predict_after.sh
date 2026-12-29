#!/bin/bash
cd /path/to/Entity/experiments/m015_submit
until grep -q "all done" gpu.log; do sleep 60; done
grep -q "rc=[1-9]" gpu.log && { echo "GPU SCORING FAILED" > predict.log; exit 1; }
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 /path/to/miniconda3/envs/entity/bin/python predict_test.py > predict.log 2>&1
echo "predict exit $?" >> predict.log
