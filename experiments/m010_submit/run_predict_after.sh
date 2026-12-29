#!/bin/bash
cd /path/to/Entity/experiments/m010_submit
until grep -q "all done" gpu.log && [ -f artifacts/fusion_final_meta.json ]; do sleep 60; done
if grep -q "rc=[1-9]" gpu.log; then echo "GPU SCORING FAILED" > predict.log; exit 1; fi
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 /path/to/miniconda3/envs/entity/bin/python predict_test.py > predict.log 2>&1
echo "predict exit $?" >> predict.log
