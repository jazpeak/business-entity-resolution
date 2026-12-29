#!/bin/bash
cd /path/to/Entity/experiments/m008_whats_left
until grep -q "m008 exit" run.log 2>/dev/null; do sleep 30; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
/path/to/miniconda3/envs/entity/bin/python m009_hn2.py > run_m009.log 2>&1
echo "m009 exit $?" >> run_m009.log
