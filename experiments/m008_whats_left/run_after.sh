#!/bin/bash
cd /path/to/Entity/experiments/m008_whats_left
until grep -q "all done" gpu_chain.log; do sleep 30; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
/path/to/miniconda3/envs/entity/bin/python m008.py > run.log 2>&1
echo "m008 exit $?" >> run.log
