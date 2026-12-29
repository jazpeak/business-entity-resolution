#!/bin/bash
cd /path/to/Entity/experiments/m018_bge_more
until grep -q "score done" chain.log; do sleep 60; done
grep -q "shard.*rc=[1-9]" chain.log && { echo "SCORING FAILED" > fusion.log; exit 1; }
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 /path/to/miniconda3/envs/entity/bin/python m018_fusion.py > fusion.log 2>&1
echo "fusion exit $?" >> fusion.log
