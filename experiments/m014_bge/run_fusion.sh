#!/bin/bash
cd /path/to/Entity/experiments/m014_bge
until grep -q "score done" bge_chain.log; do sleep 30; done
grep -q "shard.*rc=[1-9]" bge_chain.log && { echo "BGE SCORING FAILED" > fusion.log; exit 1; }
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 /path/to/miniconda3/envs/entity/bin/python m014_fusion.py > fusion.log 2>&1
echo "fusion exit $?" >> fusion.log
