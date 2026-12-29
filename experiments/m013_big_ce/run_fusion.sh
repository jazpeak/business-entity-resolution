#!/bin/bash
cd /path/to/Entity/experiments/m013_big_ce
until grep -q "score done" score_chain.log; do sleep 30; done
grep -q "rc=[1-9]" score_chain.log && { echo "SCORING FAILED" > fusion.log; exit 1; }
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 /path/to/miniconda3/envs/entity/bin/python m013_fusion.py > fusion.log 2>&1
echo "fusion exit $?" >> fusion.log
