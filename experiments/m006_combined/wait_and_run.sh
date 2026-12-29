#!/bin/bash
# start M006 as soon as M004 has finished all its scoring
until grep -q "all done" /path/to/Entity/experiments/m004_missing_tag/chain.log; do sleep 60; done
cd /path/to/Entity/experiments/m006_combined
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 /path/to/miniconda3/envs/entity/bin/python combined.py > run.log 2>&1
echo done > finished.flag
