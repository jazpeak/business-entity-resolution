#!/bin/bash
# M014 pilot on GPU 0 on GPU 1: train both backbones on the same 120k A0 pairs, score A1b, zero-shot bge, report.
cd /path/to/Entity/experiments/m014_bge
# (moved to GPU 1: starts immediately)
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
E=/path/to/miniconda3/envs/entity/bin/python
echo "pilot start $(date +%T)" > pilot.log
$E pilot.py score bge_zeroshot >> pilot.log 2>&1
$E pilot.py train mdeberta >> pilot.log 2>&1 && $E pilot.py score mdeberta >> pilot.log 2>&1
$E pilot.py train bge >> pilot.log 2>&1 && $E pilot.py score bge >> pilot.log 2>&1
$E pilot.py report > pilot_report.txt 2>&1
echo "pilot done $(date +%T)" >> pilot.log
