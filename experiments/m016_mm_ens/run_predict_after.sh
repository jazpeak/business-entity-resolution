#!/bin/bash
# Run the M016 test prediction only if M016 beats M015 on A1b AND holdoutB, once the friend's mmBERT test shards exist.
cd /path/to/Entity/experiments/m016_mm_ens
until grep -q "fusion exit" fusion.log; do sleep 20; done
ok=$(/path/to/miniconda3/envs/entity/bin/python -c "
import polars as pl; r=pl.read_csv('fusion/results_m016.csv'); a,b=r.row(0,named=True),r.row(1,named=True)
print(int(b['A1b_f05']>a['A1b_f05'] and b['B_f05']>a['B_f05']))")
echo "M016 better than M015 on both: $ok" > predict.log
[ "$ok" = "1" ] || exit 0
M=/path/to/Entity/experiments/m010_mmbert/artifacts
until grep -q "predict exit" /path/to/Entity/experiments/m010_mmbert/help_finish.log 2>/dev/null; do sleep 20; done   # wait until the friend's prediction has finished (it has priority)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 nice -n 19 /path/to/miniconda3/envs/entity/bin/python predict_test.py >> predict.log 2>&1
echo "predict exit $? $(date +%T)" >> predict.log
