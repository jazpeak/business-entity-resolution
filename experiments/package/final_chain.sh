#!/bin/bash
# Wait for all 10 mmBERT test score parts, run the PACKAGED predictor, copy outputs into the submission, zip.
set -uo pipefail
PK=/path/to/Entity/package; R=$PK/run_root; SUBM=$PK/iiit_fishes_submission; D=/path/to/Entity/experiments/m019_mmbert_more
L=$PK/final_chain.log; echo "waiting for mmBERT parts $(date +%T)" > $L
until [ "$(ls $D/test/scores_*.parquet 2>/dev/null | wc -l)" -ge 10 ] && ! ps -eo args | grep -q "[t]rain_score.py score --parts test"; do sleep 20; done
echo "all 10 parts present $(date +%T)" >> $L; sleep 20
cd $R && ER_ROOT=$R CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 /path/to/miniconda3/envs/entity/bin/python $R/src/t04_predict.py > $PK/predict.log 2>&1
rc=$?; echo "predict exit $rc $(date +%T)" >> $L; [ $rc -eq 0 ] || exit 1
mkdir -p $SUBM/output && cp $R/output/matching_results.tsv $R/output/candidate_pairs.tsv $SUBM/output/
echo "outputs copied $(date +%T)" >> $L
cd $PK && rm -f iiit_fishes_submission.zip && zip -r -1 -q iiit_fishes_submission.zip iiit_fishes_submission -x "*/__pycache__/*" && echo "zip done $(date +%T) $(du -h iiit_fishes_submission.zip | cut -f1)" >> $L
