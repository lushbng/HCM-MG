#!/bin/bash
cd /home/lsb/work5_t2m/momask-codes-main2
# 循环 1 到 36
for ts in {1..50}
do
    echo "====================================="
    echo "Running time_steps = $ts, ext = evaluationts$ts"
    echo "====================================="

    python eval_t2m_trans_res.py \
        --res_name rtrans_my2 \
        --dataset_name t2m \
        --name mtrans_my2 \
        --gpu_id 3 \
        --cond_scale 4 \
        --time_steps $ts \
        --ext evaluationts$ts

    echo "Finished ts=$ts"
    echo ""
done