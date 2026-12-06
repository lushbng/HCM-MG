#!/bin/bash
source /home/lsb/anaconda3/etc/profile.d/conda.sh
conda activate momask
cd /home/lsb/work5_t2m/momask-codes-main2
# 循环 1 到 36
# for ts in {1..20}
for ts in 39
do
    echo "====================================="
    echo "Running time_steps = $ts, ext = evaluationts$ts"
    echo "====================================="

    python eval_t2m_trans_res.py \
        --res_name rtrans_my_k2 \
        --dataset_name kit \
        --name mtrans_my_k2 \
        --gpu_id 0 \
        --cond_scale 2 \
        --time_steps $ts \
        --ext evaluationts$ts

    echo "Finished ts=$ts"
    echo ""
done