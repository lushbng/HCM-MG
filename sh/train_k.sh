#!/bin/bash
source /home/lsb/anaconda3/etc/profile.d/conda.sh
conda activate momask
cd /home/lsb/work5_t2m/momask-codes-main2
python train_vq.py --name rvq_my_k2 --gpu_id 3 --dataset_name kit --batch_size 256 --num_quantizers 8  --max_epoch 50 --quantize_dropout_prob 0.2 --gamma 0.05
python eval_t2m_vq.py --gpu_id 3 --name rvq_my_k2 --dataset_name kit --ext rvq_nqk2
python train_t2m_transformer.py --name mtrans_my_k2 --gpu_id 3 --dataset_name kit --batch_size 64 --vq_name rvq_my_k2
python train_res_transformer.py --name rtrans_my_k2  --gpu_id 3 --dataset_name kit --batch_size 64 --vq_name rvq_my_k2 --cond_drop_prob 0.2 --share_weight
python eval_t2m_trans_res.py --res_name rtrans_my_k2 --dataset_name kit --name mtrans_my_k2 --gpu_id 3 --cond_scale 2 --time_steps 10 --ext evaluation
# python eval_t2m_trans_res.py --res_name rtrans_my_k2 --dataset_name kit --name mtrans_my_k2 --gpu_id 3 --cond_scale 2 --time_steps 18 --ext evaluation18
# python eval_t2m_trans_res.py --res_name rtrans_my_k2 --dataset_name kit --name mtrans_my_k2 --gpu_id 3 --cond_scale 2 --time_steps 8 --ext evaluation8
# python eval_t2m_trans_res.py --res_name rtrans_my_k2 --dataset_name kit --name mtrans_my_k2 --gpu_id 3 --cond_scale 2 --time_steps 4 --ext evaluation4
# python eval_t2m_trans_res.py --res_name rtrans_my_k2 --dataset_name kit --name mtrans_my_k2 --gpu_id 3 --cond_scale 2 --time_steps 2 --ext evaluation2


