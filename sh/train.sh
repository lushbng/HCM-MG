cd /home/lsb/work5_t2m/momask-codes-main2
python train_vq.py --name rvq_my2 --gpu_id 3 --dataset_name t2m --batch_size 256 --num_quantizers 6  --max_epoch 50 --quantize_dropout_prob 0.2 --gamma 0.05
python eval_t2m_vq.py --gpu_id 3 --name rvq_my2 --dataset_name t2m --ext rvq_nq
python train_t2m_transformer.py --name mtrans_my2 --gpu_id 3 --dataset_name t2m --batch_size 64 --vq_name rvq_my2
python train_res_transformer.py --name rtrans_my2  --gpu_id 3 --dataset_name t2m --batch_size 64 --vq_name rvq_my2 --cond_drop_prob 0.2   --share_weight --max_epoch 1500
python eval_t2m_trans_res.py --res_name rtrans_my2 --dataset_name t2m --name mtrans_my2 --gpu_id 3 --cond_scale 4 --time_steps 10 --ext evaluation
# python eval_t2m_trans_res.py --res_name rtrans_my2 --dataset_name t2m --name mtrans_my2 --gpu_id 3 --cond_scale 4 --time_steps 18 --ext evaluationts18
# python eval_t2m_trans_res.py --res_name rtrans_my2 --dataset_name t2m --name mtrans_my2 --gpu_id 3 --cond_scale 4 --time_steps 8 --ext evaluationts8
# python eval_t2m_trans_res.py --res_name rtrans_my2 --dataset_name t2m --name mtrans_my2 --gpu_id 3 --cond_scale 4 --time_steps 4 --ext evaluationts4

# python eval_t2m_trans_res.py --res_name rtrans_my2 --dataset_name t2m --name mtrans_my2 --gpu_id 3 --cond_scale 4 --time_steps 12 --ext evaluationts12
# python eval_t2m_trans_res.py --res_name rtrans_my2 --dataset_name t2m --name mtrans_my2 --gpu_id 3 --cond_scale 4 --time_steps 14 --ext evaluationts14

# python eval_t2m_trans_res.py --res_name rtrans_my2 --dataset_name t2m --name mtrans_my2 --gpu_id 3 --cond_scale 4 --time_steps 16 --ext evaluationts16
# python eval_t2m_trans_res.py --res_name rtrans_my2 --dataset_name t2m --name mtrans_my2 --gpu_id 3 --cond_scale 4 --time_steps 20 --ext evaluationts20
