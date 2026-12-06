import os
from os.path import join as pjoin
import torch
import numpy as np
from models.mask_transformer.transformer import MaskTransformer, ResidualTransformer
from models.vq.model import RVQVAE
from options.eval_option import EvalT2MOptions
from utils.get_opt import get_opt
from motion_loaders.dataset_motion_loader import get_dataset_motion_loader
from models.t2m_eval_wrapper import EvaluatorModelWrapper
import utils.eval_t2m as eval_t2m
from utils.fixseed import fixseed
from visualization.joints2bvh import Joint2BVHConvertor
from utils.motion_process import recover_from_ric
from utils.plot_script import plot_3d_motion
from utils.paramUtil import t2m_kinematic_chain, kit_kinematic_chain
import csv

# 导入原有的评估函数中需要的函数
from utils.eval_t2m import calculate_R_precision, euclidean_distance_matrix, calculate_activation_statistics, calculate_diversity, calculate_frechet_distance, calculate_multimodality

def compute_jerk_variance(motion, unit_scale=0.1, diff_order=2):
    """
    计算运动的震荡方差
    motion: (frames, 22, 3) 或 (frames, 263) 或 (frames, dim)
    unit_scale: 单位换算系数，默认100（米→厘米）
    diff_order: 差分阶数，2=加速度方差，3=加加速度方差
    """
    # 如果是263维的原始数据，提取关节位置部分
    if motion.ndim == 2 and motion.shape[1] == 263:
        motion = motion[:, :66].reshape(-1, 22, 3)
    elif motion.ndim == 2 and motion.shape[1] == 251:
        motion = motion[:, :63].reshape(-1, 21, 3)
    
    # 单位换算
    motion = motion * unit_scale
    
    # 计算差分
    diff_motion = motion
    for _ in range(diff_order):
        diff_motion = np.diff(diff_motion, axis=0)
    
    # 计算范数
    diff_norm = np.linalg.norm(diff_motion, axis=-1)
    # 计算每个关节的方差，然后取平均
    var_per_joint = np.var(diff_norm, axis=0)
    return np.mean(var_per_joint)

def load_vq_model(vq_opt):
    vq_model = RVQVAE(vq_opt,
                dim_pose,
                vq_opt.nb_code,
                vq_opt.code_dim,
                vq_opt.output_emb_width,
                vq_opt.down_t,
                vq_opt.stride_t,
                vq_opt.width,
                vq_opt.depth,
                vq_opt.dilation_growth_rate,
                vq_opt.vq_act,
                vq_opt.vq_norm)
    ckpt = torch.load(pjoin(vq_opt.checkpoints_dir, vq_opt.dataset_name, vq_opt.name, 'model', 'net_best_fid.tar'),
                            map_location=opt.device)
    model_key = 'vq_model' if 'vq_model' in ckpt else 'net'
    vq_model.load_state_dict(ckpt[model_key])
    print(f'Loading VQ Model {vq_opt.name} Completed!')
    return vq_model, vq_opt

def load_trans_model(model_opt, which_model):
    t2m_transformer = MaskTransformer(code_dim=model_opt.code_dim,
                                      cond_mode='text',
                                      latent_dim=model_opt.latent_dim,
                                      ff_size=model_opt.ff_size,
                                      num_layers=model_opt.n_layers,
                                      num_heads=model_opt.n_heads,
                                      dropout=model_opt.dropout,
                                      clip_dim=512,
                                      cond_drop_prob=model_opt.cond_drop_prob,
                                      clip_version=clip_version,
                                      opt=model_opt)
    ckpt = torch.load(pjoin(model_opt.checkpoints_dir, model_opt.dataset_name, model_opt.name, 'model', which_model),
                      map_location=opt.device)
    model_key = 't2m_transformer' if 't2m_transformer' in ckpt else 'trans'
    missing_keys, unexpected_keys = t2m_transformer.load_state_dict(ckpt[model_key], strict=False)
    assert len(unexpected_keys) == 0
    assert all([k.startswith('clip_model.') for k in missing_keys])
    print(f'Loading Mask Transformer {opt.name} from epoch {ckpt["ep"]}!')
    return t2m_transformer

def load_res_model(res_opt):
    res_opt.num_quantizers = vq_opt.num_quantizers
    res_opt.num_tokens = vq_opt.nb_code
    res_transformer = ResidualTransformer(code_dim=vq_opt.code_dim,
                                            cond_mode='text',
                                            latent_dim=res_opt.latent_dim,
                                            ff_size=res_opt.ff_size,
                                            num_layers=res_opt.n_layers,
                                            num_heads=res_opt.n_heads,
                                            dropout=res_opt.dropout,
                                            clip_dim=512,
                                            shared_codebook=vq_opt.shared_codebook,
                                            cond_drop_prob=res_opt.cond_drop_prob,
                                            share_weight=res_opt.share_weight,
                                            clip_version=clip_version,
                                            opt=res_opt)

    ckpt = torch.load(pjoin(res_opt.checkpoints_dir, res_opt.dataset_name, res_opt.name, 'model', 'net_best_fid.tar'),
                      map_location=opt.device)
    missing_keys, unexpected_keys = res_transformer.load_state_dict(ckpt['res_transformer'], strict=False)
    assert len(unexpected_keys) == 0
    assert all([k.startswith('clip_model.') for k in missing_keys])
    print(f'Loading Residual Transformer {res_opt.name} from epoch {ckpt["ep"]}!')
    return res_transformer

def inv_transform(motion, mean, std):
    """反归一化"""
    return motion * std + mean

def save_sample_data(gt_motion, pred_motion, caption, sample_dir, dataset_name, mean, std, fps=30):
    """
    保存单个样本的所有数据：npy, bvh, video, caption
    返回统计信息
    """
    # 创建目录
    os.makedirs(sample_dir, exist_ok=True)
    
    # 定义文件路径
    gt_npy = pjoin(sample_dir, "gt.npy")
    recon_npy = pjoin(sample_dir, "recon.npy")
    gt_bvh = pjoin(sample_dir, "gt.bvh")
    recon_bvh = pjoin(sample_dir, "recon.bvh")
    gt_video = pjoin(sample_dir, "gt.mp4")
    recon_video = pjoin(sample_dir, "recon.mp4")
    caption_txt = pjoin(sample_dir, "caption.txt")
    stats_txt = pjoin(sample_dir, "stats.txt")
    
    try:
        # 选择参数
        if dataset_name == 'kit':
            kinematic_chain = kit_kinematic_chain
            radius = 240 * 8
            nb_joints = 21
        else:  # t2m
            kinematic_chain = t2m_kinematic_chain
            radius = 4
            nb_joints = 22
        
        # 反归一化
        gt_motion = inv_transform(gt_motion, mean, std)
        pred_motion = inv_transform(pred_motion, mean, std)
        
        # 保存反归一化后的运动数据
        gt_motion_npy = pjoin(sample_dir, "gt_motion.npy")
        recon_motion_npy = pjoin(sample_dir, "recon_motion.npy")
        np.save(gt_motion_npy, gt_motion)
        np.save(recon_motion_npy, pred_motion)
        
        # 计算二阶和三阶方差
        gt_var_2 = compute_jerk_variance(gt_motion, diff_order=2)
        pred_var_2 = compute_jerk_variance(pred_motion, diff_order=2)
        gt_var_3 = compute_jerk_variance(gt_motion, diff_order=3)
        pred_var_3 = compute_jerk_variance(pred_motion, diff_order=3)
        
        # 恢复关节位置
        gt_joint = recover_from_ric(
            torch.from_numpy(gt_motion).float(),
            nb_joints,
        ).numpy()
        
        pred_joint = recover_from_ric(
            torch.from_numpy(pred_motion).float(),
            nb_joints,
        ).numpy()
        
        # 保存npy (关节位置)
        np.save(gt_npy, gt_joint)
        np.save(recon_npy, pred_joint)
        
        # 保存caption
        with open(caption_txt, 'w', encoding='utf-8') as f:
            f.write(caption)
        
        # 保存统计信息
        with open(stats_txt, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("运动方差统计\n")
            f.write("=" * 60 + "\n\n")
            f.write("二阶差分 (加速度方差):\n")
            f.write(f"  GT:     {gt_var_2:.6f}\n")
            f.write(f"  Recon:  {pred_var_2:.6f}\n")
            f.write(f"  Diff:   {pred_var_2 - gt_var_2:.6f}\n\n")
            f.write("三阶差分 (加加速度方差 / Jerk):\n")
            f.write(f"  GT:     {gt_var_3:.6f}\n")
            f.write(f"  Recon:  {pred_var_3:.6f}\n")
            f.write(f"  Diff:   {pred_var_3 - gt_var_3:.6f}\n")
            f.write("\n" + "=" * 60 + "\n")
        
        # ====== 修改：针对KIT数据集特殊处理 ======
        # 创建BVH转换器
        converter = Joint2BVHConvertor()
        
        # 如果是KIT数据集，需要处理关节数量问题
        if dataset_name == 'kit':
            # KIT有21个关节，但converter默认期望22个
            # 方法1：在转换前补零（添加一个空关节）
            # 注意：这需要根据实际的关节映射来调整
            gt_joint_padded = np.zeros((gt_joint.shape[0], 22, 3))
            gt_joint_padded[:, :21, :] = gt_joint  # 前21个关节复制过去
            
            pred_joint_padded = np.zeros((pred_joint.shape[0], 22, 3))
            pred_joint_padded[:, :21, :] = pred_joint
            
            # 使用填充后的数据转换
            _, gt_joint_ik = converter.convert(
                gt_joint_padded,
                filename=gt_bvh,
                iterations=100,
                foot_ik=False,
            )
            
            _, pred_joint_ik = converter.convert(
                pred_joint_padded,
                filename=recon_bvh,
                iterations=100,
                foot_ik=False,
            )
        else:
            # T2M数据集直接转换
            _, gt_joint_ik = converter.convert(
                gt_joint,
                filename=gt_bvh,
                iterations=100,
                foot_ik=False,
            )
            
            _, pred_joint_ik = converter.convert(
                pred_joint,
                filename=recon_bvh,
                iterations=100,
                foot_ik=False,
            )
        
        # 保存视频（同样需要处理KIT的关节数量）
        if dataset_name == 'kit':
            # 使用填充后的数据可视化
            plot_3d_motion(
                gt_video,
                kinematic_chain,
                gt_joint_padded,  # 使用填充后的数据
                title="GT\n" + caption,
                fps=fps,
                radius=radius,
            )
            
            plot_3d_motion(
                recon_video,
                kinematic_chain,
                pred_joint_padded,  # 使用填充后的数据
                title="Reconstruction\n" + caption,
                fps=fps,
                radius=radius,
            )
        else:
            plot_3d_motion(
                gt_video,
                kinematic_chain,
                gt_joint,
                title="GT\n" + caption,
                fps=fps,
                radius=radius,
            )
            
            plot_3d_motion(
                recon_video,
                kinematic_chain,
                pred_joint,
                title="Reconstruction\n" + caption,
                fps=fps,
                radius=radius,
            )
        
        print(f"Saved sample to {sample_dir}")
        
        # 返回统计信息
        return {
            'gt_var_2': gt_var_2,
            'pred_var_2': pred_var_2,
            'gt_var_3': gt_var_3,
            'pred_var_3': pred_var_3,
            'diff_2': pred_var_2 - gt_var_2,
            'diff_3': pred_var_3 - gt_var_3
        }
        
    except Exception as e:
        print(f"Error saving sample {sample_dir}: {e}")
        import traceback
        traceback.print_exc()
        return None

@torch.no_grad()
def evaluation_mask_transformer_test_plus_res(val_loader, vq_model, res_model, trans, repeat_id, eval_wrapper,
                                time_steps, cond_scale, temperature, topkr, gsample=True, force_mask=False,
                                cal_mm=True, res_cond_scale=5, save_samples=False, sample_dir=None,
                                dataset_name='t2m', mean=None, std=None):
    trans.eval()
    vq_model.eval()
    res_model.eval()

    motion_annotation_list = []
    motion_pred_list = []
    motion_multimodality = []
    R_precision_real = 0
    R_precision = 0
    matching_score_real = 0
    matching_score_pred = 0
    multimodality = 0

    nb_sample = 0
    if force_mask or (not cal_mm):
        num_mm_batch = 0
    else:
        num_mm_batch = 3

    sample_counter = 0
    
    # 存储当前重复的所有样本统计
    repeat_stats = []

    for i, batch in enumerate(val_loader):
        word_embeddings, pos_one_hots, clip_text, sent_len, pose, m_length, token = batch
        m_length = m_length.cuda()
        bs, seq = pose.shape[:2]

        # 获取文本描述 - batch[2] 是文本列表
        captions = batch[2]
        
        # 确保是字符串列表
        if isinstance(captions, torch.Tensor):
            if captions.dim() == 1:
                captions = [str(x) for x in captions.cpu().numpy()]
            else:
                captions = [str(x) for x in captions.cpu().numpy().tolist()]
        elif isinstance(captions, (list, tuple)):
            captions = [str(c) if not isinstance(c, str) else c for c in captions]
        else:
            captions = [str(captions)]

        if len(captions) != bs:
            if len(captions) < bs:
                captions = captions + [f"sample_{j}" for j in range(len(captions), bs)]
            else:
                captions = captions[:bs]

        if i < num_mm_batch:
            motion_multimodality_batch = []
            for _ in range(30):
                mids = trans.generate(clip_text, m_length // 4, time_steps, cond_scale,
                                      temperature=temperature, topk_filter_thres=topkr,
                                      gsample=gsample, force_mask=force_mask)
                pred_ids = res_model.generate(mids, clip_text, m_length // 4, temperature=1, cond_scale=res_cond_scale)
                pred_motions = vq_model.forward_decoder(pred_ids)
                et_pred, em_pred = eval_wrapper.get_co_embeddings(word_embeddings, pos_one_hots, sent_len, pred_motions.clone(), m_length)
                motion_multimodality_batch.append(em_pred.unsqueeze(1))
            motion_multimodality_batch = torch.cat(motion_multimodality_batch, dim=1)
            motion_multimodality.append(motion_multimodality_batch)
        else:
            mids = trans.generate(clip_text, m_length // 4, time_steps, cond_scale,
                                  temperature=temperature, topk_filter_thres=topkr,
                                  force_mask=force_mask)
            pred_ids = res_model.generate(mids, clip_text, m_length // 4, temperature=1, cond_scale=res_cond_scale)
            pred_motions = vq_model.forward_decoder(pred_ids)
            et_pred, em_pred = eval_wrapper.get_co_embeddings(word_embeddings, pos_one_hots, sent_len,
                                                              pred_motions.clone(), m_length)

        pose = pose.cuda().float()
        et, em = eval_wrapper.get_co_embeddings(word_embeddings, pos_one_hots, sent_len, pose, m_length)

        motion_annotation_list.append(em)
        motion_pred_list.append(em_pred)

        # 保存样本
        if save_samples and sample_dir is not None and mean is not None and std is not None:
            gt_motion_np = pose.cpu().numpy()
            pred_motion_np = pred_motions.cpu().numpy()
            
            max_samples_to_save =bs# min(bs, 4)
            for j in range(max_samples_to_save):
                sample_counter += 1
                sample_subdir = pjoin(sample_dir, f"sample_{sample_counter:04d}")
                
                length_j = m_length[j].item()
                length_j = (length_j // 4) * 4
                if length_j == 0:
                    length_j = 4
                
                gt_motion_j = gt_motion_np[j, :length_j]
                pred_motion_j = pred_motion_np[j, :length_j]
                
                caption_j = captions[j] if j < len(captions) else f"sample_{sample_counter}"
                
                # 保存样本并获取统计信息
                stats = save_sample_data(
                    gt_motion_j, 
                    pred_motion_j, 
                    caption_j, 
                    sample_subdir, 
                    dataset_name,
                    mean,
                    std,
                    fps=30
                )
                
                if stats is not None:
                    stats['sample_name'] = f"sample_{sample_counter:04d}"
                    repeat_stats.append(stats)

        temp_R = calculate_R_precision(et.cpu().numpy(), em.cpu().numpy(), top_k=3, sum_all=True)
        temp_match = euclidean_distance_matrix(et.cpu().numpy(), em.cpu().numpy()).trace()
        R_precision_real += temp_R
        matching_score_real += temp_match

        temp_R = calculate_R_precision(et_pred.cpu().numpy(), em_pred.cpu().numpy(), top_k=3, sum_all=True)
        temp_match = euclidean_distance_matrix(et_pred.cpu().numpy(), em_pred.cpu().numpy()).trace()
        R_precision += temp_R
        matching_score_pred += temp_match

        nb_sample += bs

    # 保存当前重复的CSV
    if len(repeat_stats) > 0 and sample_dir is not None:
        repeat_dir = os.path.dirname(sample_dir)
        repeat_name = os.path.basename(sample_dir)
        
        # 保存二阶差分CSV
        csv_path_2 = pjoin(repeat_dir, f"variance_order2_{repeat_name}.csv")
        with open(csv_path_2, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['sample_name', 'gt_var', 'recon_var', 'diff'])
            writer.writeheader()
            for s in repeat_stats:
                writer.writerow({
                    'sample_name': s['sample_name'],
                    'gt_var': s['gt_var_2'],
                    'recon_var': s['pred_var_2'],
                    'diff': s['diff_2']
                })
        print(f"✅ 二阶差分CSV已保存: {csv_path_2}")
        
        # 保存三阶差分CSV
        csv_path_3 = pjoin(repeat_dir, f"variance_order3_{repeat_name}.csv")
        with open(csv_path_3, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['sample_name', 'gt_var', 'recon_var', 'diff'])
            writer.writeheader()
            for s in repeat_stats:
                writer.writerow({
                    'sample_name': s['sample_name'],
                    'gt_var': s['gt_var_3'],
                    'recon_var': s['pred_var_3'],
                    'diff': s['diff_3']
                })
        print(f"✅ 三阶差分CSV已保存: {csv_path_3}")

    motion_annotation_np = torch.cat(motion_annotation_list, dim=0).cpu().numpy()
    motion_pred_np = torch.cat(motion_pred_list, dim=0).cpu().numpy()
    if not force_mask and cal_mm:
        motion_multimodality = torch.cat(motion_multimodality, dim=0).cpu().numpy()
        multimodality = calculate_multimodality(motion_multimodality, 10)
    gt_mu, gt_cov = calculate_activation_statistics(motion_annotation_np)
    mu, cov = calculate_activation_statistics(motion_pred_np)

    diversity_times = min(300, motion_annotation_np.shape[0])
    diversity_real = calculate_diversity(motion_annotation_np, diversity_times)
    diversity = calculate_diversity(motion_pred_np, diversity_times)

    R_precision_real = R_precision_real / nb_sample
    R_precision = R_precision / nb_sample

    matching_score_real = matching_score_real / nb_sample
    matching_score_pred = matching_score_pred / nb_sample

    fid = calculate_frechet_distance(gt_mu, gt_cov, mu, cov)

    msg = f"--> \t Eva. Repeat {repeat_id} :, FID. {fid:.4f}, " \
          f"Diversity Real. {diversity_real:.4f}, Diversity. {diversity:.4f}, " \
          f"R_precision_real. {R_precision_real}, R_precision. {R_precision}, " \
          f"matching_score_real. {matching_score_real:.4f}, matching_score_pred. {matching_score_pred:.4f}," \
          f"multimodality. {multimodality:.4f}"
    print(msg)
    
    # 返回统计信息
    return fid, diversity, R_precision, matching_score_pred, multimodality, repeat_stats


if __name__ == '__main__':
    parser = EvalT2MOptions()
    opt = parser.parse()
    fixseed(opt.seed)

    opt.device = torch.device("cpu" if opt.gpu_id == -1 else "cuda:" + str(opt.gpu_id))
    torch.autograd.set_detect_anomaly(True)

    dim_pose = 251 if opt.dataset_name == 'kit' else 263

    root_dir = pjoin(opt.checkpoints_dir, opt.dataset_name, opt.name)
    model_dir = pjoin(root_dir, 'model')
    out_dir = pjoin(root_dir, 'eval')
    os.makedirs(out_dir, exist_ok=True)

    # 创建保存样本的目录
    sample_root_dir = pjoin(root_dir, 'samples')
    os.makedirs(sample_root_dir, exist_ok=True)

    out_path = pjoin(out_dir, f"{opt.ext}.log")
    f = open(out_path, 'w')

    model_opt_path = pjoin(root_dir, 'opt.txt')
    model_opt = get_opt(model_opt_path, device=opt.device)
    clip_version = 'ViT-B/32'

    vq_opt_path = pjoin(opt.checkpoints_dir, opt.dataset_name, model_opt.vq_name, 'opt.txt')
    vq_opt = get_opt(vq_opt_path, device=opt.device)
    vq_model, vq_opt = load_vq_model(vq_opt)

    model_opt.num_tokens = vq_opt.nb_code
    model_opt.num_quantizers = vq_opt.num_quantizers
    model_opt.code_dim = vq_opt.code_dim

    res_opt_path = pjoin(opt.checkpoints_dir, opt.dataset_name, opt.res_name, 'opt.txt')
    res_opt = get_opt(res_opt_path, device=opt.device)
    res_model = load_res_model(res_opt)

    assert res_opt.vq_name == model_opt.vq_name

    dataset_opt_path = 'checkpoints/kit/Comp_v6_KLD005/opt.txt' if opt.dataset_name == 'kit' \
        else 'checkpoints/t2m/Comp_v6_KLD005/opt.txt'

    wrapper_opt = get_opt(dataset_opt_path, torch.device('cuda'))
    eval_wrapper = EvaluatorModelWrapper(wrapper_opt)

    opt.nb_joints = 21 if opt.dataset_name == 'kit' else 22
    eval_val_loader, _ = get_dataset_motion_loader(dataset_opt_path, 32, 'test', device=opt.device)

    # 加载mean和std
    vq_meta_dir = pjoin(opt.checkpoints_dir, opt.dataset_name, vq_opt.name, 'meta')
    if os.path.exists(vq_meta_dir):
        mean = np.load(pjoin(vq_meta_dir, "mean.npy"))
        std = np.load(pjoin(vq_meta_dir, "std.npy"))
        print(f"Loaded mean/std from {vq_meta_dir}")
    else:
        print("Warning: mean/std not found")
        mean = None
        std = None

    for file in os.listdir(model_dir):
        if opt.which_epoch != "all" and opt.which_epoch not in file:
            continue
        print('loading checkpoint {}'.format(file))
        t2m_transformer = load_trans_model(model_opt, file)
        t2m_transformer.eval()
        vq_model.eval()
        res_model.eval()

        t2m_transformer.to(opt.device)
        vq_model.to(opt.device)
        res_model.to(opt.device)

        fid = []
        div = []
        top1 = []
        top2 = []
        top3 = []
        matching = []
        mm = []

        repeat_time = 1
        
        checkpoint_name = file.replace('.tar', '')
        checkpoint_sample_dir = pjoin(sample_root_dir, checkpoint_name)
        os.makedirs(checkpoint_sample_dir, exist_ok=True)

        # 存储所有重复的所有样本统计
        all_samples_stats = []

        for i in range(repeat_time):
            with torch.no_grad():
                # 只保存第一次和最后一次的可视化
                # save_samples = (i == 0 or i == repeat_time - 1)
                save_samples = True

                repeat_sample_dir = pjoin(checkpoint_sample_dir, f"repeat_{i}") if save_samples else None
                if save_samples:
                    os.makedirs(repeat_sample_dir, exist_ok=True)
                
                best_fid, best_div, Rprecision, best_matching, best_mm, repeat_stats = \
                    evaluation_mask_transformer_test_plus_res(eval_val_loader, vq_model, res_model, t2m_transformer,
                                          i, eval_wrapper=eval_wrapper,
                                          time_steps=opt.time_steps, cond_scale=opt.cond_scale,
                                          temperature=opt.temperature, topkr=opt.topkr,
                                          force_mask=opt.force_mask, cal_mm=True,
                                          save_samples=save_samples,
                                          sample_dir=repeat_sample_dir if save_samples else None,
                                          dataset_name=opt.dataset_name,
                                          mean=mean,
                                          std=std)
                
                # 收集所有重复的统计信息
                if len(repeat_stats) > 0:
                    all_samples_stats.extend(repeat_stats)
                    
            fid.append(best_fid)
            div.append(best_div)
            top1.append(Rprecision[0])
            top2.append(Rprecision[1])
            top3.append(Rprecision[2])
            matching.append(best_matching)
            mm.append(best_mm)

        # ====== 最终汇总统计（方案2：所有重复的所有样本） ======
        # ====== 最终汇总统计（方案2：所有重复的所有样本） ======
        if len(all_samples_stats) > 0:
            # 二阶差分统计
            gt_vars_2 = [s['gt_var_2'] for s in all_samples_stats]
            pred_vars_2 = [s['pred_var_2'] for s in all_samples_stats]
            diffs_2 = [s['diff_2'] for s in all_samples_stats]
            
            # 三阶差分统计
            gt_vars_3 = [s['gt_var_3'] for s in all_samples_stats]
            pred_vars_3 = [s['pred_var_3'] for s in all_samples_stats]
            diffs_3 = [s['diff_3'] for s in all_samples_stats]
            
            # 计算统计量
            gt_mean_2 = np.mean(gt_vars_2)
            gt_std_2 = np.std(gt_vars_2)
            pred_mean_2 = np.mean(pred_vars_2)
            pred_std_2 = np.std(pred_vars_2)
            diff_mean_2 = np.mean(diffs_2)
            diff_std_2 = np.std(diffs_2)
            
            gt_mean_3 = np.mean(gt_vars_3)
            gt_std_3 = np.std(gt_vars_3)
            pred_mean_3 = np.mean(pred_vars_3)
            pred_std_3 = np.std(pred_vars_3)
            diff_mean_3 = np.mean(diffs_3)
            diff_std_3 = np.std(diffs_3)
            
            print("\n" + "=" * 80)
            print("📊 最终汇总统计 (基于所有重复的所有样本)")
            print("=" * 80)
            
            print("\n🔹 二阶差分 (加速度方差):")
            print(f"  总样本数: {len(all_samples_stats)}")
            print(f"  GT 方差:     mean={gt_mean_2:.6f}, std={gt_std_2:.6f}")
            print(f"  Recon 方差:  mean={pred_mean_2:.6f}, std={pred_std_2:.6f}")
            print(f"  平均差异:    {diff_mean_2:.6f} (Recon - GT)")
            avg_diff_2 = diff_mean_2
            if avg_diff_2 < 0:
                print(f"  ✅ Recon 方差 < GT 方差 (平均降低 {abs(avg_diff_2):.6f})")
            else:
                print(f"  ⚠️  Recon 方差 > GT 方差 (平均增加 {avg_diff_2:.6f})")
            
            print("\n🔹 三阶差分 (加加速度方差 / Jerk):")
            print(f"  总样本数: {len(all_samples_stats)}")
            print(f"  GT 方差:     mean={gt_mean_3:.6f}, std={gt_std_3:.6f}")
            print(f"  Recon 方差:  mean={pred_mean_3:.6f}, std={pred_std_3:.6f}")
            print(f"  平均差异:    {diff_mean_3:.6f} (Recon - GT)")
            avg_diff_3 = diff_mean_3
            if avg_diff_3 < 0:
                print(f"  ✅ Recon 方差 < GT 方差 (平均降低 {abs(avg_diff_3):.6f})")
            else:
                print(f"  ⚠️  Recon 方差 > GT 方差 (平均增加 {avg_diff_3:.6f})")
            
            # ====== 保存详细的汇总统计到CSV ======
            # 1. 保存二阶差分详细统计
            final_csv_2 = pjoin(checkpoint_sample_dir, "final_variance_order2_all_repeats.csv")
            with open(final_csv_2, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=['sample_name', 'gt_var', 'recon_var', 'diff', 'repeat_id'])
                writer.writeheader()
                for s in all_samples_stats:
                    repeat_id_str = s.get('repeat_id', 'unknown')
                    writer.writerow({
                        'sample_name': s['sample_name'],
                        'gt_var': s['gt_var_2'],
                        'recon_var': s['pred_var_2'],
                        'diff': s['diff_2'],
                        'repeat_id': repeat_id_str
                    })
            print(f"\n✅ 最终二阶差分详细CSV已保存: {final_csv_2}")
            
            # 2. 保存三阶差分详细统计
            final_csv_3 = pjoin(checkpoint_sample_dir, "final_variance_order3_all_repeats.csv")
            with open(final_csv_3, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=['sample_name', 'gt_var', 'recon_var', 'diff', 'repeat_id'])
                writer.writeheader()
                for s in all_samples_stats:
                    repeat_id_str = s.get('repeat_id', 'unknown')
                    writer.writerow({
                        'sample_name': s['sample_name'],
                        'gt_var': s['gt_var_3'],
                        'recon_var': s['pred_var_3'],
                        'diff': s['diff_3'],
                        'repeat_id': repeat_id_str
                    })
            print(f"✅ 最终三阶差分详细CSV已保存: {final_csv_3}")
            
            # 3. 保存汇总统计到CSV（新增）
            summary_csv_path = pjoin(checkpoint_sample_dir, "variance_summary_statistics.csv")
            with open(summary_csv_path, 'w', newline='', encoding='utf-8') as csvfile:
                fieldnames = [
                    'order', 'total_samples', 
                    'gt_mean', 'gt_std', 
                    'recon_mean', 'recon_std', 
                    'diff_mean', 'diff_std',
                    'diff_interpretation'
                ]
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                
                # 二阶差分统计
                interpretation_2 = f"Recon {'<' if diff_mean_2 < 0 else '>'} GT (difference: {abs(diff_mean_2):.6f})"
                writer.writerow({
                    'order': '2nd (acceleration)',
                    'total_samples': len(all_samples_stats),
                    'gt_mean': gt_mean_2,
                    'gt_std': gt_std_2,
                    'recon_mean': pred_mean_2,
                    'recon_std': pred_std_2,
                    'diff_mean': diff_mean_2,
                    'diff_std': diff_std_2,
                    'diff_interpretation': interpretation_2
                })
                
                # 三阶差分统计
                interpretation_3 = f"Recon {'<' if diff_mean_3 < 0 else '>'} GT (difference: {abs(diff_mean_3):.6f})"
                writer.writerow({
                    'order': '3rd (jerk)',
                    'total_samples': len(all_samples_stats),
                    'gt_mean': gt_mean_3,
                    'gt_std': gt_std_3,
                    'recon_mean': pred_mean_3,
                    'recon_std': pred_std_3,
                    'diff_mean': diff_mean_3,
                    'diff_std': diff_std_3,
                    'diff_interpretation': interpretation_3
                })
            print(f"✅ 汇总统计CSV已保存: {summary_csv_path}")
            
            # 4. 保存文本格式的汇总统计（保留原有的txt文件，但增加更详细的统计）
            summary_path = pjoin(checkpoint_sample_dir, "variance_summary_all_repeats.txt")
            with open(summary_path, 'w', encoding='utf-8') as txtf:
                txtf.write("=" * 80 + "\n")
                txtf.write("📊 最终汇总统计 (基于所有重复的所有样本)\n")
                txtf.write("=" * 80 + "\n\n")
                txtf.write(f"总样本数: {len(all_samples_stats)}\n\n")
                
                txtf.write("🔹 二阶差分 (加速度方差):\n")
                txtf.write(f"  GT 方差:     mean={gt_mean_2:.6f}, std={gt_std_2:.6f}\n")
                txtf.write(f"  Recon 方差:  mean={pred_mean_2:.6f}, std={pred_std_2:.6f}\n")
                txtf.write(f"  平均差异:    {diff_mean_2:.6f} (Recon - GT)\n")
                txtf.write(f"  差异标准差:  {diff_std_2:.6f}\n")
                if diff_mean_2 < 0:
                    txtf.write(f"  ✅ Recon 方差 < GT 方差 (平均降低 {abs(diff_mean_2):.6f})\n\n")
                else:
                    txtf.write(f"  ⚠️  Recon 方差 > GT 方差 (平均增加 {diff_mean_2:.6f})\n\n")
                
                txtf.write("🔹 三阶差分 (加加速度方差 / Jerk):\n")
                txtf.write(f"  GT 方差:     mean={gt_mean_3:.6f}, std={gt_std_3:.6f}\n")
                txtf.write(f"  Recon 方差:  mean={pred_mean_3:.6f}, std={pred_std_3:.6f}\n")
                txtf.write(f"  平均差异:    {diff_mean_3:.6f} (Recon - GT)\n")
                txtf.write(f"  差异标准差:  {diff_std_3:.6f}\n")
                if diff_mean_3 < 0:
                    txtf.write(f"  ✅ Recon 方差 < GT 方差 (平均降低 {abs(diff_mean_3):.6f})\n")
                else:
                    txtf.write(f"  ⚠️  Recon 方差 > GT 方差 (平均增加 {diff_mean_3:.6f})\n")
                txtf.write("=" * 80 + "\n")
            
            print(f"✅ 汇总统计文本已保存: {summary_path}")

        # 原有的评估指标输出
        fid = np.array(fid)
        div = np.array(div)
        top1 = np.array(top1)
        top2 = np.array(top2)
        top3 = np.array(top3)
        matching = np.array(matching)
        mm = np.array(mm)

        print(f'{file} final result:')
        print(f'{file} final result:', file=f, flush=True)

        msg_final = f"\tFID: {np.mean(fid):.3f}, conf. {np.std(fid) * 1.96 / np.sqrt(repeat_time):.3f}\n" \
                    f"\tDiversity: {np.mean(div):.3f}, conf. {np.std(div) * 1.96 / np.sqrt(repeat_time):.3f}\n" \
                    f"\tTOP1: {np.mean(top1):.3f}, conf. {np.std(top1) * 1.96 / np.sqrt(repeat_time):.3f}, TOP2. {np.mean(top2):.3f}, conf. {np.std(top2) * 1.96 / np.sqrt(repeat_time):.3f}, TOP3. {np.mean(top3):.3f}, conf. {np.std(top3) * 1.96 / np.sqrt(repeat_time):.3f}\n" \
                    f"\tMatching: {np.mean(matching):.3f}, conf. {np.std(matching) * 1.96 / np.sqrt(repeat_time):.3f}\n" \
                    f"\tMultimodality:{np.mean(mm):.3f}, conf.{np.std(mm) * 1.96 / np.sqrt(repeat_time):.3f}\n\n"
        print(msg_final)
        print(msg_final, file=f, flush=True)

    f.close()
    '''.
   
    '''

    '''.
nohup python test_t2m_vis_k.py --res_name tres_nlayer8_ld384_ff1024_rvq6ns_cdp0.2_sw_k --dataset_name kit --name t2m_nlayer8_nhead6_ld384_ff1024_cdp0.1_rvq6ns_k  --gpu_id 0 --cond_scale 2 --time_steps 10 --ext evaluation123>test_t2m_vis_k.log 2>&1 &

   
    '''
