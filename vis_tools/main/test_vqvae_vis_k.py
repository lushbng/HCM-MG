import sys
import os
from os.path import join as pjoin
import torch
import numpy as np
from models.vq.model import RVQVAE
from options.vq_option import arg_parse
from motion_loaders.dataset_motion_loader import get_dataset_motion_loader
import utils.eval_t2m as eval_t2m
from utils.get_opt import get_opt
from models.t2m_eval_wrapper import EvaluatorModelWrapper
from visualization.joints2bvh import Joint2BVHConvertor
from utils.motion_process import recover_from_ric
from utils.plot_script import plot_3d_motion
from utils.paramUtil import t2m_kinematic_chain, kit_kinematic_chain
import warnings
import csv
warnings.filterwarnings('ignore')

def load_vq_model(vq_opt, which_epoch):
    vq_model = RVQVAE(vq_opt,
                dim_pose,
                vq_opt.nb_code,
                vq_opt.code_dim,
                vq_opt.code_dim,
                vq_opt.down_t,
                vq_opt.stride_t,
                vq_opt.width,
                vq_opt.depth,
                vq_opt.dilation_growth_rate,
                vq_opt.vq_act,
                vq_opt.vq_norm)
    ckpt = torch.load(pjoin(vq_opt.checkpoints_dir, vq_opt.dataset_name, vq_opt.name, 'model', which_epoch),
                            map_location='cpu')
    model_key = 'vq_model' if 'vq_model' in ckpt else 'net'
    vq_model.load_state_dict(ckpt[model_key])
    vq_epoch = ckpt['ep'] if 'ep' in ckpt else -1
    print(f'Loading VQ Model {vq_opt.name} Completed!, Epoch {vq_epoch}')
    return vq_model, vq_epoch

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

def inv_transform(motion, mean, std):
    """反归一化"""
    return motion * std + mean

def save_sample_data(gt_motion, recon_motion, caption, sample_dir, dataset_name, mean, std, fps=30):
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
            is_kit = True
        else:  # t2m
            kinematic_chain = t2m_kinematic_chain
            radius = 4
            nb_joints = 22
            is_kit = False
        
        # 反归一化
        gt_motion = inv_transform(gt_motion, mean, std)
        recon_motion = inv_transform(recon_motion, mean, std)
        
        # 保存反归一化后的运动数据
        gt_motion_npy = pjoin(sample_dir, "gt_motion.npy")
        recon_motion_npy = pjoin(sample_dir, "recon_motion.npy")
        np.save(gt_motion_npy, gt_motion)
        np.save(recon_motion_npy, recon_motion)
        
        # 计算二阶和三阶方差
        gt_var_2 = compute_jerk_variance(gt_motion, diff_order=2)
        recon_var_2 = compute_jerk_variance(recon_motion, diff_order=2)
        gt_var_3 = compute_jerk_variance(gt_motion, diff_order=3)
        recon_var_3 = compute_jerk_variance(recon_motion, diff_order=3)
        
        # 恢复关节位置
        gt_joint = recover_from_ric(
            torch.from_numpy(gt_motion).float(),
            nb_joints,
        ).numpy()
        
        recon_joint = recover_from_ric(
            torch.from_numpy(recon_motion).float(),
            nb_joints,
        ).numpy()
        
        # 保存npy (关节位置)
        np.save(gt_npy, gt_joint)
        np.save(recon_npy, recon_joint)
        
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
            f.write(f"  Recon:  {recon_var_2:.6f}\n")
            f.write(f"  Diff:   {recon_var_2 - gt_var_2:.6f}\n\n")
            f.write("三阶差分 (加加速度方差 / Jerk):\n")
            f.write(f"  GT:     {gt_var_3:.6f}\n")
            f.write(f"  Recon:  {recon_var_3:.6f}\n")
            f.write(f"  Diff:   {recon_var_3 - gt_var_3:.6f}\n")
            f.write("\n" + "=" * 60 + "\n")
        
        # ========== 关键修改：处理KIT数据集的关节数量问题 ==========
        # 创建BVH转换器
        converter = Joint2BVHConvertor()
        
        # 如果是KIT数据集，需要将21个关节填充到22个
        if is_kit:
            print(f"KIT dataset detected: padding from 21 to 22 joints for BVH conversion")
            
            # 创建一个零填充的22关节数组
            # KIT的21个关节放在前21个位置，第22个关节（索引21）设为0
            gt_joint_padded = np.zeros((gt_joint.shape[0], 22, 3))
            gt_joint_padded[:, :21, :] = gt_joint  # 复制21个关节
            
            recon_joint_padded = np.zeros((recon_joint.shape[0], 22, 3))
            recon_joint_padded[:, :21, :] = recon_joint
            
            # 保存BVH（使用填充后的22关节数据）
            _, gt_joint_ik = converter.convert(
                gt_joint_padded,
                filename=gt_bvh,
                iterations=100,
                foot_ik=False,
            )
            
            _, recon_joint_ik = converter.convert(
                recon_joint_padded,
                filename=recon_bvh,
                iterations=100,
                foot_ik=False,
            )
            
            # 保存视频（使用填充后的数据）
            plot_3d_motion(
                gt_video,
                kinematic_chain,
                gt_joint_padded,
                title="GT\n" + caption,
                fps=fps,
                radius=radius,
            )
            
            plot_3d_motion(
                recon_video,
                kinematic_chain,
                recon_joint_padded,
                title="Reconstruction\n" + caption,
                fps=fps,
                radius=radius,
            )
        else:
            # T2M数据集直接转换（22个关节）
            _, gt_joint_ik = converter.convert(
                gt_joint,
                filename=gt_bvh,
                iterations=100,
                foot_ik=False,
            )
            
            _, recon_joint_ik = converter.convert(
                recon_joint,
                filename=recon_bvh,
                iterations=100,
                foot_ik=False,
            )
            
            # 保存视频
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
                recon_joint,
                title="Reconstruction\n" + caption,
                fps=fps,
                radius=radius,
            )
        
        print(f"Saved sample to {sample_dir}")
        
        # 返回统计信息
        return {
            'gt_var_2': gt_var_2,
            'recon_var_2': recon_var_2,
            'gt_var_3': gt_var_3,
            'recon_var_3': recon_var_3,
            'diff_2': recon_var_2 - gt_var_2,
            'diff_3': recon_var_3 - gt_var_3
        }
        
    except Exception as e:
        print(f"Error saving sample {sample_dir}: {e}")
        import traceback
        traceback.print_exc()
        return None
@torch.no_grad()
def evaluation_vqvae_with_vis(val_loader, vq_model, repeat_id, eval_wrapper, num_joint, 
                               save_samples=False, sample_dir=None, dataset_name='t2m', 
                               mean=None, std=None):
    """
    VQVAE评估函数，支持可视化保存
    """
    # 辅助函数：将各种类型的值转换为Python标量
    def to_scalar(value):
        if isinstance(value, np.ndarray):
            if value.size == 1:
                return value.item()
            else:
                return float(np.mean(value))
        elif isinstance(value, torch.Tensor):
            if value.numel() == 1:
                return value.item()
            else:
                return float(value.mean().item())
        else:
            try:
                return float(value)
            except (TypeError, ValueError):
                return value
    
    vq_model.eval()
    
    motion_annotation_list = []
    motion_pred_list = []
    R_precision_real = 0
    R_precision = 0
    matching_score_real = 0
    matching_score_pred = 0
    
    nb_sample = 0
    sample_counter = 0
    repeat_stats = []
    
    for i, batch in enumerate(val_loader):
        word_embeddings, pos_one_hots, clip_text, sent_len, pose, m_length, token = batch
        m_length = m_length.cuda()
        bs, seq = pose.shape[:2]
        
        # 获取文本描述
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
        
        # VQVAE编码解码
        pose = pose.cuda().float()
        
        # encode返回元组 (code_idx, all_codes)，我们只需要code_idx
        code_idx, _ = vq_model.encode(pose)
        
        # 使用解码器重建
        pred_motions = vq_model.forward_decoder(code_idx)
        
        # 获取特征用于评估
        et, em = eval_wrapper.get_co_embeddings(word_embeddings, pos_one_hots, sent_len, pose, m_length)
        et_pred, em_pred = eval_wrapper.get_co_embeddings(word_embeddings, pos_one_hots, sent_len, 
                                                          pred_motions.clone(), m_length)
        
        motion_annotation_list.append(em)
        motion_pred_list.append(em_pred)
        
        # 保存样本
        if save_samples and sample_dir is not None and mean is not None and std is not None:
            gt_motion_np = pose.cpu().numpy()
            recon_motion_np = pred_motions.cpu().numpy()
            
            # 限制保存的样本数量，避免过多
            max_samples_to_save =bs# min(bs, 4)
            for j in range(max_samples_to_save):
                sample_counter += 1
                sample_subdir = pjoin(sample_dir, f"sample_{sample_counter:04d}")
                
                length_j = m_length[j].item()
                length_j = (length_j // 4) * 4
                if length_j == 0:
                    length_j = 4
                
                gt_motion_j = gt_motion_np[j, :length_j]
                recon_motion_j = recon_motion_np[j, :length_j]
                
                caption_j = captions[j] if j < len(captions) else f"sample_{sample_counter}"
                
                stats = save_sample_data(
                    gt_motion_j, 
                    recon_motion_j, 
                    caption_j, 
                    sample_subdir, 
                    dataset_name,
                    mean,
                    std,
                    fps=30
                )
                
                if stats is not None:
                    stats['sample_name'] = f"sample_{sample_counter:04d}"
                    stats['repeat_id'] = f"repeat_{repeat_id}"
                    repeat_stats.append(stats)
        
        # 计算评估指标
        temp_R = calculate_R_precision(et.cpu().numpy(), em.cpu().numpy(), top_k=3, sum_all=True)
        # 确保 temp_R 是标量
        temp_R = to_scalar(temp_R)
        
        temp_match = euclidean_distance_matrix(et.cpu().numpy(), em.cpu().numpy()).trace()
        # 确保 temp_match 是标量
        temp_match = to_scalar(temp_match)
        
        R_precision_real += temp_R
        matching_score_real += temp_match

        temp_R = calculate_R_precision(et_pred.cpu().numpy(), em_pred.cpu().numpy(), top_k=3, sum_all=True)
        # 确保 temp_R 是标量
        temp_R = to_scalar(temp_R)
        
        temp_match = euclidean_distance_matrix(et_pred.cpu().numpy(), em_pred.cpu().numpy()).trace()
        # 确保 temp_match 是标量
        temp_match = to_scalar(temp_match)
        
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
                    'recon_var': s['recon_var_2'],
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
                    'recon_var': s['recon_var_3'],
                    'diff': s['diff_3']
                })
        print(f"✅ 三阶差分CSV已保存: {csv_path_3}")
    
    # 计算最终指标
    if len(motion_annotation_list) > 0 and len(motion_pred_list) > 0:
        motion_annotation_np = torch.cat(motion_annotation_list, dim=0).cpu().numpy()
        motion_pred_np = torch.cat(motion_pred_list, dim=0).cpu().numpy()
        
        gt_mu, gt_cov = calculate_activation_statistics(motion_annotation_np)
        mu, cov = calculate_activation_statistics(motion_pred_np)
        
        diversity_real = calculate_diversity(motion_annotation_np, 300 if nb_sample > 300 else 100)
        diversity = calculate_diversity(motion_pred_np, 300 if nb_sample > 300 else 100)
        
        # 计算平均值
        R_precision_real = to_scalar(R_precision_real) / nb_sample
        R_precision = R_precision / nb_sample  # 保持为数组
        matching_score_real = to_scalar(matching_score_real) / nb_sample
        matching_score_pred = to_scalar(matching_score_pred) / nb_sample
        
        fid = calculate_frechet_distance(gt_mu, gt_cov, mu, cov)
        
        # L1距离
        l1_dist = np.mean(np.abs(motion_annotation_np - motion_pred_np))
        
        # 统一转换为标量（R_precision除外）
        fid = to_scalar(fid)
        diversity_real = to_scalar(diversity_real)
        diversity = to_scalar(diversity)
        R_precision_real = to_scalar(R_precision_real)
        # R_precision 保持为数组格式
        if isinstance(R_precision, np.ndarray):
            if R_precision.size == 1:
                R_precision = np.array([float(R_precision), float(R_precision), float(R_precision)])
            elif R_precision.size != 3:
                # 如果不是3个值，填充或截断
                if R_precision.size < 3:
                    R_precision = np.pad(R_precision, (0, 3 - R_precision.size), constant_values=R_precision[-1] if R_precision.size > 0 else 0.0)
                else:
                    R_precision = R_precision[:3]
        elif isinstance(R_precision, (int, float)):
            R_precision = np.array([float(R_precision), float(R_precision), float(R_precision)])
        else:
            R_precision = np.array([0.0, 0.0, 0.0])
        
        matching_score_real = to_scalar(matching_score_real)
        matching_score_pred = to_scalar(matching_score_pred)
        l1_dist = to_scalar(l1_dist)
        
        msg = f"--> \t Eva. Repeat {repeat_id} :, FID. {fid:.4f}, " \
              f"Diversity Real. {diversity_real:.4f}, Diversity. {diversity:.4f}, " \
              f"R_precision_real. {R_precision_real:.4f}, R_precision. {R_precision[0]:.4f}, {R_precision[1]:.4f}, {R_precision[2]:.4f}, " \
              f"matching_score_real. {matching_score_real:.4f}, matching_score_pred. {matching_score_pred:.4f}, " \
              f"L1_dist. {l1_dist:.4f}"
        print(msg)
    else:
        print(f"Warning: No data in repeat {repeat_id}")
        fid, diversity, R_precision, matching_score_pred, l1_dist = 0.0, 0.0, np.array([0.0, 0.0, 0.0]), 0.0, 0.0
    
    return fid, diversity, R_precision, matching_score_pred, l1_dist, repeat_stats
# 需要导入的辅助函数（从utils.eval_t2m）
from utils.eval_t2m import calculate_R_precision, euclidean_distance_matrix, calculate_activation_statistics, calculate_diversity, calculate_frechet_distance

if __name__ == "__main__":
    ##### ---- Exp dirs ---- #####
    args = arg_parse(False)
    args.device = torch.device("cpu" if args.gpu_id == -1 else "cuda:" + str(args.gpu_id))
    
    # 创建输出目录
    args.out_dir = pjoin(args.checkpoints_dir, args.dataset_name, args.name, 'eval')
    os.makedirs(args.out_dir, exist_ok=True)
    
    # 创建样本保存目录
    sample_root_dir = pjoin(args.checkpoints_dir, args.dataset_name, args.name, 'samples_all')
    os.makedirs(sample_root_dir, exist_ok=True)
    
    f = open(pjoin(args.out_dir, '%s.log'%args.ext), 'w')
    
    dataset_opt_path = 'checkpoints/kit/Comp_v6_KLD005/opt.txt' if args.dataset_name == 'kit' \
                                                        else 'checkpoints/t2m/Comp_v6_KLD005/opt.txt'
    
    wrapper_opt = get_opt(dataset_opt_path, torch.device('cuda'))
    eval_wrapper = EvaluatorModelWrapper(wrapper_opt)
    
    ##### ---- Dataloader ---- #####
    args.nb_joints = 21 if args.dataset_name == 'kit' else 22
    dim_pose = 251 if args.dataset_name == 'kit' else 263
    
    eval_val_loader, _ = get_dataset_motion_loader(dataset_opt_path, 32, 'test', device=args.device)
    print(len(eval_val_loader))
    
    ##### ---- Network ---- #####
    vq_opt_path = pjoin(args.checkpoints_dir, args.dataset_name, args.name, 'opt.txt')
    vq_opt = get_opt(vq_opt_path, device=args.device)
    
    # 加载mean和std
    vq_meta_dir = pjoin(args.checkpoints_dir, args.dataset_name, args.name, 'meta')
    if os.path.exists(vq_meta_dir):
        mean = np.load(pjoin(vq_meta_dir, "mean.npy"))
        std = np.load(pjoin(vq_meta_dir, "std.npy"))
        print(f"Loaded mean/std from {vq_meta_dir}")
    else:
        print("Warning: mean/std not found")
        mean = None
        std = None
    
    model_dir = pjoin(args.checkpoints_dir, args.dataset_name, args.name, 'model')
    
    for file in os.listdir(model_dir):
        if args.which_epoch != "all" and args.which_epoch not in file:
            continue
        
        print(file)
        net, ep = load_vq_model(vq_opt, file)
        net.eval()
        net.cuda()
        
        fid = []
        div = []
        top1 = []
        top2 = []
        top3 = []
        matching = []
        mae = []
        
        repeat_time = 1
        
        # 创建checkpoint对应的样本目录
        checkpoint_name = file.replace('.tar', '')
        checkpoint_sample_dir = pjoin(sample_root_dir, checkpoint_name)
        os.makedirs(checkpoint_sample_dir, exist_ok=True)
        
        # 存储所有重复的所有样本统计
        all_samples_stats = []
        
        for i in range(repeat_time):
            with torch.no_grad():
                # 只保存第一次和最后一次的可视化
                # save_samples = (i == 0 or i == repeat_time - 1)
                save_samples=True
                repeat_sample_dir = pjoin(checkpoint_sample_dir, f"repeat_{i}") if save_samples else None
                if save_samples:
                    os.makedirs(repeat_sample_dir, exist_ok=True)
                
                best_fid, best_div, Rprecision, best_matching, l1_dist, repeat_stats = \
                    evaluation_vqvae_with_vis(eval_val_loader, net, i, 
                                             eval_wrapper=eval_wrapper, 
                                             num_joint=args.nb_joints,
                                             save_samples=save_samples,
                                             sample_dir=repeat_sample_dir if save_samples else None,
                                             dataset_name=args.dataset_name,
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
                mae.append(l1_dist)
        
        # ====== 最终汇总统计 ======
        if len(all_samples_stats) > 0:
            # 二阶差分统计
            gt_vars_2 = [s['gt_var_2'] for s in all_samples_stats]
            recon_vars_2 = [s['recon_var_2'] for s in all_samples_stats]
            diffs_2 = [s['diff_2'] for s in all_samples_stats]
            
            # 三阶差分统计
            gt_vars_3 = [s['gt_var_3'] for s in all_samples_stats]
            recon_vars_3 = [s['recon_var_3'] for s in all_samples_stats]
            diffs_3 = [s['diff_3'] for s in all_samples_stats]
            
            print("\n" + "=" * 80)
            print("📊 最终汇总统计 (基于所有重复的所有样本)")
            print("=" * 80)
            
            print("\n🔹 二阶差分 (加速度方差):")
            print(f"  总样本数: {len(all_samples_stats)}")
            print(f"  GT 方差:     mean={np.mean(gt_vars_2):.6f}, std={np.std(gt_vars_2):.6f}")
            print(f"  Recon 方差:  mean={np.mean(recon_vars_2):.6f}, std={np.std(recon_vars_2):.6f}")
            print(f"  平均差异:    {np.mean(diffs_2):.6f} (Recon - GT)")
            avg_diff_2 = np.mean(diffs_2)
            if avg_diff_2 < 0:
                print(f"  ✅ Recon 方差 < GT 方差 (平均降低 {abs(avg_diff_2):.6f})")
            else:
                print(f"  ⚠️  Recon 方差 > GT 方差 (平均增加 {avg_diff_2:.6f})")
            
            print("\n🔹 三阶差分 (加加速度方差 / Jerk):")
            print(f"  总样本数: {len(all_samples_stats)}")
            print(f"  GT 方差:     mean={np.mean(gt_vars_3):.6f}, std={np.std(gt_vars_3):.6f}")
            print(f"  Recon 方差:  mean={np.mean(recon_vars_3):.6f}, std={np.std(recon_vars_3):.6f}")
            print(f"  平均差异:    {np.mean(diffs_3):.6f} (Recon - GT)")
            avg_diff_3 = np.mean(diffs_3)
            if avg_diff_3 < 0:
                print(f"  ✅ Recon 方差 < GT 方差 (平均降低 {abs(avg_diff_3):.6f})")
            else:
                print(f"  ⚠️  Recon 方差 > GT 方差 (平均增加 {avg_diff_3:.6f})")
            
            # 保存最终汇总统计到CSV
            final_csv_2 = pjoin(checkpoint_sample_dir, "final_variance_order2_all_repeats.csv")
            with open(final_csv_2, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=['sample_name', 'gt_var', 'recon_var', 'diff', 'repeat_id'])
                writer.writeheader()
                for s in all_samples_stats:
                    writer.writerow({
                        'sample_name': s['sample_name'],
                        'gt_var': s['gt_var_2'],
                        'recon_var': s['recon_var_2'],
                        'diff': s['diff_2'],
                        'repeat_id': s.get('repeat_id', 'unknown')
                    })
            print(f"\n✅ 最终二阶差分汇总CSV已保存: {final_csv_2}")
            
            final_csv_3 = pjoin(checkpoint_sample_dir, "final_variance_order3_all_repeats.csv")
            with open(final_csv_3, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=['sample_name', 'gt_var', 'recon_var', 'diff', 'repeat_id'])
                writer.writeheader()
                for s in all_samples_stats:
                    writer.writerow({
                        'sample_name': s['sample_name'],
                        'gt_var': s['gt_var_3'],
                        'recon_var': s['recon_var_3'],
                        'diff': s['diff_3'],
                        'repeat_id': s.get('repeat_id', 'unknown')
                    })
            print(f"✅ 最终三阶差分汇总CSV已保存: {final_csv_3}")
            
            # 保存文本格式的汇总统计
            summary_path = pjoin(checkpoint_sample_dir, "variance_summary_all_repeats.txt")
            with open(summary_path, 'w', encoding='utf-8') as txtf:
                txtf.write("=" * 80 + "\n")
                txtf.write("📊 最终汇总统计 (基于所有重复的所有样本)\n")
                txtf.write("=" * 80 + "\n\n")
                
                txtf.write("🔹 二阶差分 (加速度方差):\n")
                txtf.write(f"  总样本数: {len(all_samples_stats)}\n")
                txtf.write(f"  GT 方差:     mean={np.mean(gt_vars_2):.6f}, std={np.std(gt_vars_2):.6f}\n")
                txtf.write(f"  Recon 方差:  mean={np.mean(recon_vars_2):.6f}, std={np.std(recon_vars_2):.6f}\n")
                txtf.write(f"  平均差异:    {np.mean(diffs_2):.6f} (Recon - GT)\n\n")
                
                txtf.write("🔹 三阶差分 (加加速度方差 / Jerk):\n")
                txtf.write(f"  总样本数: {len(all_samples_stats)}\n")
                txtf.write(f"  GT 方差:     mean={np.mean(gt_vars_3):.6f}, std={np.std(gt_vars_3):.6f}\n")
                txtf.write(f"  Recon 方差:  mean={np.mean(recon_vars_3):.6f}, std={np.std(recon_vars_3):.6f}\n")
                txtf.write(f"  平均差异:    {np.mean(diffs_3):.6f} (Recon - GT)\n")
                txtf.write("=" * 80 + "\n")
            
            print(f"✅ 汇总统计文本已保存: {summary_path}")
        
        # 原有的评估指标输出
        fid = np.array(fid)
        div = np.array(div)
        top1 = np.array(top1)
        top2 = np.array(top2)
        top3 = np.array(top3)
        matching = np.array(matching)
        mae = np.array(mae)
        
        print(f'{file} final result, epoch {ep}')
        print(f'{file} final result, epoch {ep}', file=f, flush=True)
        
        msg_final = f"\tFID: {np.mean(fid):.3f}, conf. {np.std(fid)*1.96/np.sqrt(repeat_time):.3f}\n" \
                    f"\tDiversity: {np.mean(div):.3f}, conf. {np.std(div)*1.96/np.sqrt(repeat_time):.3f}\n" \
                    f"\tTOP1: {np.mean(top1):.3f}, conf. {np.std(top1)*1.96/np.sqrt(repeat_time):.3f}, TOP2. {np.mean(top2):.3f}, conf. {np.std(top2)*1.96/np.sqrt(repeat_time):.3f}, TOP3. {np.mean(top3):.3f}, conf. {np.std(top3)*1.96/np.sqrt(repeat_time):.3f}\n" \
                    f"\tMatching: {np.mean(matching):.3f}, conf. {np.std(matching)*1.96/np.sqrt(repeat_time):.3f}\n" \
                    f"\tMAE:{np.mean(mae):.3f}, conf.{np.std(mae)*1.96/np.sqrt(repeat_time):.3f}\n\n"
        
        print(msg_final)
        print(msg_final, file=f, flush=True)
    
    f.close()
    '''

 nohup python test_vqvae_vis_k.py --gpu_id 1 --name  rvq_nq6_dc512_nc512_noshare_qdp0.2_k --dataset_name kit --ext rvq_nq1111 --which_epoch net_best_fid.tar >test_vqvae_vis_k.log 2>&1 &

    '''
    #修改了data/t2m_dataset.py的Text2MotionDatasetEval ；    #要将motion_loaders/dataset_motion_loader.py shuffer改为false，num_workers=0，drop_last=Fale
