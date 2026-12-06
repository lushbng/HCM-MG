import os
import sys
import numpy as np
import torch
from tqdm import tqdm
from visualization.joints2bvh import Joint2BVHConvertor
from utils.plot_script import plot_3d_motion
from utils.paramUtil import t2m_kinematic_chain, kit_kinematic_chain
from utils.motion_process import recover_from_ric

# ============================================================
# 配置
# ============================================================
# 只需要修改这一个路径！
SAMPLE_ROOT = "checkpoints/kit/rvq_my_k2/samples_all_train/net_best_fid/repeat_0/compare"

DATASET_NAME = 'kit'  # 't2m' 或 'kit'
FPS = 30
SHOW_GROUND = False   # 不显示地面

# ============================================================


def generate_video_no_ground(
    motion_npy_path,
    output_mp4_path,
    caption="",
    dataset_name='t2m',
    fps=30,
    show_ground=False,
    radius=4,
):
    """
    从 npy 文件生成无地面的 MP4 视频
    """
    if not os.path.exists(motion_npy_path):
        print(f"⚠️ 文件不存在: {motion_npy_path}")
        return False
    
    # 加载数据
    motion = np.load(motion_npy_path)
    print(f"  📦 数据形状: {motion.shape}")
    
    joint_positions = None
    
    # ========== 判断数据类型 ==========
    # 1. T2M 关节位置 (frames, 22, 3)
    if motion.ndim == 3 and motion.shape[1] == 22 and motion.shape[2] == 3:
        joint_positions = motion
        print(f"  ✅ T2M 关节位置数据: {motion.shape}")
    
    # 2. KIT 关节位置 (frames, 21, 3)
    elif motion.ndim == 3 and motion.shape[1] == 21 and motion.shape[2] == 3:
        joint_positions = motion
        print(f"  ✅ KIT 关节位置数据: {motion.shape}")
        
        # KIT 只有21个关节，需要填充到22个以便可视化
        if dataset_name == 'kit':
            print(f"  🔧 KIT: 将21个关节填充到22个用于可视化")
            joint_positions_padded = np.zeros((joint_positions.shape[0], 22, 3))
            joint_positions_padded[:, :21, :] = joint_positions
            joint_positions = joint_positions_padded
            print(f"  ✅ 填充后: {joint_positions.shape}")
    
    # 3. 其他3D格式 (frames, joints, 3)
    elif motion.ndim == 3 and motion.shape[2] == 3:
        joint_positions = motion
        print(f"  ✅ 通用关节位置数据: {motion.shape}")
        
        # 如果是21个关节，填充到22个
        if motion.shape[1] == 21 and dataset_name == 'kit':
            print(f"  🔧 KIT: 将21个关节填充到22个用于可视化")
            joint_positions_padded = np.zeros((joint_positions.shape[0], 22, 3))
            joint_positions_padded[:, :21, :] = joint_positions
            joint_positions = joint_positions_padded
            print(f"  ✅ 填充后: {joint_positions.shape}")
    
    # 4. T2M 原始特征 (frames, 263)
    elif motion.ndim == 2 and motion.shape[1] == 263:
        print(f"  📦 T2M 原始特征数据: {motion.shape}")
        
        sample_dir = os.path.dirname(motion_npy_path)
        checkpoint_dir = os.path.dirname(os.path.dirname(os.path.dirname(sample_dir)))
        meta_dir = os.path.join(checkpoint_dir, 'meta')
        
        if not os.path.exists(meta_dir):
            print(f"  ⚠️ 找不到 meta 目录: {meta_dir}")
            return False
        
        mean = np.load(os.path.join(meta_dir, "mean.npy"))
        std = np.load(os.path.join(meta_dir, "std.npy"))
        
        motion = motion * std + mean
        nb_joints = 22 if dataset_name == 't2m' else 21
        joint_positions = recover_from_ric(
            torch.from_numpy(motion).float(),
            nb_joints,
        ).numpy()
        print(f"  ✅ 已恢复关节位置: {joint_positions.shape}")
    
    # 5. KIT 原始特征 (frames, 251)
    elif motion.ndim == 2 and motion.shape[1] == 251:
        print(f"  📦 KIT 原始特征数据: {motion.shape}")
        
        sample_dir = os.path.dirname(motion_npy_path)
        checkpoint_dir = os.path.dirname(os.path.dirname(os.path.dirname(sample_dir)))
        meta_dir = os.path.join(checkpoint_dir, 'meta')
        
        if not os.path.exists(meta_dir):
            print(f"  ⚠️ 找不到 meta 目录: {meta_dir}")
            return False
        
        mean = np.load(os.path.join(meta_dir, "mean.npy"))
        std = np.load(os.path.join(meta_dir, "std.npy"))
        motion = motion * std + mean
        nb_joints = 21
        joint_positions = recover_from_ric(
            torch.from_numpy(motion).float(),
            nb_joints,
        ).numpy()
        print(f"  ✅ 已恢复关节位置: {joint_positions.shape}")
        
        # KIT 填充到22个关节
        if dataset_name == 'kit':
            print(f"  🔧 KIT: 将21个关节填充到22个用于可视化")
            joint_positions_padded = np.zeros((joint_positions.shape[0], 22, 3))
            joint_positions_padded[:, :21, :] = joint_positions
            joint_positions = joint_positions_padded
            print(f"  ✅ 填充后: {joint_positions.shape}")
    
    else:
        print(f"  ❌ 不支持的数据格式: {motion.shape}")
        return False
    
    # 确保 joint_positions 不为 None
    if joint_positions is None:
        print(f"  ❌ 未能解析数据")
        return False
    
    # 确保是 (frames, joints, 3) 格式
    if joint_positions.ndim == 3 and joint_positions.shape[2] != 3:
        print(f"  ⚠️ 数据格式异常，尝试转置: {joint_positions.shape}")
        if joint_positions.shape[1] == 3:
            joint_positions = joint_positions.transpose(0, 2, 1)
        else:
            print(f"  ❌ 无法处理的数据格式: {joint_positions.shape}")
            return False
    
    print(f"  ✅ 最终数据格式: {joint_positions.shape}")

    # 选择参数
    if dataset_name == 'kit':
        kinematic_chain = kit_kinematic_chain
        radius = 240 * 8
    else:  # t2m
        kinematic_chain = t2m_kinematic_chain
        radius = 4
    
    try:
        # 生成视频（不显示地面）
        plot_3d_motion(
            output_mp4_path,
            kinematic_chain,
            joint_positions,
            title=caption,
            fps=fps,
            radius=radius,
            show_ground=show_ground,
            show_traj=False,
        )
        print(f"  ✅ 视频已保存: {output_mp4_path}")
        return True
    except TypeError as e:
        # 如果 plot_3d_motion 不支持 show_ground 参数
        print(f"  ⚠️ plot_3d_motion 不支持 show_ground 参数，尝试不使用")
        try:
            plot_3d_motion(
                output_mp4_path,
                kinematic_chain,
                joint_positions,
                title=caption,
                fps=fps,
                radius=radius,
            )
            print(f"  ✅ 视频已保存: {output_mp4_path}")
            return True
        except Exception as e2:
            print(f"  ❌ 生成视频失败: {e2}")
            return False
    except Exception as e:
        print(f"  ❌ 生成视频失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def process_sample(sample_dir, dataset_name='t2m', fps=30, show_ground=False):
    """
    处理单个样本，生成 gt_noground.mp4 和 recon_noground.mp4
    """
    sample_name = os.path.basename(sample_dir)
    
    # 检查必要文件
    gt_npy = os.path.join(sample_dir, "gt.npy")
    recon_npy = os.path.join(sample_dir, "recon.npy")
    caption_txt = os.path.join(sample_dir, "caption.txt")
    
    if not os.path.exists(gt_npy):
        # 尝试查找其他可能的 gt 文件
        npy_files = [f for f in os.listdir(sample_dir) if f.endswith('.npy')]
        for f in npy_files:
            if 'gt' in f.lower():
                gt_npy = os.path.join(sample_dir, f)
                break
    
    if not os.path.exists(recon_npy):
        npy_files = [f for f in os.listdir(sample_dir) if f.endswith('.npy')]
        for f in npy_files:
            if 'recon' in f.lower() or 'gen' in f.lower():
                recon_npy = os.path.join(sample_dir, f)
                break
    
    if not os.path.exists(gt_npy):
        print(f"  ⚠️ 跳过 {sample_name}: 没有 gt.npy 或类似文件")
        return False
    if not os.path.exists(recon_npy):
        print(f"  ⚠️ 跳过 {sample_name}: 没有 recon.npy 或类似文件")
        return False
    
    # 读取 caption
    caption = ""
    if os.path.exists(caption_txt):
        with open(caption_txt, 'r', encoding='utf-8') as f:
            caption = f.read().strip()
    
    # 生成 GT 无地面视频
    gt_output = os.path.join(sample_dir, "gt_noground.mp4")
    print(f"\n📹 处理 {sample_name} - GT")
    success = generate_video_no_ground(
        gt_npy,
        gt_output,
        caption="GT\n" + caption,
        dataset_name=dataset_name,
        fps=fps,
        show_ground=show_ground,
    )
    if not success:
        print(f"  ❌ GT 视频生成失败")
        return False
    
    # 生成 Recon 无地面视频
    recon_output = os.path.join(sample_dir, "recon_noground.mp4")
    print(f"\n📹 处理 {sample_name} - Recon")
    success = generate_video_no_ground(
        recon_npy,
        recon_output,
        caption="Reconstruction\n" + caption,
        dataset_name=dataset_name,
        fps=fps,
        show_ground=show_ground,
    )
    if not success:
        print(f"  ❌ Recon 视频生成失败")
        return False
    
    return True


def main():
    """
    主函数：批量处理所有样本
    """
    print("=" * 80)
    print("🚀 批量生成无地面视频")
    print("=" * 80)
    print(f"📁 样本根目录: {SAMPLE_ROOT}")
    print(f"📊 数据集: {DATASET_NAME}")
    print(f"🎬 FPS: {FPS}")
    print(f"🟫 显示地面: {SHOW_GROUND}")
    print("=" * 80)
    
    if not os.path.exists(SAMPLE_ROOT):
        print(f"❌ 错误: 路径不存在: {SAMPLE_ROOT}")
        sys.exit(1)
    
    # 获取所有样本目录
    sample_dirs = [
        os.path.join(SAMPLE_ROOT, d)
        for d in os.listdir(SAMPLE_ROOT)
        if os.path.isdir(os.path.join(SAMPLE_ROOT, d)) and d.startswith("sample_")
    ]
    sample_dirs.sort()
    
    print(f"\n📊 找到 {len(sample_dirs)} 个样本\n")
    
    # 统计
    success_count = 0
    fail_count = 0
    
    for sample_dir in tqdm(sample_dirs, desc="处理样本"):
        sample_name = os.path.basename(sample_dir)
        
        try:
            if process_sample(sample_dir, DATASET_NAME, FPS, SHOW_GROUND):
                success_count += 1
            else:
                fail_count += 1
        except Exception as e:
            print(f"❌ 处理 {sample_name} 失败: {e}")
            import traceback
            traceback.print_exc()
            fail_count += 1
    
    # 输出统计
    print("\n" + "=" * 80)
    print("📊 处理完成!")
    print(f"  ✅ 成功: {success_count}")
    print(f"  ❌ 失败: {fail_count}")
    print("=" * 80)


if __name__ == "__main__":
    main()