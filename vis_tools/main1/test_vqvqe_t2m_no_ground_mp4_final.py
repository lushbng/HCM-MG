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
# 只需要修改这一个路径！可以是任意包含 compare 或 compare_three 目录的根路径
ROOT_DIR = "checkpoints/t2m/rvq_my1"  # 或 "/home/ubuntu/下载/vis"
ROOT_DIR="/home/ubuntu/图片/4/kit"
DATASET_NAME = 'kit'  # 't2m' 或 'kit'
FPS = 30
SHOW_GROUND = False   # 不显示地面
TARGET_DIRS = ["compare", "compare_three"]  # 自动查找这些目录

# ============================================================


def find_compare_dirs(root_dir, target_dirs):
    """
    递归查找所有包含 target_dirs 中任一名称的目录
    返回: [(compare_dir_path, dir_type), ...]
    """
    found_dirs = []
    
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for target in target_dirs:
            if target in dirnames:
                full_path = os.path.join(dirpath, target)
                # 检查这个目录下是否有 sample_xxx 子目录
                sample_dirs = [
                    d for d in os.listdir(full_path)
                    if os.path.isdir(os.path.join(full_path, d)) and d.startswith("sample_")
                ]
                if sample_dirs:
                    found_dirs.append((full_path, target, len(sample_dirs)))
                    print(f"  📁 找到 {target}: {full_path} ({len(sample_dirs)} 个样本)")
    
    return found_dirs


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
    
    # 判断数据类型 - 更明确的判断
    if motion.ndim == 3:
        # 3D 数据
        if motion.shape[2] == 3:
            # 已经是关节位置 (frames, joints, 3)
            joint_positions = motion
            print(f"  ✅ 关节位置数据 (frames, joints, 3): {motion.shape}")
            
        elif motion.shape[1] == 3:
            # (frames, 3, joints) 需要转置
            joint_positions = motion.transpose(0, 2, 1)
            print(f"  ✅ 关节位置数据 (转置): {joint_positions.shape}")
        else:
            print(f"  ❌ 不支持的3D数据格式: {motion.shape}")
            return False
            
    elif motion.ndim == 2:
        # 2D 数据
        if motion.shape[1] == 263:
            # 原始特征数据 (frames, 263)，需要恢复关节位置
            print(f"  📦 原始特征数据 (263维): {motion.shape}")
            
            # 尝试加载 mean/std
            sample_dir = os.path.dirname(motion_npy_path)
            current = sample_dir
            meta_dir = None
            for _ in range(10):
                parent = os.path.dirname(current)
                if parent == current:
                    break
                test_meta = os.path.join(parent, 'meta')
                if os.path.exists(test_meta):
                    meta_dir = test_meta
                    break
                current = parent
            
            if meta_dir is None:
                test_meta = os.path.join(ROOT_DIR, 'meta')
                if os.path.exists(test_meta):
                    meta_dir = test_meta
                else:
                    print(f"  ⚠️ 找不到 meta 目录")
                    return False
            
            print(f"  📂 使用 meta: {meta_dir}")
            mean = np.load(os.path.join(meta_dir, "mean.npy"))
            std = np.load(os.path.join(meta_dir, "std.npy"))
            
            # 反归一化
            motion = motion * std + mean
            
            # 恢复关节位置
            nb_joints = 22 if dataset_name == 't2m' else 21
            joint_positions = recover_from_ric(
                torch.from_numpy(motion).float(),
                nb_joints,
            ).numpy()
            print(f"  ✅ 已恢复关节位置: {joint_positions.shape}")
            
        elif motion.shape[1] == 21:
            # KIT 数据集 (frames, 21) 或其他格式
            print(f"  📦 KIT 数据 (21维): {motion.shape}")
            # 检查是否已经是关节位置
            # 如果是 (frames, 21, 3) 的某种压缩格式，尝试恢复
            # 这里假设数据是某种编码
            print(f"  ⚠️ 尝试将21维数据转换为关节位置...")
            # 创建一个简单的3D表示
            joint_positions = np.zeros((motion.shape[0], 21, 3))
            # 将21维数据分配到3个维度
            joint_positions[:, :, 0] = motion[:, :7]  # 前7个关节的x坐标
            joint_positions[:, :, 1] = motion[:, 7:14]  # 中间7个关节的y坐标
            joint_positions[:, :, 2] = motion[:, 14:21]  # 后7个关节的z坐标
            print(f"  ✅ 已转换为关节位置: {joint_positions.shape}")
        else:
            print(f"  ❌ 不支持的2D数据格式: {motion.shape}")
            return False
    else:
        print(f"  ❌ 不支持的数据维度: {motion.ndim}")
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
            show_traj=False,  # 不显示蓝色轨迹线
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
            print(f"  ✅ 视频已保存 (但可能仍有地面): {output_mp4_path}")
            return True
        except Exception as e2:
            print(f"  ❌ 生成视频失败: {e2}")
            return False
    except Exception as e:
        print(f"  ❌ 生成视频失败: {e}")
        return False


def process_sample(sample_dir, dataset_name='t2m', fps=30, show_ground=False):
    """
    处理单个样本，生成 gt_noground.mp4 和 recon_noground.mp4
    """
    sample_name = os.path.basename(sample_dir)
    
    # 检查必要文件 - 优先使用 npy 文件
    gt_npy = os.path.join(sample_dir, "gt.npy")
    recon_npy = os.path.join(sample_dir, "recon.npy")
    caption_txt = os.path.join(sample_dir, "caption.txt")
    
    # 如果 npy 不存在，尝试使用 .npy 的其他命名
    if not os.path.exists(gt_npy):
        # 尝试查找任何包含 "gt" 的 npy 文件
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
        return
    if not os.path.exists(recon_npy):
        print(f"  ⚠️ 跳过 {sample_name}: 没有 recon.npy 或类似文件")
        return
    
    # 读取 caption
    caption = ""
    if os.path.exists(caption_txt):
        with open(caption_txt, 'r', encoding='utf-8') as f:
            caption = f.read().strip()
    
    # 生成 GT 无地面视频
    gt_output = os.path.join(sample_dir, "gt_noground.mp4")
    if os.path.exists(gt_output):
        print(f"  ⏭️ GT 视频已存在，跳过: {sample_name}")
    else:
        print(f"\n📹 处理 {sample_name} - GT")
        generate_video_no_ground(
            gt_npy,
            gt_output,
            caption="GT\n" + caption,
            dataset_name=dataset_name,
            fps=fps,
            show_ground=show_ground,
        )
    
    # 生成 Recon 无地面视频
    recon_output = os.path.join(sample_dir, "recon_noground.mp4")
    if os.path.exists(recon_output):
        print(f"  ⏭️ Recon 视频已存在，跳过: {sample_name}")
    else:
        print(f"\n📹 处理 {sample_name} - Recon")
        generate_video_no_ground(
            recon_npy,
            recon_output,
            caption="Reconstruction\n" + caption,
            dataset_name=dataset_name,
            fps=fps,
            show_ground=show_ground,
        )


def main():
    """
    主函数：批量处理所有样本
    """
    print("=" * 80)
    print("🚀 批量生成无地面视频")
    print("=" * 80)
    print(f"📁 根目录: {ROOT_DIR}")
    print(f"📊 数据集: {DATASET_NAME}")
    print(f"🎬 FPS: {FPS}")
    print(f"🟫 显示地面: {SHOW_GROUND}")
    print(f"🎯 目标目录: {TARGET_DIRS}")
    print("=" * 80)
    
    if not os.path.exists(ROOT_DIR):
        print(f"❌ 错误: 路径不存在: {ROOT_DIR}")
        sys.exit(1)
    
    # 查找所有 compare 和 compare_three 目录
    print("\n🔍 正在查找 compare/compare_three 目录...")
    found_dirs = find_compare_dirs(ROOT_DIR, TARGET_DIRS)
    
    if not found_dirs:
        print(f"❌ 未找到任何 {TARGET_DIRS} 目录")
        sys.exit(1)
    
    print(f"\n📊 找到 {len(found_dirs)} 个目录")
    
    # 统计
    total_success = 0
    total_fail = 0
    total_samples = 0
    
    for compare_dir, dir_type, sample_count in found_dirs:
        print("\n" + "=" * 80)
        print(f"📂 处理: {compare_dir}")
        print(f"📋 类型: {dir_type}")
        print(f"📊 样本数: {sample_count}")
        print("=" * 80)
        
        # 获取所有样本目录
        sample_dirs = [
            os.path.join(compare_dir, d)
            for d in os.listdir(compare_dir)
            if os.path.isdir(os.path.join(compare_dir, d)) and d.startswith("sample_")
        ]
        sample_dirs.sort()
        
        success_count = 0
        fail_count = 0
        
        for sample_dir in tqdm(sample_dirs, desc=f"处理 {dir_type}"):
            sample_name = os.path.basename(sample_dir)
            try:
                process_sample(sample_dir, DATASET_NAME, FPS, SHOW_GROUND)
                success_count += 1
            except Exception as e:
                print(f"❌ 处理 {sample_name} 失败: {e}")
                fail_count += 1
        
        print(f"\n📊 {dir_type} 处理完成:")
        print(f"  ✅ 成功: {success_count}")
        print(f"  ❌ 失败: {fail_count}")
        
        total_success += success_count
        total_fail += fail_count
        total_samples += sample_count
    
    # 输出总体统计
    print("\n" + "=" * 80)
    print("📊 全部处理完成!")
    print(f"  📁 处理的目录数: {len(found_dirs)}")
    print(f"  📊 总样本数: {total_samples}")
    print(f"  ✅ 成功: {total_success}")
    print(f"  ❌ 失败: {total_fail}")
    print("=" * 80)


if __name__ == "__main__":
    main()