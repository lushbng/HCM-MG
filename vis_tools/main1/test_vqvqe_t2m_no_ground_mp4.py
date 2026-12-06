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
SAMPLE_ROOT = "/home/ubuntu/下载/vis/compare_three1"
SAMPLE_ROOT="/home/ubuntu/图片/4/kit"
DATASET_NAME = 't2m'  # 't2m' 或 'kit'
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
    
    # 判断数据类型
    if motion.ndim == 3 and motion.shape[1] == 22 and motion.shape[2] == 3:
        # 已经是关节位置 (frames, 22, 3)
        joint_positions = motion
        print(f"  ✅ 关节位置数据: {motion.shape}")
        
    elif motion.ndim == 2 and motion.shape[1] == 263:
        # 原始特征数据 (frames, 263)，需要恢复关节位置
        print(f"  📦 原始特征数据: {motion.shape}")
        
        # 尝试加载 mean/std
        # 从 sample 路径向上查找 meta 目录
        sample_dir = os.path.dirname(motion_npy_path)
        # 向上找3级: sample_xxx -> repeat_x -> samples_all -> checkpoint_name
        checkpoint_dir = os.path.dirname(os.path.dirname(os.path.dirname(sample_dir)))
        meta_dir = os.path.join(checkpoint_dir, 'meta')
        
        if not os.path.exists(meta_dir):
            print(f"  ⚠️ 找不到 meta 目录: {meta_dir}")
            return False
        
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
        
    else:
        print(f"  ❌ 不支持的数据格式: {motion.shape}")
        return False
    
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
    
    # 检查必要文件
    gt_npy = os.path.join(sample_dir, "gt.npy")
    recon_npy = os.path.join(sample_dir, "recon.npy")
    caption_txt = os.path.join(sample_dir, "caption.txt")
    
    if not os.path.exists(gt_npy):
        print(f"  ⚠️ 跳过 {sample_name}: 没有 gt.npy")
        return
    if not os.path.exists(recon_npy):
        print(f"  ⚠️ 跳过 {sample_name}: 没有 recon.npy")
        return
    
    # 读取 caption
    caption = ""
    if os.path.exists(caption_txt):
        with open(caption_txt, 'r', encoding='utf-8') as f:
            caption = f.read().strip()
    
    # 生成 GT 无地面视频（强制重新生成，不检查是否存在）
    gt_output = os.path.join(sample_dir, "gt_noground.mp4")
    print(f"\n📹 处理 {sample_name} - GT")
    generate_video_no_ground(
        gt_npy,
        gt_output,
        caption="GT\n" + caption,
        dataset_name=dataset_name,
        fps=fps,
        show_ground=show_ground,
    )
    
    # 生成 Recon 无地面视频（强制重新生成，不检查是否存在）
    recon_output = os.path.join(sample_dir, "recon_noground.mp4")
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
            process_sample(sample_dir, DATASET_NAME, FPS, SHOW_GROUND)
            success_count += 1
        except Exception as e:
            print(f"❌ 处理 {sample_name} 失败: {e}")
            fail_count += 1
    
    # 输出统计
    print("\n" + "=" * 80)
    print("📊 处理完成!")
    print(f"  ✅ 成功: {success_count}")
    print(f"  ❌ 失败: {fail_count}")
    print("=" * 80)

if __name__ == "__main__":
    main()