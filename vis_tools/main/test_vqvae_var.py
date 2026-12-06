import numpy as np
import os
from pathlib import Path

def compute_jerk_variance(motion,unit_scale=100):
    """
    计算运动的震荡方差（加速度方差）
    motion: (frames, 22, 3) 或 (frames, 263)
    """
    # 如果是 263 维格式，提取关节位置
    if motion.ndim == 2 and motion.shape[1] == 263:
        motion = motion[:, :66].reshape(-1, 22, 3)
        # 单位换算：米 → 厘米
    motion = motion * unit_scale
    # 速度 -> 加速度
    vel = np.diff(motion, axis=0)
    acc = np.diff(vel, axis=0)
    
    # 加速度的 L2 范数 (每个关节的加速度大小)
    acc_norm = np.linalg.norm(acc, axis=-1)  # (frames-2, 22)
    
    # 每个关节的方差，然后取平均
    jerk_var_per_joint = np.var(acc_norm, axis=0)  # (22,)
    return np.mean(jerk_var_per_joint)


def batch_compute_variance(vis_dir):
    """
    批量计算 vis 目录下所有 gt.npy 和 recon.npy 的方差
    vis_dir: 目录路径，包含子目录，每个子目录下有 gt.npy 和 recon.npy
    """
    results = []
    
    # 遍历所有子目录
    for sub_dir in sorted(Path(vis_dir).iterdir()):
        if not sub_dir.is_dir():
            continue
        
        gt_path = sub_dir / "gt.npy"
        recon_path = sub_dir / "recon.npy"
        
        if not gt_path.exists() or not recon_path.exists():
            print(f"⚠️  跳过 {sub_dir.name}: 缺少 gt.npy 或 recon.npy")
            continue
        
        # 加载数据
        gt = np.load(gt_path)
        recon = np.load(recon_path)
        
        # 计算方差
        gt_var = compute_jerk_variance(gt)
        recon_var = compute_jerk_variance(recon)
        
        results.append({
            'name': sub_dir.name,
            'gt_var': gt_var,
            'recon_var': recon_var,
            'diff': recon_var - gt_var,
            'ratio': recon_var / gt_var if gt_var > 0 else float('inf')
        })
        
        print(f"  {sub_dir.name}: GT={gt_var:.4f}, Recon={recon_var:.4f}, Diff={recon_var - gt_var:.4f}")
    
    return results


if __name__ == "__main__":
    # 修改为你的 vis 目录路径
    vis_dir = "checkpoints/t2m/rvq_nq6_dc512_nc512_noshare_qdp0.2/vis"
    
    print(f"📂 扫描目录: {vis_dir}")
    print("-" * 60)
    
    results = batch_compute_variance(vis_dir)
    
    if len(results) == 0:
        print("❌ 没有找到任何 gt.npy / recon.npy 文件")
        exit()
    
    # ====== 汇总统计 ======
    print("-" * 60)
    print("\n📊 汇总统计:")
    print(f"  样本数: {len(results)}")
    
    gt_vars = [r['gt_var'] for r in results]
    recon_vars = [r['recon_var'] for r in results]
    diffs = [r['diff'] for r in results]
    ratios = [r['ratio'] for r in results if r['ratio'] != float('inf')]
    
    print(f"\n  GT 方差:     mean={np.mean(gt_vars):.4f}, std={np.std(gt_vars):.4f}")
    print(f"  Recon 方差:  mean={np.mean(recon_vars):.4f}, std={np.std(recon_vars):.4f}")
    print(f"  平均差异:    {np.mean(diffs):.4f} (Recon - GT)")
    print(f"  平均比值:    {np.mean(ratios):.4f} (Recon / GT)")
    
    # ====== 保存结果 ======
    import csv
    csv_path = os.path.join(vis_dir, "variance_results.csv")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['name', 'gt_var', 'recon_var', 'diff', 'ratio'])
        writer.writeheader()
        writer.writerows(results)
    print(f"\n✅ 结果已保存: {csv_path}")
    
    # ====== 判断 ======
    avg_diff = np.mean(diffs)
    if avg_diff < 0:
        print(f"\n✅ Recon 方差 < GT 方差 (平均降低 {abs(avg_diff):.4f}) → 冗余被抑制")
    else:
        print(f"\n⚠️  Recon 方差 > GT 方差 (平均增加 {avg_diff:.4f}) → 可能产生了额外冗余")