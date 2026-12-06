import numpy as np
import os
from pathlib import Path

def compute_jerk_variance(motion, unit_scale=100, diff_order=2):
    """
    计算运动的震荡方差
    motion: (frames, 22, 3) 或 (frames, 263)
    unit_scale: 单位换算系数，默认100（米→厘米）
    diff_order: 差分阶数，2=加速度方差，3=加加速度方差
    """
    # 如果是 263 维格式，提取关节位置
    if motion.ndim == 2 and motion.shape[1] == 263:
        motion = motion[:, :66].reshape(-1, 22, 3)
    
    # 单位换算：米 → 厘米
    motion = motion * unit_scale
    
    # 计算差分 (diff_order 阶)
    diff_motion = motion
    for _ in range(diff_order):
        diff_motion = np.diff(diff_motion, axis=0)
    
    # 差分的 L2 范数
    diff_norm = np.linalg.norm(diff_motion, axis=-1)
    
    # 每个关节的方差，然后取平均
    var_per_joint = np.var(diff_norm, axis=0)
    return np.mean(var_per_joint)


def batch_compute_variance(vis_dir, diff_order=2):
    """
    批量计算 vis 目录下所有 gt.npy 和 recon.npy 的方差
    vis_dir: 目录路径，包含子目录，每个子目录下有 gt.npy 和 recon.npy
    diff_order: 差分阶数，2=加速度，3=加加速度
    """
    results = []
    
    order_name = {2: '加速度', 3: '加加速度'}.get(diff_order, f'{diff_order}阶差分')
    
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
        gt_var = compute_jerk_variance(gt, diff_order=diff_order)
        recon_var = compute_jerk_variance(recon, diff_order=diff_order)
        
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
    vis_dir = "checkpoints/t2m/rvq_nq6_dc512_nc512_noshare_qdp0.2/vis"
    
    print(f"📂 扫描目录: {vis_dir}")
    print("-" * 60)
    
    # ====== 计算二阶差分（加速度方差） ======
    print("\n🔹 二阶差分（加速度方差）:")
    results_2 = batch_compute_variance(vis_dir, diff_order=2)
    
    if len(results_2) > 0:
        gt_vars = [r['gt_var'] for r in results_2]
        recon_vars = [r['recon_var'] for r in results_2]
        diffs = [r['diff'] for r in results_2]
        
        print("-" * 60)
        print("\n📊 汇总统计 (二阶差分 / 加速度):")
        print(f"  样本数: {len(results_2)}")
        print(f"  GT 方差:     mean={np.mean(gt_vars):.4f}, std={np.std(gt_vars):.4f}")
        print(f"  Recon 方差:  mean={np.mean(recon_vars):.4f}, std={np.std(recon_vars):.4f}")
        print(f"  平均差异:    {np.mean(diffs):.4f} (Recon - GT)")
        
        avg_diff = np.mean(diffs)
        if avg_diff < 0:
            print(f"  ✅ Recon 方差 < GT 方差 (平均降低 {abs(avg_diff):.4f}) → 冗余被抑制")
        else:
            print(f"  ⚠️  Recon 方差 > GT 方差 (平均增加 {avg_diff:.4f})")
    
    # ====== 计算三阶差分（加加速度方差） ======
    print("\n" + "-" * 60)
    print("\n🔹 三阶差分（加加速度方差 / jerk）:")
    results_3 = batch_compute_variance(vis_dir, diff_order=3)
    
    if len(results_3) > 0:
        gt_vars = [r['gt_var'] for r in results_3]
        recon_vars = [r['recon_var'] for r in results_3]
        diffs = [r['diff'] for r in results_3]
        
        print("-" * 60)
        print("\n📊 汇总统计 (三阶差分 / 加加速度):")
        print(f"  样本数: {len(results_3)}")
        print(f"  GT 方差:     mean={np.mean(gt_vars):.4f}, std={np.std(gt_vars):.4f}")
        print(f"  Recon 方差:  mean={np.mean(recon_vars):.4f}, std={np.std(recon_vars):.4f}")
        print(f"  平均差异:    {np.mean(diffs):.4f} (Recon - GT)")
        
        avg_diff = np.mean(diffs)
        if avg_diff < 0:
            print(f"  ✅ Recon 方差 < GT 方差 (平均降低 {abs(avg_diff):.4f}) → 冗余被抑制")
        else:
            print(f"  ⚠️  Recon 方差 > GT 方差 (平均增加 {avg_diff:.4f})")
    
    # ====== 保存结果 ======
    if len(results_2) > 0:
        import csv
        csv_path = os.path.join(vis_dir, "variance_results.csv")
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['name', 'gt_var', 'recon_var', 'diff', 'ratio'])
            writer.writeheader()
            writer.writerows(results_2)
        print(f"\n✅ 二阶差分结果已保存: {csv_path}")
    
    if len(results_3) > 0:
        import csv
        csv_path = os.path.join(vis_dir, "variance_results_order3.csv")
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['name', 'gt_var', 'recon_var', 'diff', 'ratio'])
            writer.writeheader()
            writer.writerows(results_3)
        print(f"✅ 三阶差分结果已保存: {csv_path}")