import numpy as np
import os
from pathlib import Path
import csv

def compute_jerk_variance(motion, unit_scale=100, diff_order=2):
    """
    计算运动的震荡方差
    motion: (frames, 22, 3) 或 (frames, 263)
    unit_scale: 单位换算系数，默认100（米→厘米）
    diff_order: 差分阶数，2=加速度方差，3=加加速度方差
    """
    if motion.ndim == 2 and motion.shape[1] == 263:
        motion = motion[:, :66].reshape(-1, 22, 3)
    
    motion = motion * unit_scale
    
    diff_motion = motion
    for _ in range(diff_order):
        diff_motion = np.diff(diff_motion, axis=0)
    
    diff_norm = np.linalg.norm(diff_motion, axis=-1)
    var_per_joint = np.var(diff_norm, axis=0)
    return np.mean(var_per_joint)


def batch_compute_variance(vis_dir, diff_order=2):
    """批量计算 vis 目录下所有 gt.npy 和 recon.npy 的方差"""
    results = []
    
    for sub_dir in sorted(Path(vis_dir).iterdir()):
        if not sub_dir.is_dir():
            continue
        
        gt_path = sub_dir / "gt.npy"
        recon_path = sub_dir / "recon.npy"
        
        if not gt_path.exists() or not recon_path.exists():
            print(f"⚠️  跳过 {sub_dir.name}: 缺少 gt.npy 或 recon.npy")
            continue
        
        gt = np.load(gt_path)
        recon = np.load(recon_path)
        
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
    vis_dir_ours = "checkpoints/t2m/rvq_my1/vis"
    vis_dir_momask = "/media/ubuntu/1DAC0780097AC0AC1/lushbng/research/work5_t2v/momask-codes-main/checkpoints/t2m/rvq_nq6_dc512_nc512_noshare_qdp0.2/vis"
    
    all_results = {}
    
    for vis_dir, method_name in [(vis_dir_ours, "HCM-MG"), (vis_dir_momask, "MoMask")]:
        print(f"\n{'='*60}")
        print(f"📂 扫描目录: {vis_dir} ({method_name})")
        print("=" * 60)
        
        # ====== 二阶差分（加速度方差） ======
        print("\n🔹 二阶差分（加速度方差）:")
        results_2 = batch_compute_variance(vis_dir, diff_order=2)
        
        if results_2:
            # 保存每个样本的个体值到 CSV
            csv_path = os.path.join(vis_dir, "variance_results_order2.csv")
            with open(csv_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=['name', 'gt_var', 'recon_var', 'diff', 'ratio'])
                writer.writeheader()
                writer.writerows(results_2)
            print(f"✅ 二阶差分结果已保存: {csv_path}")
            
            # 打印汇总统计
            gt_vars = [r['gt_var'] for r in results_2]
            recon_vars = [r['recon_var'] for r in results_2]
            diffs = [r['diff'] for r in results_2]
            
            print("-" * 60)
            print(f"\n📊 汇总统计 (二阶差分 / 加速度):")
            print(f"  样本数: {len(results_2)}")
            print(f"  GT 方差:     mean={np.mean(gt_vars):.4f}, std={np.std(gt_vars):.4f}")
            print(f"  Recon 方差:  mean={np.mean(recon_vars):.4f}, std={np.std(recon_vars):.4f}")
            print(f"  平均差异:    {np.mean(diffs):.4f} (Recon - GT)")
            
            avg_diff = np.mean(diffs)
            if avg_diff < 0:
                print(f"  ✅ Recon 方差 < GT 方差 (平均降低 {abs(avg_diff):.4f}) → 冗余被抑制")
            else:
                print(f"  ⚠️  Recon 方差 > GT 方差 (平均增加 {avg_diff:.4f})")
        
        # ====== 三阶差分（加加速度方差） ======
        print("\n" + "-" * 60)
        print("\n🔹 三阶差分（加加速度方差 / Jerk）:")
        results_3 = batch_compute_variance(vis_dir, diff_order=3)
        
        if results_3:
            csv_path = os.path.join(vis_dir, "variance_results_order3.csv")
            with open(csv_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=['name', 'gt_var', 'recon_var', 'diff', 'ratio'])
                writer.writeheader()
                writer.writerows(results_3)
            print(f"✅ 三阶差分结果已保存: {csv_path}")
            
            gt_vars = [r['gt_var'] for r in results_3]
            recon_vars = [r['recon_var'] for r in results_3]
            diffs = [r['diff'] for r in results_3]
            
            print("-" * 60)
            print(f"\n📊 汇总统计 (三阶差分 / 加加速度):")
            print(f"  样本数: {len(results_3)}")
            print(f"  GT 方差:     mean={np.mean(gt_vars):.4f}, std={np.std(gt_vars):.4f}")
            print(f"  Recon 方差:  mean={np.mean(recon_vars):.4f}, std={np.std(recon_vars):.4f}")
            print(f"  平均差异:    {np.mean(diffs):.4f} (Recon - GT)")
            
            avg_diff = np.mean(diffs)
            if avg_diff < 0:
                print(f"  ✅ Recon 方差 < GT 方差 (平均降低 {abs(avg_diff):.4f}) → 冗余被抑制")
            else:
                print(f"  ⚠️  Recon 方差 > GT 方差 (平均增加 {avg_diff:.4f})")
        
        all_results[method_name] = {
            'order2': results_2,
            'order3': results_3
        }
    
    # ====== 汇总对比表格 ======
    print("\n" + "="*60)
    print("📊 汇总对比表")
    print("="*60)
    
    print("\n🔹 二阶差分 (加速度方差):")
    print(f"{'Method':<12} {'GT Mean':<12} {'GT Std':<12} {'Recon Mean':<12} {'Recon Std':<12} {'Reduction':<12}")
    print("-"*80)
    for method_name, results_dict in all_results.items():
        results_2 = results_dict['order2']
        if results_2:
            gt_vars = [r['gt_var'] for r in results_2]
            recon_vars = [r['recon_var'] for r in results_2]
            gt_mean = np.mean(gt_vars)
            gt_std = np.std(gt_vars)
            recon_mean = np.mean(recon_vars)
            recon_std = np.std(recon_vars)
            reduction = (1 - recon_mean/gt_mean) * 100
            print(f"{method_name:<12} {gt_mean:<12.4f} {gt_std:<12.4f} {recon_mean:<12.4f} {recon_std:<12.4f} {reduction:<11.1f}%")
    
    print("\n🔹 三阶差分 (加加速度方差 / Jerk):")
    print(f"{'Method':<12} {'GT Mean':<12} {'GT Std':<12} {'Recon Mean':<12} {'Recon Std':<12} {'Reduction':<12}")
    print("-"*80)
    for method_name, results_dict in all_results.items():
        results_3 = results_dict['order3']
        if results_3:
            gt_vars = [r['gt_var'] for r in results_3]
            recon_vars = [r['recon_var'] for r in results_3]
            gt_mean = np.mean(gt_vars)
            gt_std = np.std(gt_vars)
            recon_mean = np.mean(recon_vars)
            recon_std = np.std(recon_vars)
            reduction = (1 - recon_mean/gt_mean) * 100
            print(f"{method_name:<12} {gt_mean:<12.4f} {gt_std:<12.4f} {recon_mean:<12.4f} {recon_std:<12.4f} {reduction:<11.1f}%")