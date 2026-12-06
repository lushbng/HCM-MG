import numpy as np
import matplotlib.pyplot as plt

motion = np.load("checkpoints/t2m/rvq_my1/samples_all/net_best_fid/repeat_0/sample_2958/gt.npy")  # (192,22,3)

# 计算残差（帧间位移）
delta = motion[1:] - motion[:-1]
delta = np.linalg.norm(delta, axis=-1)  # (191,22)

# --- 更清晰的绘图 ---
fig, ax = plt.subplots(figsize=(14, 5))

# 使用 'viridis' 色图（对色盲友好，且数值感知线性）
im = ax.imshow(
    delta.T,
    origin='upper',          # 第0帧在顶部，时间从左到右
    aspect='auto',
    cmap='viridis',
    interpolation='nearest',
    extent=[0, delta.shape[0], 0, delta.shape[1]]  # x=帧索引，y=关节索引
)

# 添加颜色条
cbar = plt.colorbar(im, ax=ax, pad=0.02)
cbar.set_label("Frame-to-Frame Displacement (norm)", fontsize=12)

# 坐标轴标签
ax.set_xlabel("Frame Index", fontsize=12)
ax.set_ylabel("Joint Index", fontsize=12)

# 可选：添加关节名称（如果知道对应关系）
# joint_names = ['Hips', 'Spine', ...]  # 需要你提供
# ax.set_yticks(np.arange(len(joint_names)))
# ax.set_yticklabels(joint_names)

# 添加网格线帮助定位
ax.grid(False)  # 热图不加网格，否则太乱

# 添加统计信息到标题
mean_val = np.mean(delta)
max_val = np.max(delta)
ax.set_title(
    f"Motion Residual Heatmap\nMean={mean_val:.3f}, Max={max_val:.3f}",
    fontsize=13
)

plt.tight_layout()
plt.savefig("residual_heatmap_optimized.pdf", dpi=300, bbox_inches='tight')
plt.savefig("residual_heatmap_optimized.png", dpi=300, bbox_inches='tight')
plt.show()