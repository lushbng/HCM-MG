import os
import cv2
import shutil
import csv
import re

ROOT = "checkpoints/kit/rvq_my_k2/samples_all_train/net_best_fid/repeat_0"
COMPARE_ROOT = os.path.join(ROOT, "compare")
os.makedirs(COMPARE_ROOT, exist_ok=True)

# =========================
# 自然排序函数
# =========================
def natural_sort_key(s):
    """自然排序，正确处理数字"""
    return [int(c) if c.isdigit() else c for c in re.split(r'(\d+)', s)]

# =========================
# 从 CSV 读取所有样本的统计值（一次性读取，提高效率）
# =========================
def load_all_stats_from_csv(csv_path):
    """
    从 CSV 文件中读取所有样本的统计值
    返回: dict {sample_name: (gt_var, recon_var)}
    """
    stats_dict = {}
    if not os.path.exists(csv_path):
        print(f"Warning: CSV file not found: {csv_path}")
        return stats_dict
    
    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        # 跳过表头（如果有）
        header = next(reader, None)
        for row in reader:
            if len(row) >= 3:
                sample_name = row[0].strip()
                try:
                    gt_var = float(row[1])
                    recon_var = float(row[2])
                    stats_dict[sample_name] = (gt_var, recon_var)
                except (ValueError, IndexError):
                    continue
    return stats_dict

# =========================
# 辅助函数：绘制统计信息
# =========================
def draw_stats_on_frame(frame, method_name, 
                        val_2, val_3,
                        color, is_best=False):
    """
    在帧的右上角绘制统计信息
    """
    h, w = frame.shape[:2]
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    line_height = 22
    
    lines = [
        f"{method_name}:",
        f"  2nd: {val_2:.4f}",
        f"  3rd: {val_3:.4f}"
    ]
    
    if is_best:
        lines.append("  [BEST]")
    
    # 计算最大宽度
    max_w = 0
    for line in lines:
        (text_w, _), _ = cv2.getTextSize(line, font, font_scale, thickness)
        max_w = max(max_w, text_w)
    
    # 背景矩形
    padding = 8
    rect_w = max_w + padding * 2
    rect_h = len(lines) * line_height + padding * 2
    
    start_x = w - rect_w - 10
    start_y = 8
    
    # 半透明黑色背景
    overlay = frame.copy()
    cv2.rectangle(overlay, (start_x, start_y), (start_x + rect_w, start_y + rect_h), 
                  (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    
    # 边框
    cv2.rectangle(frame, (start_x, start_y), (start_x + rect_w, start_y + rect_h), 
                  (255, 255, 255), 1)
    
    # 绘制文字
    for i, line in enumerate(lines):
        y_pos = start_y + padding + i * line_height + line_height // 2
        
        if i == 0:
            # 方法名（标题行）
            cv2.putText(frame, line, (start_x + padding, y_pos),
                        font, font_scale + 0.1, color, thickness + 1, cv2.LINE_AA)
        elif line == "  [BEST]":
            # BEST 标记：亮黄色 + 加粗
            cv2.putText(frame, line, (start_x + padding, y_pos),
                        font, font_scale + 0.2, (0, 255, 255), thickness + 2, cv2.LINE_AA)
        else:
            # 数值行
            cv2.putText(frame, line, (start_x + padding, y_pos),
                        font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

# =========================
# 获取样本列表
# =========================
samples = sorted([
    os.path.join(ROOT, d)
    for d in os.listdir(ROOT)
    if os.path.isdir(os.path.join(ROOT, d))
], key=lambda x: natural_sort_key(os.path.basename(x)))

if len(samples) == 0:
    print("No samples found!")
    exit()

# 提取 repeat number
repeat_match = re.search(r'repeat_(\d+)$', ROOT)
if repeat_match:
    repeat_num = repeat_match.group(1)
else:
    repeat_num = "0"
    print(f"Warning: Could not extract repeat number from {ROOT}, using default '0'")

# CSV 路径
parent_dir = os.path.dirname(ROOT)
csv_order2 = os.path.join(parent_dir, f"variance_order2_repeat_{repeat_num}.csv")
csv_order3 = os.path.join(parent_dir, f"variance_order3_repeat_{repeat_num}.csv")

print(f"Looking for CSV files:")
print(f"  Order2: {csv_order2}")
print(f"  Order3: {csv_order3}")

# 一次性读取所有样本的统计值
stats_order2 = load_all_stats_from_csv(csv_order2)
stats_order3 = load_all_stats_from_csv(csv_order3)

print(f"Loaded {len(stats_order2)} samples from order2 CSV")
print(f"Loaded {len(stats_order3)} samples from order3 CSV")

# =========================
# 主循环
# =========================
idx = 0
paused = False

while True:

    sample_dir = samples[idx]
    sample_name = os.path.basename(sample_dir)

    gt_path = os.path.join(sample_dir, "gt.mp4")
    recon_path = os.path.join(sample_dir, "recon.mp4")
    caption_path = os.path.join(sample_dir, "caption.txt")

    # -----------------------------
    # 从字典中读取当前样本的统计值
    # -----------------------------
    if sample_name in stats_order2:
        gt_var_2, recon_var_2 = stats_order2[sample_name]
    else:
        gt_var_2, recon_var_2 = 0.0, 0.0
        print(f"Warning: Sample {sample_name} not found in order2 CSV")
    
    if sample_name in stats_order3:
        gt_var_3, recon_var_3 = stats_order3[sample_name]
    else:
        gt_var_3, recon_var_3 = 0.0, 0.0
        print(f"Warning: Sample {sample_name} not found in order3 CSV")

    # -----------------------------
    # 判断 Best：比较 GT 和 Recon 的二阶+三阶总和
    # -----------------------------
    gt_sum = gt_var_2 + gt_var_3
    recon_sum = recon_var_2 + recon_var_3
    
    # 找出最小值（方差越小越好）
    min_sum = min(gt_sum, recon_sum)
    
    # 标记最佳
    gt_best = (gt_sum == min_sum)
    recon_best = (recon_sum == min_sum)

    # -----------------------------
    # caption
    # -----------------------------
    if os.path.exists(caption_path):
        with open(caption_path, "r") as f:
            caption = f.read().strip()
    else:
        caption = ""

    cap_gt = cv2.VideoCapture(gt_path)
    cap_recon = cv2.VideoCapture(recon_path)

    fps = cap_gt.get(cv2.CAP_PROP_FPS)
    if fps <= 1:
        fps = 20

    print("=" * 80)
    print(f"Sample {idx + 1}/{len(samples)}")
    print(f"Sample: {sample_name}")
    print(f"Caption: {caption}")
    print(f"GT    - 2nd: {gt_var_2:.4f}  3rd: {gt_var_3:.4f}  (sum={gt_sum:.4f}) {'★ BEST' if gt_best else ''}")
    print(f"Recon - 2nd: {recon_var_2:.4f}  3rd: {recon_var_3:.4f}  (sum={recon_sum:.4f}) {'★ BEST' if recon_best else ''}")
    print("Keys: [SPACE] Pause  [n] Next  [p] Prev  [s] Save  [q] Quit")

    writer = None
    save_path = None

    while True:

        # -------------------------
        # play or pause
        # -------------------------
        if not paused:
            ret1, frame1 = cap_gt.read()
            ret2, frame2 = cap_recon.read()

            if not ret1 or not ret2:
                if writer is not None:
                    writer.release()
                    writer = None
                    print("Saved:", save_path)
                break

            h = max(frame1.shape[0], frame2.shape[0])

            if frame1.shape[0] != h:
                w = int(frame1.shape[1] * h / frame1.shape[0])
                frame1 = cv2.resize(frame1, (w, h))

            if frame2.shape[0] != h:
                w = int(frame2.shape[1] * h / frame2.shape[0])
                frame2 = cv2.resize(frame2, (w, h))

            # 左上角标签
            cv2.putText(frame1, "GT", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.putText(frame2, "Recon", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # 右上角：方差统计信息
            draw_stats_on_frame(frame1, "GT",
                                gt_var_2, gt_var_3,
                                (0, 255, 0), is_best=gt_best)

            draw_stats_on_frame(frame2, "Recon",
                                recon_var_2, recon_var_3,
                                (0, 0, 255), is_best=recon_best)

            # 合并帧
            frame = cv2.hconcat([frame1, frame2])

            # 底部：caption
            cv2.putText(frame, caption, (20, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2)

            cv2.imshow("GT vs Recon", frame)

            if writer is not None:
                writer.write(frame)

        # -------------------------
        # key control
        # -------------------------
        key = cv2.waitKey(0 if paused else int(1000 / fps)) & 0xFF

        # quit
        if key == ord('q'):
            cap_gt.release()
            cap_recon.release()
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()
            exit()

        # next sample
        elif key == ord('n'):
            break

        # previous sample
        elif key == ord('p'):
            idx = max(0, idx - 2)
            break

        # pause
        elif key == ord(' '):
            paused = not paused
            print("Paused:", paused)

        # =====================================================
        # SAVE
        # =====================================================
        elif key == ord('s'):
            save_dir = os.path.join(COMPARE_ROOT, sample_name)
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, "compare.mp4")
            print("Saving:", save_path)

            # -----------------------------
            # copy current sample_dir
            # -----------------------------
            exts = [".txt", ".npy", ".bvh", ".mpt", ".mp4"]

            for f in os.listdir(sample_dir):
                if f == "compare.mp4":
                    continue
                if any(f.endswith(e) for e in exts):
                    src = os.path.join(sample_dir, f)
                    dst = os.path.join(save_dir, f)
                    shutil.copy2(src, dst)

            # -----------------------------
            # reset video
            # -----------------------------
            cap_gt.set(cv2.CAP_PROP_POS_FRAMES, 0)
            cap_recon.set(cv2.CAP_PROP_POS_FRAMES, 0)

            ret1, frame1 = cap_gt.read()
            ret2, frame2 = cap_recon.read()

            if not ret1 or not ret2:
                print("Video read failed.")
                continue

            h = max(frame1.shape[0], frame2.shape[0])

            if frame1.shape[0] != h:
                w = int(frame1.shape[1] * h / frame1.shape[0])
                frame1 = cv2.resize(frame1, (w, h))

            if frame2.shape[0] != h:
                w = int(frame2.shape[1] * h / frame2.shape[0])
                frame2 = cv2.resize(frame2, (w, h))

            cv2.putText(frame1, "GT", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.putText(frame2, "Recon", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            draw_stats_on_frame(frame1, "GT",
                                gt_var_2, gt_var_3,
                                (0, 255, 0), is_best=gt_best)

            draw_stats_on_frame(frame2, "Recon",
                                recon_var_2, recon_var_3,
                                (0, 0, 255), is_best=recon_best)

            first = cv2.hconcat([frame1, frame2])

            cv2.putText(first, caption, (20, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2)

            H, W = first.shape[:2]

            writer = cv2.VideoWriter(
                save_path,
                cv2.VideoWriter_fourcc(*'mp4v'),
                fps,
                (W, H)
            )

            writer.write(first)

            # -----------------------------
            # write full video
            # -----------------------------
            while True:

                ret1, frame1 = cap_gt.read()
                ret2, frame2 = cap_recon.read()

                if not ret1 or not ret2:
                    break

                h = max(frame1.shape[0], frame2.shape[0])

                if frame1.shape[0] != h:
                    w = int(frame1.shape[1] * h / frame1.shape[0])
                    frame1 = cv2.resize(frame1, (w, h))

                if frame2.shape[0] != h:
                    w = int(frame2.shape[1] * h / frame2.shape[0])
                    frame2 = cv2.resize(frame2, (w, h))

                cv2.putText(frame1, "GT", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                cv2.putText(frame2, "Recon", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                draw_stats_on_frame(frame1, "GT",
                                    gt_var_2, gt_var_3,
                                    (0, 255, 0), is_best=gt_best)

                draw_stats_on_frame(frame2, "Recon",
                                    recon_var_2, recon_var_3,
                                    (0, 0, 255), is_best=recon_best)

                frame = cv2.hconcat([frame1, frame2])

                cv2.putText(frame, caption, (20, h - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255, 255, 255), 2)

                writer.write(frame)

            writer.release()
            writer = None

            print("Saved:", save_path)

            # reset video again
            cap_gt.release()
            cap_recon.release()

            cap_gt = cv2.VideoCapture(gt_path)
            cap_recon = cv2.VideoCapture(recon_path)

    cap_gt.release()
    cap_recon.release()

    idx = min(idx + 1, len(samples) - 1)

cv2.destroyAllWindows()