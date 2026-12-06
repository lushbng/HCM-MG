import os
import cv2
import shutil
import numpy as np
import csv
import re

# =========================
# ROOT CONFIG 841
# =========================
# ROOT = "checkpoints/t2m/rvq_my1/samples_all/net_best_fid/repeat_0"
# MOMASK_ROOT = "/media/ubuntu/1DAC0780097AC0AC1/lushbng/research/work5_t2v/momask-codes-main/checkpoints/t2m/rvq_nq6_dc512_nc512_noshare_qdp0.2/samples_all/net_best_fid/repeat_0"
#生成
# ROOT="checkpoints/kit/mtrans_my_k2/samples/latest/repeat_0"#HCM-MG
# MOMASK_ROOT="/media/ubuntu/1DAC0780097AC0AC1/lushbng/research/work5_t2v/momask-codes-main/checkpoints/kit/t2m_nlayer8_nhead6_ld384_ff1024_cdp0.1_rvq6ns_k/samples/latest/repeat_0"
#量化
ROOT="checkpoints/kit/rvq_my_k2/samples/net_best_fid/repeat_0"#HCM-MG
MOMASK_ROOT="/media/ubuntu/1DAC0780097AC0AC1/lushbng/research/work5_t2v/momask-codes-main/checkpoints/kit/rvq_nq6_dc512_nc512_noshare_qdp0.2_k/samples/net_best_fid/repeat_0"
COMPARE_ROOT = os.path.join(ROOT, "compare_three")
os.makedirs(COMPARE_ROOT, exist_ok=True)


# =========================
# 自然排序函数
# =========================
def natural_sort_key(s):
    """自然排序，正确处理数字"""
    return [int(c) if c.isdigit() else c for c in re.split(r'(\d+)', s)]


# =========================
# 从 CSV 读取样本统计值
# =========================
def load_sample_stats_from_csv(csv_path, sample_name):
    """
    从 CSV 文件中读取特定样本的统计值
    返回: (gt_var, recon_var) 或 (None, None)
    """
    if not os.path.exists(csv_path):
        return None, None
    
    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 3 and row[0] == sample_name:
                try:
                    gt_var = float(row[1])
                    recon_var = float(row[2])
                    return gt_var, recon_var
                except (ValueError, IndexError):
                    return None, None
    return None, None


# =========================
# 辅助函数：绘制统计信息
# =========================
def draw_stats_on_frame(frame, method_name, 
                        val_2, val_3,
                        color, is_best=False, show_gt=False):
    """
    在帧的右上角绘制统计信息（只显示个体值，不显示 std）
    """
    h, w = frame.shape[:2]
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    line_height = 22
    
    if show_gt:
        lines = [
            f"{method_name}:",
            f"  2nd: {val_2:.4f}",
            f"  3rd: {val_3:.4f}"
        ]
    else:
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
            # ★ BEST 标记：亮黄色 + 加粗
            cv2.putText(frame, line, (start_x + padding, y_pos),
                        font, font_scale + 0.2, (0, 255, 255), thickness + 2, cv2.LINE_AA)
        else:
            # 数值行
            cv2.putText(frame, line, (start_x + padding, y_pos),
                        font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

# =========================
# 获取样本列表（排序确保顺序一致）
# =========================
samples = sorted([
    d for d in os.listdir(ROOT)
    if os.path.isdir(os.path.join(ROOT, d))
], key=natural_sort_key)

# 获取 MoMask 样本列表用于验证
momask_samples = sorted([
    d for d in os.listdir(MOMASK_ROOT)
    if os.path.isdir(os.path.join(MOMASK_ROOT, d))
], key=natural_sort_key)

# 验证两个列表是否一致
if samples != momask_samples:
    print(f"Warning: Sample lists differ!")
    print(f"HCM samples: {samples[:5]}...")
    print(f"MoMask samples: {momask_samples[:5]}...")
    # 使用交集确保只处理两边都有的样本
    common_samples = sorted(set(samples) & set(momask_samples), key=natural_sort_key)
    if common_samples:
        samples = common_samples
        print(f"Using common samples: {len(samples)} samples")
    else:
        print("Error: No common samples found!")
        exit()

if len(samples) == 0:
    print("No samples found!")
    exit()

# 提取 repeat number
repeat_match = re.search(r'repeat_(\d+)$', ROOT)
if repeat_match:
    repeat_num = repeat_match.group(1)
else:
    raise ValueError(f"ROOT path does not contain 'repeat_n': {ROOT}")

# CSV 路径
parent_dir = os.path.dirname(ROOT)
csv_hcm_2 = os.path.join(parent_dir, f"variance_order2_repeat_{repeat_num}.csv")
csv_hcm_3 = os.path.join(parent_dir, f"variance_order3_repeat_{repeat_num}.csv")

momask_parent = os.path.dirname(MOMASK_ROOT)
csv_momask_2 = os.path.join(momask_parent, f"variance_order2_repeat_{repeat_num}.csv")
csv_momask_3 = os.path.join(momask_parent, f"variance_order3_repeat_{repeat_num}.csv")

# =========================
# 主循环
# =========================
idx = 0
paused = False

while True:

    sample_name = samples[idx]

    gt_path = os.path.join(ROOT, sample_name, "gt.mp4")
    recon_path = os.path.join(ROOT, sample_name, "recon.mp4")
    momask_path = os.path.join(MOMASK_ROOT, sample_name, "recon.mp4")
    caption_path = os.path.join(ROOT, sample_name, "caption.txt")

    # -----------------------------
    # 从 CSV 读取当前样本的个体值
    # -----------------------------
    gt_var_hcm_2, recon_var_hcm_2 = load_sample_stats_from_csv(csv_hcm_2, sample_name)
    gt_var_hcm_3, recon_var_hcm_3 = load_sample_stats_from_csv(csv_hcm_3, sample_name)
    _, recon_var_momask_2 = load_sample_stats_from_csv(csv_momask_2, sample_name)
    _, recon_var_momask_3 = load_sample_stats_from_csv(csv_momask_3, sample_name)
    
    # fallback
    if gt_var_hcm_2 is None:
        gt_var_hcm_2, recon_var_hcm_2 = 0.0, 0.0
    if gt_var_hcm_3 is None:
        gt_var_hcm_3, recon_var_hcm_3 = 0.0, 0.0
    if recon_var_momask_2 is None:
        recon_var_momask_2 = 0.0
    if recon_var_momask_3 is None:
        recon_var_momask_3 = 0.0

# -----------------------------
# 判断 Best：比较 GT、HCM-MG、MoMask 的二阶+三阶总和
# 使用方差总和，值越小表示运动越平滑/质量越好
# -----------------------------
    gt_sum = gt_var_hcm_2 + gt_var_hcm_3
    hcm_sum = recon_var_hcm_2 + recon_var_hcm_3
    momask_sum = recon_var_momask_2 + recon_var_momask_3

    # 找出最小值（方差越小越好）
    min_sum = min(gt_sum, hcm_sum, momask_sum)

    # 标记最佳（可能有并列情况）
    gt_best = (gt_sum == min_sum)
    hcm_best = (hcm_sum == min_sum)
    momask_best = (momask_sum == min_sum)

    # 可选：打印比较信息
    print(f"  GT sum={gt_sum:.4f}  {'★ BEST' if gt_best else ''}")
    print(f"  HCM-MG sum={hcm_sum:.4f}  {'★ BEST' if hcm_best else ''}")
    print(f"  MoMask sum={momask_sum:.4f}  {'★ BEST' if momask_best else ''}")
        # -----------------------------
    # caption
    # -----------------------------
    if os.path.exists(caption_path):
        with open(caption_path, "r") as f:
            caption = f.read().strip()
    else:
        caption = ""

    # -----------------------------
    # open videos
    # -----------------------------
    cap_gt = cv2.VideoCapture(gt_path)
    cap_recon = cv2.VideoCapture(recon_path)
    cap_momask = cv2.VideoCapture(momask_path)

    if not cap_momask.isOpened():
        print(f"[WARN] MoMask missing: {momask_path}")

    fps = cap_gt.get(cv2.CAP_PROP_FPS)
    if fps <= 1:
        fps = 20

    print("=" * 80)
    print(f"Sample {idx + 1}/{len(samples)}: {sample_name}")
    print(f"  GT:       2nd={gt_var_hcm_2:.4f}  3rd={gt_var_hcm_3:.4f}")
    print(f"  HCM-MG:   2nd={recon_var_hcm_2:.4f}  3rd={recon_var_hcm_3:.4f}  (sum={hcm_sum:.4f})")
    print(f"  MoMask:   2nd={recon_var_momask_2:.4f}  3rd={recon_var_momask_3:.4f}  (sum={momask_sum:.4f})")
    print(f"  ★ Best: {'HCM-MG' if hcm_best else 'MoMask'}")
    print(f"  Caption: {caption}")
    print("Keys: [SPACE] Pause  [n] Next  [p] Prev  [s] Save  [q] Quit")

    writer = None
    save_path = None  # 初始化 save_path

    # =========================
    # 内层播放循环
    # =========================
    while True:

        if not paused:

            ret1, frame1 = cap_gt.read()
            ret2, frame2 = cap_recon.read()
            ret3, frame3 = cap_momask.read()

            if not ret1 or not ret2 or not ret3:
                if writer is not None:
                    writer.release()
                    writer = None
                    print("Saved:", save_path)
                break

            # resize
            h = max(frame1.shape[0], frame2.shape[0], frame3.shape[0])

            if frame1.shape[0] != h:
                w = int(frame1.shape[1] * h / frame1.shape[0])
                frame1 = cv2.resize(frame1, (w, h))

            if frame2.shape[0] != h:
                w = int(frame2.shape[1] * h / frame2.shape[0])
                frame2 = cv2.resize(frame2, (w, h))

            if frame3.shape[0] != h:
                w = int(frame3.shape[1] * h / frame3.shape[0])
                frame3 = cv2.resize(frame3, (w, h))

            # labels (左上角)
            cv2.putText(frame1, "GT", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

            cv2.putText(frame2, "HCM-MG (Ours)", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

            cv2.putText(frame3, "MoMask", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)

            # -----------------------------
            # 右上角：统计信息
            # -----------------------------
            draw_stats_on_frame(frame1, "GT",
                                gt_var_hcm_2, gt_var_hcm_3,
                                (0, 255, 0), is_best=gt_best, show_gt=True)

            draw_stats_on_frame(frame2, "HCM-MG",
                                recon_var_hcm_2, recon_var_hcm_3,
                                (0, 0, 255), is_best=hcm_best, show_gt=False)

            draw_stats_on_frame(frame3, "MoMask",
                                recon_var_momask_2, recon_var_momask_3,
                                (255, 0, 0), is_best=momask_best, show_gt=False)

            frame = cv2.hconcat([frame1, frame2, frame3])

            # =========================
            # caption (底部) - 字体调大
            # =========================
            caption_font_scale = 1.0
            caption_thickness = 2

            (text_w, text_h), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 
                                                   caption_font_scale, caption_thickness)
            text_x = (frame.shape[1] - text_w) // 2

            padding = 20
            box_y1 = h - 45 - int(text_h * 0.3)
            box_y2 = h - 8

            overlay = frame.copy()
            cv2.rectangle(overlay, (text_x - padding, box_y1), (text_x + text_w + padding, box_y2),
                          (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

            cv2.putText(frame, caption, (text_x, h - 14 - int(text_h * 0.2)),
                        cv2.FONT_HERSHEY_SIMPLEX, caption_font_scale, (255, 255, 255), caption_thickness)

            display_frame = frame.copy()
            max_display_w = 1600
            h_disp, w_disp = display_frame.shape[:2]

            if w_disp > max_display_w:
                scale = max_display_w / w_disp
                display_frame = cv2.resize(
                    display_frame,
                    (int(w_disp * scale), int(h_disp * scale))
                )

            cv2.imshow("GT vs HCM-MG vs MoMask", display_frame)

            if writer is not None:
                writer.write(frame)

        # key control
        key = cv2.waitKey(0 if paused else int(1000 / fps)) & 0xFF

        if key == ord('q'):
            cap_gt.release()
            cap_recon.release()
            cap_momask.release()
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()
            exit()

        elif key == ord('n'):
            break

        elif key == ord('p'):
            idx = max(0, idx - 2)
            break

        elif key == ord(' '):
            paused = not paused
            print("Paused:", paused)

        # =========================
        # SAVE VIDEO
        # =========================
        elif key == ord('s'):

            save_dir = os.path.join(COMPARE_ROOT, sample_name)
            os.makedirs(save_dir, exist_ok=True)

            save_path = os.path.join(save_dir, "compare.mp4")
            print("Saving:", save_path)

            exts = [".txt", ".npy", ".bvh", ".mpt", ".mp4"]

            # 修复：使用 os.path.join(ROOT, sample_name) 代替 sample_dir
            hcm_sample_dir = os.path.join(ROOT, sample_name)
            for f in os.listdir(hcm_sample_dir):
                if f == "compare.mp4":
                    continue
                if any(f.endswith(e) for e in exts):
                    src = os.path.join(hcm_sample_dir, f)
                    dst = os.path.join(save_dir, f)
                    shutil.copy2(src, dst)

            momask_sample_dir = os.path.join(MOMASK_ROOT, sample_name)
            if os.path.exists(momask_sample_dir):
                for f in os.listdir(momask_sample_dir):
                    if any(f.endswith(e) for e in exts):
                        src = os.path.join(momask_sample_dir, f)
                        dst = os.path.join(save_dir, "momask_" + f)
                        shutil.copy2(src, dst)

            cap_gt.set(cv2.CAP_PROP_POS_FRAMES, 0)
            cap_recon.set(cv2.CAP_PROP_POS_FRAMES, 0)
            cap_momask.set(cv2.CAP_PROP_POS_FRAMES, 0)

            ret1, frame1 = cap_gt.read()
            ret2, frame2 = cap_recon.read()
            ret3, frame3 = cap_momask.read()

            if not ret1 or not ret2 or not ret3:
                print("Video read failed.")
                continue

            h = max(frame1.shape[0], frame2.shape[0], frame3.shape[0])

            if frame1.shape[0] != h:
                w = int(frame1.shape[1] * h / frame1.shape[0])
                frame1 = cv2.resize(frame1, (w, h))

            if frame2.shape[0] != h:
                w = int(frame2.shape[1] * h / frame2.shape[0])
                frame2 = cv2.resize(frame2, (w, h))

            if frame3.shape[0] != h:
                w = int(frame3.shape[1] * h / frame3.shape[0])
                frame3 = cv2.resize(frame3, (w, h))

            cv2.putText(frame1, "GT", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

            cv2.putText(frame2, "HCM-MG (Ours)", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

            cv2.putText(frame3, "MoMask", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)

            draw_stats_on_frame(frame1, "GT",
                                gt_var_hcm_2, gt_var_hcm_3,
                                (0, 255, 0), is_best=gt_best, show_gt=True)

            draw_stats_on_frame(frame2, "HCM-MG",
                                recon_var_hcm_2, recon_var_hcm_3,
                                (0, 0, 255), is_best=hcm_best, show_gt=False)

            draw_stats_on_frame(frame3, "MoMask",
                                recon_var_momask_2, recon_var_momask_3,
                                (255, 0, 0), is_best=momask_best, show_gt=False)

            first = cv2.hconcat([frame1, frame2, frame3])

            # 保存视频时使用同样的大字体
            (text_w, text_h), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 
                                                   caption_font_scale, caption_thickness)
            text_x = (first.shape[1] - text_w) // 2
            overlay = first.copy()
            cv2.rectangle(overlay, (text_x - padding, box_y1), (text_x + text_w + padding, box_y2),
                          (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, first, 0.4, 0, first)
            cv2.putText(first, caption, (text_x, h - 14 - int(text_h * 0.2)),
                        cv2.FONT_HERSHEY_SIMPLEX, caption_font_scale, (255, 255, 255), caption_thickness)

            H, W = first.shape[:2]

            writer = cv2.VideoWriter(
                save_path,
                cv2.VideoWriter_fourcc(*'mp4v'),
                fps,
                (W, H)
            )

            writer.write(first)

            while True:
                ret1, frame1 = cap_gt.read()
                ret2, frame2 = cap_recon.read()
                ret3, frame3 = cap_momask.read()

                if not ret1 or not ret2 or not ret3:
                    break

                h = max(frame1.shape[0], frame2.shape[0], frame3.shape[0])

                if frame1.shape[0] != h:
                    w = int(frame1.shape[1] * h / frame1.shape[0])
                    frame1 = cv2.resize(frame1, (w, h))

                if frame2.shape[0] != h:
                    w = int(frame2.shape[1] * h / frame2.shape[0])
                    frame2 = cv2.resize(frame2, (w, h))

                if frame3.shape[0] != h:
                    w = int(frame3.shape[1] * h / frame3.shape[0])
                    frame3 = cv2.resize(frame3, (w, h))

                cv2.putText(frame1, "GT", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

                cv2.putText(frame2, "HCM-MG (Ours)", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

                cv2.putText(frame3, "MoMask", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)

                draw_stats_on_frame(frame1, "GT",
                                    gt_var_hcm_2, gt_var_hcm_3,
                                    (0, 255, 0), is_best=False, show_gt=True)

                draw_stats_on_frame(frame2, "HCM-MG",
                                    recon_var_hcm_2, recon_var_hcm_3,
                                    (0, 0, 255), is_best=hcm_best, show_gt=False)

                draw_stats_on_frame(frame3, "MoMask",
                                    recon_var_momask_2, recon_var_momask_3,
                                    (255, 0, 0), is_best=momask_best, show_gt=False)

                frame = cv2.hconcat([frame1, frame2, frame3])

                # 保存视频时使用同样的大字体
                (text_w, text_h), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 
                                                       caption_font_scale, caption_thickness)
                text_x = (frame.shape[1] - text_w) // 2
                overlay = frame.copy()
                cv2.rectangle(overlay, (text_x - padding, box_y1), (text_x + text_w + padding, box_y2),
                              (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
                cv2.putText(frame, caption, (text_x, h - 14 - int(text_h * 0.2)),
                            cv2.FONT_HERSHEY_SIMPLEX, caption_font_scale, (255, 255, 255), caption_thickness)

                writer.write(frame)

            writer.release()
            writer = None

            print("Saved:", save_path)

            cap_gt.release()
            cap_recon.release()
            cap_momask.release()

            cap_gt = cv2.VideoCapture(gt_path)
            cap_recon = cv2.VideoCapture(recon_path)
            cap_momask = cv2.VideoCapture(momask_path)

    cap_gt.release()
    cap_recon.release()
    cap_momask.release()

    idx = min(idx + 1, len(samples) - 1)

cv2.destroyAllWindows()