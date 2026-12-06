import os
import cv2
import shutil

# =========================
# ROOT CONFIG
# =========================
ROOT = "/media/ubuntu/1DAC0780097AC0AC1/lushbng/research/work5_t2v/momask-codes-main1/checkpoints/t2m/rvq_my1/vis"
MOMASK_ROOT = "checkpoints/t2m/rvq_nq6_dc512_nc512_noshare_qdp0.2/vis"

COMPARE_ROOT = os.path.join(ROOT, "compare_three")
os.makedirs(COMPARE_ROOT, exist_ok=True)

samples = sorted([
    os.path.join(ROOT, d)
    for d in os.listdir(ROOT)
    if os.path.isdir(os.path.join(ROOT, d))
])

if len(samples) == 0:
    print("No samples found!")
    exit()

idx = 0
paused = False

# =========================
# MAIN LOOP
# =========================
while True:

    sample_dir = samples[idx]
    sample_name = os.path.basename(sample_dir)

    gt_path = os.path.join(sample_dir, "gt.mp4")
    recon_path = os.path.join(sample_dir, "recon.mp4")
    momask_path = os.path.join(MOMASK_ROOT, sample_name, "recon.mp4")
    caption_path = os.path.join(sample_dir, "caption.txt")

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
    print(f"Sample {idx + 1}/{len(samples)}")
    print(sample_dir)
    print(caption)
    print("Keys: [SPACE] Pause  [n] Next  [p] Prev  [s] Save  [q] Quit")

    writer = None

    # =========================
    # INNER PLAY LOOP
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

            # -----------------------------
            # resize to same height
            # -----------------------------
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

            # -----------------------------
            # labels
            # -----------------------------
            cv2.putText(frame1, "GT", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.putText(frame2, "Recon", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            cv2.putText(frame3, "MoMask", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

            frame = cv2.hconcat([frame1, frame2, frame3])

            # caption overlay
            cv2.putText(frame, caption, (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2)


            display_frame=frame.copy()
            max_display_w = 1600  # 你可以改 1200 / 1920
            h, w = display_frame.shape[:2]

            if w > max_display_w:
                scale = max_display_w / w
                display_frame = cv2.resize(
                    display_frame,
                    (int(w * scale), int(h * scale))
                )

            cv2.imshow("GT vs HCMMG vs MoMask", display_frame)

            if writer is not None:
                writer.write(frame)

        # -----------------------------
        # key control
        # -----------------------------
        key = cv2.waitKey(0 if paused else int(1000 / fps)) & 0xFF

        # quit
        if key == ord('q'):
            cap_gt.release()
            cap_recon.release()
            cap_momask.release()
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()
            exit()

        # next sample
        elif key == ord('n'):
            break

        # prev sample
        elif key == ord('p'):
            idx = max(0, idx - 2)
            break

        # pause
        elif key == ord(' '):
            paused = not paused
            print("Paused:", paused)

        # =====================================================
        # SAVE VIDEO
        # =====================================================
        elif key == ord('s'):

            save_dir = os.path.join(COMPARE_ROOT, sample_name)
            os.makedirs(save_dir, exist_ok=True)

            save_path = os.path.join(save_dir, "compare.mp4")
            print("Saving:", save_path)

            # -----------------------------
            # copy metadata
            # -----------------------------
            exts = [".txt", ".npy", ".bvh", ".mpt", ".mp4"]

            for f in os.listdir(sample_dir):
                if f == "compare.mp4":
                    continue
                if any(f.endswith(e) for e in exts):
                    src = os.path.join(sample_dir, f)
                    dst = os.path.join(save_dir, f)
                    shutil.copy2(src, dst)
# =============================
# copy MoMask sample files
# =============================
momask_sample_dir = os.path.join(MOMASK_ROOT, sample_name)

if os.path.exists(momask_sample_dir):
    for f in os.listdir(momask_sample_dir):
        if any(f.endswith(e) for e in exts):
            src = os.path.join(momask_sample_dir, f)
            dst = os.path.join(save_dir, "momask_" + f)
            shutil.copy2(src, dst)
            # -----------------------------
            # reset video
            # -----------------------------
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

            first = cv2.hconcat([frame1, frame2, frame3])

            cv2.putText(first, caption, (20, 30),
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
            # full write loop
            # -----------------------------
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
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                cv2.putText(frame2, "Recon", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                cv2.putText(frame3, "MoMask", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

                frame = cv2.hconcat([frame1, frame2, frame3])

                cv2.putText(frame, caption, (20, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255, 255, 255), 2)

                writer.write(frame)

            writer.release()
            writer = None

            print("Saved:", save_path)

            # reset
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