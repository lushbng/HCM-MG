from os.path import join as pjoin

# ======================
# CONFIG
# ======================
data_root = "dataset/HumanML3D"   # 改成你的 HumanML3D / KIT
text_dir = pjoin(data_root, "texts")
test_file = pjoin(data_root, "test.txt")


# ======================
# 1. 读取 test.txt
# ======================
with open(test_file, "r") as f:
    motion_ids = [line.strip() for line in f if line.strip()]

print("Motion count:", len(motion_ids))


# ======================
# 2. 统计 caption 总数
# ======================
total_caption = 0
missing = 0

for mid in motion_ids:
    txt_path = pjoin(text_dir, mid + ".txt")

    try:
        with open(txt_path, "r") as f:
            lines = [l.strip() for l in f if l.strip()]
        total_caption += len(lines)
    except FileNotFoundError:
        missing += 1

print("\n===== RESULT =====")
print("Total motions   :", len(motion_ids))
print("Total captions  :", total_caption)
print("Missing files   :", missing)
print("Avg captions/motion:", total_caption / len(motion_ids))