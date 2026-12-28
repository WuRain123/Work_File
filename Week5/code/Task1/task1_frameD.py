#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务1：提取D帧特征，完成A-D匹配，输出三组候选对照表"""
import os, csv, json
import numpy as np
import cv2
import rosbag
from task2_match import load, mutual_match, LUT   # 复用Week4

BAG   = "project1_camera_loop.bag"
W4    = "week4_out"
OUT   = "week5_out"
TOPIC_IMG  = "/ascamera_hp60c_ln_1/rgb/image0"
TOPIC_INFO = "/ascamera_hp60c_ln_1/rgb/camera_info"
A, B, C, D = 162, 174, 199, 210
os.makedirs(OUT, exist_ok=True)

# ---------- 1. 从bag提取D帧 ----------
info_msg, img_msg, idx = None, None, -1
with rosbag.Bag(BAG) as bag:
    for topic, msg, t in bag.read_messages(topics=[TOPIC_IMG, TOPIC_INFO]):
        if topic == TOPIC_INFO:
            info_msg = msg            # 标定内容一致，任取一条
        else:
            idx += 1
            if idx == D:
                img_msg = msg
            if idx > D and img_msg is not None:
                break

ch = {"bgr8": 3, "rgb8": 3, "mono8": 1}[img_msg.encoding]
arr = np.frombuffer(img_msg.data, np.uint8).reshape(img_msg.height, img_msg.step)
bgr = arr[:, : img_msg.width * ch].reshape(img_msg.height, img_msg.width, ch).copy()
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
cv2.imwrite(os.path.join(OUT, f"frame_{D}.png"), bgr)

orb = cv2.ORB_create(nfeatures=1000, WTA_K=2)      # 沿用Week4参数
kp, des = orb.detectAndCompute(gray, None)
pts = np.array([p.pt for p in kp], dtype=np.float32)
np.savez(os.path.join(W4, "npz", f"frame_{D}.npz"), pts=pts, des=des,
         stamp_ns=np.int64(img_msg.header.stamp.to_nsec()), frame_idx=np.int64(D))
print(f"D帧(#{D}): 提取关键点 {len(kp)} 个, 时间戳 {img_msg.header.stamp.to_nsec()}")

# ---------- 2. A-D 互选匹配 ----------
pts_a, des_a = load(A)
pairs, dist, fwd = mutual_match(des_a, des)
with open(os.path.join(OUT, "match_pairs_ad.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["image_a","image_b","idx_a","idx_b","u_a","v_a","u_b","v_b","hamming"])
    for i, j, h in pairs:
        w.writerow([A, D, i, j, f"{pts_a[i][0]:.2f}", f"{pts_a[i][1]:.2f}",
                    f"{pts[j][0]:.2f}", f"{pts[j][1]:.2f}", h])

# ---------- 3. 三组对照表 ----------
def stats(csv_path, pts_a):
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ua = np.array([float(r["u_a"]) for r in rows]); va = np.array([float(r["v_a"]) for r in rows])
    ub = np.array([float(r["u_b"]) for r in rows]); vb = np.array([float(r["v_b"]) for r in rows])
    disp = np.sqrt((ua-ub)**2 + (va-vb)**2)
    grid = set()
    for x, y in zip(ua, va):
        grid.add((min(int(y/160), 2), min(int(x/(640/3)), 2)))   # 与Week4相同的3x3划分
    return len(rows), float(np.median(disp)), len(grid)

nA = len(load(A)[0])
print("\n| 图对 | 帧号 | A特征数 | B端特征数 | 互选匹配数 | 位移中位数 | A图有匹配网格数(共9) |")
print("| --- | --- | --- | --- | --- | --- | --- |")
for name, b_idx, csv_path, pts_b in [
        ("A–B", B, f"{W4}/match_pairs_ab.csv", load(B)[0]),
        ("A–C", C, f"{W4}/match_pairs.csv",    load(C)[0]),
        ("A–D", D, f"{OUT}/match_pairs_ad.csv", pts)]:
    n, med, g = stats(csv_path, pts_a)
    print(f"| {name} | {A}–{b_idx} | {nA} | {len(pts_b)} | {n} | {med:.1f}px | {g} |")
print("\n预测(任务3回填前)：间隔最长的A–D视差最大、三角化角度最好，预期有效点最多；"
      "A–B匹配最多但视差小，深度可能不稳定。")
