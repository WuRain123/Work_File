#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务3：A-C 复测，比较相隔 12 帧与 37 帧的匹配质量，输出两组 CSV"""
import os, csv
import numpy as np
import cv2
from task2_match import load, mutual_match, to_kps, OUT

A, B, C = 162, 174, 199
HEADER = ["image_a", "image_b", "idx_a", "idx_b",
          "u_a", "v_a", "u_b", "v_b", "hamming"]

def run_pair(idx_a, idx_b, tag):
    pts_a, des_a = load(idx_a)
    pts_b, des_b = load(idx_b)
    pairs, dist, fwd = mutual_match(des_a, des_b)

    # 写 CSV
    csv_path = os.path.join(OUT, f"match_pairs{tag}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        for i, j, h in pairs:
            w.writerow({
                "image_a": idx_a, "image_b": idx_b,
                "idx_a": i, "idx_b": j,
                "u_a": f"{pts_a[i][0]:.2f}", "v_a": f"{pts_a[i][1]:.2f}",
                "u_b": f"{pts_b[j][0]:.2f}", "v_b": f"{pts_b[j][1]:.2f}",
                "hamming": h,
            })

    # 位移（各自原图坐标计算，不含拼图偏移）
    disp = np.linalg.norm(pts_a[[p[0] for p in pairs]] -
                          pts_b[[p[1] for p in pairs]], axis=1)
    med = float(np.median(disp)) if len(disp) else 0.0

    # 空间分布：把 A 帧 3x3 分格，统计每格保留点数
    h_img, w_img = cv2.imread(os.path.join(OUT, "png",
                              f"frame_{idx_a}.png")).shape[:2]
    grid = np.zeros((3, 3), int)
    for i, j, h in pairs:
        r = min(int(pts_a[i][1] / (h_img / 3)), 2)
        c = min(int(pts_a[i][0] / (w_img / 3)), 2)
        grid[r, c] += 1

    n_cand = len(pts_a)
    print(f"\n=== {idx_a}->{idx_b} ===")
    print(f"候选 {n_cand}, 保留 {len(pairs)}, "
          f"保留率 {len(pairs)/n_cand:.2%}, 位移中位数 {med:.1f}px")
    print("保留点分布(3x3格):\n", grid)

    # 连线图
    img_a = cv2.imread(os.path.join(OUT, "png", f"frame_{idx_a}.png"))
    img_b = cv2.imread(os.path.join(OUT, "png", f"frame_{idx_b}.png"))
    dm = [cv2.DMatch(i, j, h) for i, j, h in pairs]
    dm_show = dm[::max(len(dm) // 20, 1)]   # 抽稀显示约 20 条
    vis = cv2.drawMatches(img_a, to_kps(pts_a), img_b, to_kps(pts_b),
                          dm_show, None,
                          matchColor=(0, 0, 255),
                          singlePointColor=(0, 255, 0),
                          matchesThickness=2,
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imwrite(os.path.join(OUT, "matches", f"a{tag[1:]}_mutual.png"), vis)
    return n_cand, len(pairs), med

ab = run_pair(A, B, "_ab")
ac = run_pair(A, C, "")

# 对照表（报告用）
print("\n| 帧对 | 间隔 | 候选数 | 保留数 | 保留率 | 位移中位数 |")
print("| --- | --- | --- | --- | --- | --- |")
print(f"| A–B | 12 帧 | {ab[0]} | {ab[1]} | {ab[1]/ab[0]:.2%} | {ab[2]:.1f}px |")
print(f"| A–C | 37 帧 | {ac[0]} | {ac[1]} | {ac[1]/ac[0]:.2%} | {ac[2]:.1f}px |")

# CSV 读回核对示例
with open(os.path.join(OUT, "match_pairs_ab.csv"), encoding="utf-8") as f:
    row = next(csv.DictReader(f))
print("\n读回核对:", row)
