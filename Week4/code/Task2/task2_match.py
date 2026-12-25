#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务2：A-B 匹配。自行实现汉明距离、最近邻与双向一致性筛选"""
import os
import numpy as np
import cv2

OUT = "week4_out"
A, B = 162, 174
os.makedirs(os.path.join(OUT, "matches"), exist_ok=True)

# 8 位弹出表：一个字节里有几个 1
LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

def load(idx):
    d = np.load(os.path.join(OUT, "npz", f"frame_{idx}.npz"))
    return d["pts"], d["des"]

def hamming_matrix(a, b):
    """a:(Na,32) b:(Nb,32) uint8 -> (Na,Nb) int32 汉明距离（按位异或后数 1）"""
    xor = np.bitwise_xor(a[:, None, :], b[None, :, :])
    return LUT[xor].sum(axis=2).astype(np.int32)

def mutual_match(des_a, des_b):
    dist = hamming_matrix(des_a, des_b)
    fwd  = dist.argmin(axis=1)          # A 的每个点找 B 中最近者；并列取较小编号
    back = dist.argmin(axis=0)          # B 的每个点反查 A 中最近者
    pairs = []
    for i, j in enumerate(fwd):
        if back[j] == i:                # 互选成功才保留
            pairs.append((i, int(j), int(dist[i, j])))
    return pairs, dist, fwd

def to_kps(pts):
    return [cv2.KeyPoint(float(u), float(v), 1.0) for u, v in pts]

pts_a, des_a = load(A)
pts_b, des_b = load(B)
img_a = cv2.imread(os.path.join(OUT, "png", f"frame_{A}.png"))
img_b = cv2.imread(os.path.join(OUT, "png", f"frame_{B}.png"))

pairs, dist, fwd = mutual_match(des_a, des_b)
n_cand, n_keep = len(pts_a), len(pairs)
print(f"候选总数 {n_cand}, 保留 {n_keep}, 剔除 {n_cand - n_keep}, "
      f"保留率 {n_keep / n_cand:.2%}")

kp_a, kp_b = to_kps(pts_a), to_kps(pts_b)

# 筛选前：所有候选连线
dm_all = [cv2.DMatch(i, int(fwd[i]), 0) for i in range(n_cand)]
vis_all = cv2.drawMatches(img_a, kp_a, img_b, kp_b, dm_all, None,
                          matchColor=(0, 0, 255),          # 红色连线
                          singlePointColor=(0, 255, 0),    # 绿色特征点
                          matchesThickness=2,
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
cv2.imwrite(os.path.join(OUT, "matches", "ab_all.png"), vis_all)

# 筛选后：仅保留互选成功的连线（抽稀显示约 20 条，保持图面简洁；
# 数据全量在 match_pairs CSV 中，连线图仅抽样展示）
dm_keep = [cv2.DMatch(i, j, h) for i, j, h in pairs]
dm_show = dm_keep[::max(len(dm_keep) // 20, 1)]
vis_keep = cv2.drawMatches(img_a, kp_a, img_b, kp_b, dm_show, None,
                           matchColor=(0, 0, 255),
                           singlePointColor=(0, 255, 0),
                           matchesThickness=2,
                           flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
cv2.imwrite(os.path.join(OUT, "matches", "ab_mutual.png"), vis_keep)
print("连线图已保存:", os.path.join(OUT, "matches"))

# 独立核对一条保留记录：用纯 Python 重新算一次汉明距离
i, j, h = pairs[0]
xor_check = sum(bin(x ^ y).count("1") for x, y in zip(des_a[i], des_b[j]))
print(f"独立核对: 保留对 A[{i}]->B[{j}], 矩阵距离 {h}, 独立计算 {xor_check}, "
      f"{'一致' if xor_check == h else '不一致!'}")

# 一条剔除记录的往返编号示例
removed = [i for i in range(n_cand) if all(i != p[0] for p in pairs)]
if removed:
    i = removed[0]
    j = int(fwd[i])
    print(f"剔除示例: A[{i}] -> B[{j}] 距离 {int(dist[i, j])}, "
          f"但 B[{j}] 反查得到 A[{int(dist[:, j].argmin())}]，互选失败")
np.save(os.path.join(OUT, "matches", "ab_pairs.npy"), np.array(pairs))
