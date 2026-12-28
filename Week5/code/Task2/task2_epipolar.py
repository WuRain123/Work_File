#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务2：估计本质矩阵与相对位姿，绘制对极线并计算点线距离"""
import os, csv, json
import numpy as np
import cv2

W4, OUT = "week4_out", "week5_out"
A = 162
PAIRS = [("AB", A, 174, f"{W4}/match_pairs_ab.csv"),
         ("AC", A, 199, f"{W4}/match_pairs.csv"),
         ("AD", A, 210, f"{OUT}/match_pairs_ad.csv")]

with open(f"{W4}/frames.json", encoding="utf-8") as f:
    manifest = {m["frame_idx"]: m for m in json.load(f)}
K  = np.array(manifest[A]["K"]).reshape(3, 3)
Dc = np.array(manifest[A]["D"])
print("标定核验: K[0,0]=%.2f K[1,1]=%.2f 主点=(%.1f,%.1f) 畸变模型=%s D=%s"
      % (K[0,0], K[1,1], K[0,2], K[1,2], manifest[A]["distortion_model"], list(Dc)))

def load_pixels(csv_path, idx_a):
    """按原行号读取匹配像素（行号=CSV数据行序号）"""
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    p1 = np.array([[float(r["u_a"]), float(r["v_a"])] for r in rows])
    p2 = np.array([[float(r["u_b"]), float(r["v_b"])] for r in rows])
    assert all(int(r["image_a"]) == idx_a for r in rows)
    return rows, p1, p2

summary = {}
for tag, ia, ib, csv_path in PAIRS:
    rows, p1_raw, p2_raw = load_pixels(csv_path, ia)
    # 两端像素校正到同一约定：去畸变后的归一化相机坐标
    p1 = cv2.undistortPoints(p1_raw.reshape(-1,1,2), K, Dc).reshape(-1,2)
    p2 = cv2.undistortPoints(p2_raw.reshape(-1,1,2), K, Dc).reshape(-1,2)

    # 阶段1：RANSAC 稳健估计本质矩阵（阈值0.002为归一化坐标单位，约1.2像素/焦距）
    E, mask1 = cv2.findEssentialMat(p1, p2, focal=1.0, pp=(0,0),
                                    method=cv2.RANSAC, prob=0.999, threshold=0.002)
    # 阶段2：恢复相对位姿（recoverPose 自带手性检查，产生第二阶段掩码）
    _, R, t, mask2 = cv2.recoverPose(E, p1, p2, mask=mask1)

    # 几何自检
    ortho = np.abs(R @ R.T - np.eye(3)).max()
    det   = np.linalg.det(R)
    tnorm = np.linalg.norm(t)
    print(f"\n=== {tag} ({ia}->{ib}) ===")
    print(f"RANSAC内点 {int(mask1.sum())}/{len(p1)}, recoverPose内点 {int(mask2.sum())}")
    print(f"正交性误差 {ortho:.2e}, det(R)={det:.6f}, ||t||={tnorm:.4f}（单位向量=相对尺度）")

    np.savez(f"{OUT}/epipolar_{tag}.npz", E=E, R=R, t=t,
             mask1=mask1.ravel(), mask2=mask2.ravel())
    summary[tag] = (E, R, t, mask2.ravel())

    # ---- 对极线（去畸变像素坐标）：F = K2^-T E K1^-1，ℓ2 = F x1 ----
    Fm = np.linalg.inv(K).T @ E @ np.linalg.inv(K)
    img1 = cv2.imread(f"{W4}/png/frame_{ia}.png")        # A帧总在Week4产物里
    p2img = f"{W4}/png/frame_{ib}.png"
    img2 = cv2.imread(p2img) if os.path.exists(p2img) else cv2.imread(f"{OUT}/frame_{ib}.png")  # D帧在本周目录
    # 从分布在不同位置的内点中抽 8 条
    inl = np.where(mask2.ravel() > 0)[0]
    pick = inl[np.linspace(0, len(inl)-1, min(8, len(inl))).astype(int)]
    vis = np.hstack([img1, img2])
    recs = []
    for r in pick:
        x1 = np.array([p1[r][0], p1[r][1], 1.0])
        l = Fm @ (K @ x1)  # F作用于像素坐标                       # ℓ2 = F x1
        a, b, c = l
        denom = np.hypot(a, b)
        if denom < 1e-12:
            print(f"行{r}: 分母接近零，标记无效"); continue
        # 点线距离（用图2中去畸变后的对应像素计算）
        p2u = cv2.undistortPoints(p2_raw[r].reshape(1,1,2), K, Dc).reshape(2)
        u2 = K @ np.array([p2u[0], p2u[1], 1.0])
        d = abs(a*u2[0] + b*u2[1] + c) / denom
        recs.append((r, *p1_raw[r], a, b, c, d))
        # 画图1上的点与图2上的对极线
        p1pix = (K @ np.array([p1[r][0], p1[r][1], 1.0])).astype(int)
        cv2.circle(vis, tuple(p1pix[:2]), 4, (0,0,255), -1)
        x0, x1_ = 0, img2.shape[1]
        y0, y1_ = int(-c/b), int(-(a*x1_+c)/b) if abs(b) > 1e-9 else (0, 0)
        cv2.line(vis, (img1.shape[1]+x0, y0), (img1.shape[1]+x1_, y1_), (0,255,0), 1)
    cv2.imwrite(f"{OUT}/epilines_{tag}.png", vis)
    with open(f"{OUT}/epiline_dist_{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row","u1","v1","a","b","c","dist_px"])
        w.writerows(recs)
    print(f"对极线距离(应≈0~2px): " + " ".join(f"{r[0]}:{r[-1]:.1f}" for r in recs))

print("\n说明：t 只有方向没有长度（单目尺度不确定），因此不能据此报告小车行驶了多少米。")
