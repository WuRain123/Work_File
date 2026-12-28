#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务3：三角化+五道质检+视差下限单变量复测+三维展示+PLY导出"""
import os, csv, json
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
from mpl_toolkits.mplot3d import Axes3D  # 注册3d投影
import matplotlib.pyplot as plt

W4, OUT = "week4_out", "week5_out"
A = 162
PAIRS = {"AB": (174, f"{W4}/match_pairs_ab.csv"),
         "AC": (199, f"{W4}/match_pairs.csv"),
         "AD": (210, f"{OUT}/match_pairs_ad.csv")}
with open(f"{W4}/frames.json", encoding="utf-8") as f:
    manifest = {m["frame_idx"]: m for m in json.load(f)}
K  = np.array(manifest[A]["K"]).reshape(3, 3)
Dc = np.array(manifest[A]["D"])

def run(tag, d_min, save_dir):
    ib, csv_path = PAIRS[tag]
    epi = np.load(f"{OUT}/epipolar_{tag}.npz")
    R, t, mask = epi["R"], epi["t"], epi["mask2"]
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    p1r = np.array([[float(r["u_a"]), float(r["v_a"])] for r in rows])
    p2r = np.array([[float(r["u_b"]), float(r["v_b"])] for r in rows])
    inl = mask > 0
    p1 = cv2.undistortPoints(p1r[inl].reshape(-1,1,2), K, Dc).reshape(-1,2)
    p2 = cv2.undistortPoints(p2r[inl].reshape(-1,1,2), K, Dc).reshape(-1,2)
    p1u = (K @ np.hstack([p1, np.ones((len(p1),1))]).T).T[:, :2]   # 去畸变像素
    p2u = (K @ np.hstack([p2, np.ones((len(p2),1))]).T).T[:, :2]

    # 三角化（相机1为参考系，归一化坐标）
    P1m = np.hstack([np.eye(3), np.zeros((3,1))])
    P2m = np.hstack([R, t])
    X4 = cv2.triangulatePoints(P1m, P2m, p1.T, p2.T)
    w = X4[3]
    X = (X4[:3] / np.where(np.abs(w) < 1e-12, np.nan, w)).T        # (N,3)
    C2 = (-R.T @ t).ravel()                                        # 相机2中心
    res = {"finite": 0, "depth": 0, "angle": 0, "reproj": 0, "disp": 0}
    keep = []
    for k in range(len(X)):
        x = X[k]
        if not np.all(np.isfinite(x)) or abs(w[k]) < 1e-12:
            res["finite"] += 1; continue
        x2 = R @ x + t.ravel()
        if x[2] <= 0 or x2[2] <= 0:
            res["depth"] += 1; continue
        v1 = x / np.linalg.norm(x); v2 = (x - C2) / np.linalg.norm(x - C2)
        ang = np.degrees(np.arccos(np.clip(v1 @ v2, -1, 1)))
        if ang < 0.5:
            res["angle"] += 1; continue
        r1 = K @ x; r1 = r1[:2] / r1[2]
        r2 = K @ x2; r2 = r2[:2] / r2[2]
        e1 = np.linalg.norm(r1 - p1u[k]); e2 = np.linalg.norm(r2 - p2u[k])
        if e1 > 2.0 or e2 > 2.0:
            res["reproj"] += 1; continue
        if np.linalg.norm(p1u[k] - p2u[k]) < d_min:
            res["disp"] += 1; continue
        keep.append((k, x, ang, max(e1, e2)))

    n0 = int(inl.sum())
    print(f"\n=== {tag} 视差下限{d_min}px ===  内点 {n0} → 保留 {len(keep)}")
    print(f"  拒绝: 非有限 {res['finite']}, 负深度 {res['depth']}, "
          f"夹角<0.5° {res['angle']}, 重投影>2px {res['reproj']}, 视差<{d_min}px {res['disp']}")

    os.makedirs(save_dir, exist_ok=True)
    pts_keep = np.array([k[1] for k in keep]) if keep else np.zeros((0,3))
    np.savez(os.path.join(save_dir, f"points_{tag}.npz"),
             X=pts_keep, R=R, t=t, C2=C2,
             inl_rows=np.where(inl)[0], keep_rows=np.array([k[0] for k in keep]))
    # 分布图：保留点在图A中的分布
    plt.figure(figsize=(6,4))
    if keep:
        pu = p1u[[k[0] for k in keep]]
        plt.scatter(pu[:,0], pu[:,1], s=4, c='g')
    plt.gca().invert_yaxis(); plt.title(f"{tag} retained points (d_min={d_min})")
    plt.savefig(os.path.join(save_dir, f"dist_{tag}.png"), dpi=120); plt.close()
    return len(keep), pts_keep, R, t, C2

# 三组跑一遍（默认视差下限2px）
results = {}
for tag in PAIRS:
    results[tag] = run(tag, 2.0, f"{OUT}/dmin2")

# 单变量复测：仅把视差下限改为5px
print("\n--- 单变量复测：只改视差下限 2px -> 5px ---")
for tag in PAIRS:
    run(tag, 5.0, f"{OUT}/dmin5")

# 选取有效点最多的组做三维展示
tag = max(results, key=lambda g: results[g][0])
print(f"\n最终选择: {tag}（有效点 {results[tag][0]} 个）")
_, X, R, t, C2 = results[tag]

# 三维展示：筛选前后的点 + 两个相机中心与光轴
epi = np.load(f"{OUT}/epipolar_{tag}.npz")
fig = plt.figure(figsize=(8,6)); ax = fig.add_subplot(111, projection='3d')
if len(X):
    ax.scatter(X[:,0], X[:,1], X[:,2], s=2, c='b', label='retained points')
for C, name, col in [(np.zeros(3), "cam1", 'r'), (C2, "cam2", 'g')]:
    ax.scatter(*C, s=80, c=col, marker='^', label=name)
    ax.quiver(*C, 0, 0, 1, length=0.3, color=col)   # 光轴朝+z
ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
ax.legend(); ax.set_title(f"{tag} sparse map (monocular relative scale)")
plt.savefig(f"{OUT}/map3d_{tag}.png", dpi=150); plt.close()

# 导出PLY
with open(f"{OUT}/map_{tag}.ply", "w") as f:
    f.write(f"ply\nformat ascii 1.0\nelement vertex {len(X)}\n"
            "property float x\nproperty float y\nproperty float z\nend_header\n")
    for x in X:
        f.write(f"{x[0]} {x[1]} {x[2]}\n")
print(f"PLY 顶点数 {len(X)}，与有效点数一致。坐标为单目相对尺度。")
