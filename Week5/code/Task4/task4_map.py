#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务4：构建可读回地图，另开进程验证，两类异常副本必须被拒绝"""
import os, json, csv, shutil
import numpy as np

W4, OUT = "week4_out", "week5_out"
A = 162
MAP  = f"{OUT}/map.npz"

def build_map(tag, ib, match_csv):
    """构建地图：关键帧 + 三维点 + 双向观测索引"""
    pts = np.load(f"{OUT}/dmin2/points_{tag}.npz")
    X, inl_rows, keep_rows = pts["X"], pts["inl_rows"], pts["keep_rows"]
    with open(match_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(f"{W4}/frames.json", encoding="utf-8") as f:
        man = {m["frame_idx"]: m for m in json.load(f)}
    da = np.load(f"{W4}/npz/frame_{A}.npz")
    db = np.load(f"{W4}/npz/frame_{ib}.npz")

    pt_id, xyz = [], []
    obs_pt, obs_kf, obs_kp, obs_u, obs_v, obs_des = [], [], [], [], [], []
    for new_id, (k, x) in enumerate(zip(keep_rows, X)):
        r = rows[inl_rows[k]]                    # 原行号追溯
        ia, ib_ = int(r["idx_a"]), int(r["idx_b"])
        pt_id.append(new_id); xyz.append(x)
        for kf, kp, u, v, des in [(0, ia, r["u_a"], r["v_a"], da["des"][ia]),
                                  (1, ib_, r["u_b"], r["v_b"], db["des"][ib_])]:
            obs_pt.append(new_id); obs_kf.append(kf); obs_kp.append(kp)
            obs_u.append(float(u)); obs_v.append(float(v)); obs_des.append(des)
    np.savez(MAP,
        kf_frame=np.array([A, ib]), kf_stamp=np.array([man[A]["stamp_ns"], man[ib]["stamp_ns"]]),
        K=man[A]["K"], D=man[A]["D"], R=pts["R"], t=pts["t"], C2=pts["C2"],
        scale_convention="monocular relative scale, ||t||=1",
        pt_id=np.array(pt_id), xyz=np.array(xyz),
        obs_pt=np.array(obs_pt), obs_kf=np.array(obs_kf), obs_kp=np.array(obs_kp),
        obs_u=np.array(obs_u), obs_v=np.array(obs_v),
        obs_des=np.array(obs_des), kf_nfeat=np.array([len(da["des"]), len(db["des"])]))
    print(f"地图已保存: {len(pt_id)} 个点, {len(obs_pt)} 条观测, 2 个关键帧")

# ---------- 读取入口（另开进程也只用这两个函数） ----------
def load_map(path=MAP):
    return np.load(path, allow_pickle=False)

def get_point(m, pid):
    """按点号取三维坐标与两端描述子"""
    i = list(m["pt_id"]).index(pid)
    sel = m["obs_pt"] == pid
    return m["xyz"][i], m["obs_des"][sel]

def validate(m):
    """校验：编号唯一、索引越界、观测完整"""
    errs = []
    if len(set(m["pt_id"].tolist())) != len(m["pt_id"]):
        errs.append("点号重复")
    for k, pid in enumerate(m["obs_pt"]):
        kf, kp = m["obs_kf"][k], m["obs_kp"][k]
        if kp >= m["kf_nfeat"][kf]:
            errs.append(f"观测{k}(点{pid}): 特征索引{kp}越界(行数{m['kf_nfeat'][kf]})")
    for pid in set(m["pt_id"].tolist()):
        if (m["obs_pt"] == pid).sum() != 2:
            errs.append(f"点{pid}: 观测数{(m['obs_pt']==pid).sum()}≠2（缺失观测）")
    return errs

if __name__ == "__main__":
    import sys
    tag = sys.argv[1] if len(sys.argv) > 1 else "AC"
    ib  = {"AB": 174, "AC": 199, "AD": 210}[tag]
    csv_path = {"AB": f"{W4}/match_pairs_ab.csv", "AC": f"{W4}/match_pairs.csv",
                "AD": f"{OUT}/match_pairs_ad.csv"}[tag]
    build_map(tag, ib, csv_path)

    # ---- 正常地图：完整回查一条记录 ----
    m = load_map()
    errs = validate(m)
    print("正常地图校验:", "通过" if not errs else errs)
    pid = int(m["pt_id"][0])
    x, des = get_point(m, pid)
    print(f"回查点 {pid}: 坐标 {np.round(x,3)}, 描述子 {des.shape}, "
          f"首端字节 {list(des[0][:4])}")
    print(f"  关键帧 {m['kf_frame']}, 采集戳 {list(m['kf_stamp'])}, 尺度约定 {m['scale_convention']}")

    # ---- 异常副本1：把一个特征索引改为描述子行数（越界） ----
    d = {k: v.copy() for k, v in m.items()}
    d["obs_kp"][0] = m["kf_nfeat"][m["obs_kf"][0]]
    np.savez(f"{OUT}/map_bad_index.npz", **d)
    e1 = validate(load_map(f"{OUT}/map_bad_index.npz"))
    print("副本1(索引越界)校验:", "拒绝 ✓" if e1 else "未检出 ✗", e1[:1])

    # ---- 异常副本2：删除一个地图点的一端观测 ----
    d = {k: v.copy() for k, v in m.items()}
    drop = 0
    for key in ["obs_pt","obs_kf","obs_kp","obs_u","obs_v","obs_des"]:
        d[key] = np.delete(d[key], drop, axis=0)
    np.savez(f"{OUT}/map_bad_obs.npz", **d)
    e2 = validate(load_map(f"{OUT}/map_bad_obs.npz"))
    print("副本2(缺失观测)校验:", "拒绝 ✓" if e2 else "未检出 ✗", e2[:1])
