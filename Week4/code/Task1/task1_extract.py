#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务1：读取 project1_camera_loop.bag，提取 A/B/C 三帧的 ORB 特征"""
import os, json
import numpy as np
import cv2
import rosbag

BAG        = "project1_camera_loop.bag"
OUT        = "week4_out"
TOPIC_IMG  = "/ascamera_hp60c_ln_1/rgb/image0"
TOPIC_INFO = "/ascamera_hp60c_ln_1/rgb/camera_info"
FRAMES     = {"A": 162, "B": 174, "C": 199}   # 按 image0 读取顺序从 0 编号

os.makedirs(os.path.join(OUT, "png"), exist_ok=True)
os.makedirs(os.path.join(OUT, "npz"), exist_ok=True)
os.makedirs(os.path.join(OUT, "keypoints"), exist_ok=True)

ORB_PARAMS = dict(nfeatures=1000, WTA_K=2)     # 全班统一，其余默认

def img_to_bgr(msg):
    """手动解码 sensor_msgs/Image（避免 cv_bridge 依赖），兼容 step 填充"""
    ch = {"bgr8": 3, "rgb8": 3, "mono8": 1}[msg.encoding]
    arr = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    arr = arr[:, : msg.width * ch].reshape(msg.height, msg.width, ch).copy()
    if msg.encoding == "rgb8":
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    elif msg.encoding == "mono8":
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    return arr

# ---------- 第一遍：只扫描时间戳，建立配对关系 ----------
img_stamps, info_stamps = [], {}
with rosbag.Bag(BAG) as bag:
    for topic, msg, t in bag.read_messages(topics=[TOPIC_IMG, TOPIC_INFO]):
        if topic == TOPIC_IMG:
            img_stamps.append(msg.header.stamp.to_nsec())
        else:
            info_stamps[msg.header.stamp.to_nsec()] = msg   # 标定重复可覆盖，内容一致

n_img = len(img_stamps)
paired  = [s for s in img_stamps if s in info_stamps]
missing = [s for s in img_stamps if s not in info_stamps]
extra   = len(info_stamps) - len(set(img_stamps) & set(info_stamps))
print(f"image0: {n_img} 条, camera_info: {len(info_stamps)} 条")
print(f"精确配对成功 {len(paired)} 对, 缺标定 {len(missing)} 帧, 多出标定 {extra} 条")
# 两路消息数相差一条的处理：以图像为准按 header.stamp 精确配对，
# 多出的标定丢弃；任一图像找不到对应标定则报错退出
if missing:
    raise RuntimeError(f"有 {len(missing)} 帧图像缺少对应标定，帧号: "
                       f"{[img_stamps.index(s) for s in missing]}")

# ---------- 第二遍：只处理 A/B/C 三帧 ----------
orb = cv2.ORB_create(**ORB_PARAMS)
targets = {v: k for k, v in FRAMES.items()}
manifest = []
idx = -1
with rosbag.Bag(BAG) as bag:
    for topic, msg, t in bag.read_messages(topics=[TOPIC_IMG]):
        idx += 1
        if idx not in targets:
            continue
        name = targets[idx]
        info = info_stamps[msg.header.stamp.to_nsec()]

        bgr  = img_to_bgr(msg)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        png_rel = f"png/frame_{idx}.png"
        cv2.imwrite(os.path.join(OUT, png_rel), bgr)          # PNG 无损

        kp, des = orb.detectAndCompute(gray, None)
        pts = np.array([p.pt for p in kp], dtype=np.float32)  # (N,2) u=列 v=行
        assert len(kp) == len(des), "关键点与描述子行数必须一一对应"

        np.savez(os.path.join(OUT, "npz", f"frame_{idx}.npz"),
                 pts=pts, des=des,
                 stamp_ns=np.int64(msg.header.stamp.to_nsec()),
                 frame_idx=np.int64(idx))

        vis = cv2.drawKeypoints(bgr, kp, None, color=(0, 255, 0))
        cv2.imwrite(os.path.join(OUT, "keypoints", f"frame_{idx}_kp.png"), vis)

        manifest.append({
            "frame": name,
            "frame_idx": idx,
            "image_path": png_rel,
            "stamp_ns": msg.header.stamp.to_nsec(),
            "width": msg.width,
            "height": msg.height,
            "frame_id": msg.header.frame_id,
            "encoding": msg.encoding,
            "K": list(info.K),
            "D": list(info.D),
            "distortion_model": info.distortion_model,
            "n_keypoints": len(kp),
            "opencv_version": cv2.__version__,
            "orb_params": ORB_PARAMS,
        })
        print(f"帧 {name}(#{idx}): 尺寸 {msg.width}x{msg.height}, "
              f"编码 {msg.encoding}, frame_id={msg.header.frame_id}, "
              f"提取关键点 {len(kp)} 个")

with open(os.path.join(OUT, "frames.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)
print("完成：frames.json / PNG / NPZ / 关键点图已输出到", OUT)
