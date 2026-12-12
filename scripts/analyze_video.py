#!/usr/bin/env python3
"""视频分析：分辨率/时长/帧率、镜头固定与抖动、切镜点、运动幅度、曝光变化、模式推荐。

用法: analyze_video.py <video> [--json]
输出 JSON（默认即 JSON）。
"""
import argparse
import json
import sys

import cv2
import numpy as np


def block_shift(prev_gray, gray):
    """分块相位相关 + 中位数，估计全局平移（抗局部运动物体干扰）。

    返回 (dx, dy) 像素位移；无可用块时返回 (0, 0)。
    """
    h, w = gray.shape
    scale = 1.0
    if w > 640:
        scale = 640.0 / w
        size = (640, int(h * scale))
        prev_gray = cv2.resize(prev_gray, size)
        gray = cv2.resize(gray, size)
        h, w = gray.shape
    shifts = []
    for gy in range(3):
        for gx in range(4):
            y0, y1 = gy * h // 3, (gy + 1) * h // 3
            x0, x1 = gx * w // 4, (gx + 1) * w // 4
            a = prev_gray[y0:y1, x0:x1].astype(np.float32)
            b = gray[y0:y1, x0:x1].astype(np.float32)
            if a.std() < 3:
                continue
            win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
            (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
            if resp > 0.3:
                shifts.append((dx, dy))
    if not shifts:
        return 0.0, 0.0
    dx, dy = np.median(shifts, axis=0)
    return float(dx / scale), float(dy / scale)


def analyze(path, sample_step=1, max_frames=2000):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"无法打开视频: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    prev_gray = None
    diff_energies = []      # 每帧平均绝对差
    shifts = []             # 分块中位数全局位移 (dx, dy)
    means = []              # 每帧平均亮度
    cut_points = []         # 切镜帧号
    idx = 0
    analyzed = 0

    while analyzed < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % sample_step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            means.append(float(gray.mean()))
            if prev_gray is not None:
                diff = cv2.absdiff(gray, prev_gray)
                energy = float(diff.mean())
                diff_energies.append(energy)
                if energy > 25.0:
                    cut_points.append(idx)
                shifts.append(block_shift(prev_gray, gray))
            prev_gray = gray
            analyzed += 1
        idx += 1
    cap.release()

    duration = total / fps if fps else 0.0
    diff_arr = np.array(diff_energies) if diff_energies else np.zeros(1)
    shift_arr = np.array(shifts) if shifts else np.zeros((1, 2))
    shift_mag = np.sqrt((shift_arr ** 2).sum(axis=1))
    mean_arr = np.array(means) if means else np.zeros(1)

    median_shift = float(np.median(shift_mag))
    mean_shift = float(shift_mag.mean())
    # 镜头判定：中位全局位移 < 0.5px 视为固定；均值大且方向一致为移动镜头
    if median_shift < 0.5 and mean_shift < 1.5:
        camera = "fixed"
    elif median_shift >= 0.5:
        camera = "moving"
    else:
        camera = "shaky"
    jitter = float(shift_mag.std())

    motion_energy = float(np.median(diff_arr))
    motion_p90 = float(np.percentile(diff_arr, 90))
    if motion_energy < 0.3:
        motion_level = "very_low"     # 微运动：水波/云层/呼吸
    elif motion_energy < 2.0:
        motion_level = "low"
    elif motion_energy < 8.0:
        motion_level = "medium"
    else:
        motion_level = "high"

    exposure_drift = float(mean_arr.max() - mean_arr.min()) if len(mean_arr) else 0.0

    # 模式与参数推荐
    if camera != "fixed":
        rec_mode, rec_stab = "standard", True
        rec_reason = "镜头非固定，先开启 stabilization 做平移配准补偿，避免相机运动误判"
    elif motion_level == "very_low":
        rec_mode, rec_stab = "micro", False
        rec_reason = "运动能量极低，属于微运动（水波/云层/光影），用 micro 增益放大"
    elif motion_level == "low":
        rec_mode, rec_stab = "standard", False
        rec_reason = "固定镜头、运动温和，标准灰底提取最能看清轮廓"
    else:
        rec_mode, rec_stab = "black", False
        rec_reason = "运动幅度大，黑底提取轨迹最干净"
    if exposure_drift > 30:
        rec_reason += "；曝光变化明显，注意 threshold 抑制光照噪声"

    # 噪声估计：差分能量低分位近似压缩噪声底
    noise_floor = float(np.percentile(diff_arr, 10))
    rec_threshold = max(2.0, round(noise_floor * 3, 1))
    rec_offset = 1 if motion_level in ("medium", "high") else (3 if motion_level == "low" else 6)
    rec_gain = 3.0 if motion_level != "very_low" else 6.0

    return {
        "file": path,
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "total_frames": total,
        "duration_sec": round(duration, 3),
        "analyzed_frames": analyzed,
        "camera": camera,
        "median_global_shift_px": round(median_shift, 3),
        "mean_global_shift_px": round(mean_shift, 3),
        "jitter_px": round(jitter, 3),
        "cut_points": cut_points,
        "shot_count": len(cut_points) + 1,
        "motion_energy_median": round(motion_energy, 3),
        "motion_energy_p90": round(motion_p90, 3),
        "motion_level": motion_level,
        "exposure_drift": round(exposure_drift, 2),
        "noise_floor": round(noise_floor, 3),
        "recommendation": {
            "mode": rec_mode,
            "frame_offset": rec_offset,
            "gain": rec_gain,
            "threshold": rec_threshold,
            "stabilization": rec_stab,
            "reason": rec_reason,
        },
    }


def main():
    ap = argparse.ArgumentParser(description="分析视频并推荐运动提取参数")
    ap.add_argument("video")
    ap.add_argument("--json", action="store_true", help="输出 JSON（默认）")
    ap.add_argument("--sample-step", type=int, default=1)
    args = ap.parse_args()
    result = analyze(args.video, sample_step=args.sample_step)
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
    print()


if __name__ == "__main__":
    main()
