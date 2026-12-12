#!/usr/bin/env python3
"""验收测试：合成视频 + 八模式数值验证。"""
import json
import os
import subprocess
import sys

import cv2
import numpy as np

SKILL = os.path.expanduser("~/workspace/custom-skills/motion-extraction")
OUT = os.path.join(SKILL, "outputs")
PY = sys.executable
W, H, FPS, SEC = 320, 240, 24, 10


def make_test_video(path):
    """静态渐变背景+固定矩形，亮黄圆从左向右匀速移动。"""
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    grad = np.tile(np.linspace(40, 120, W, dtype=np.float32), (H, 1))
    for i in range(FPS * SEC):
        frame = np.stack([grad, grad * 0.9, grad * 0.8], axis=2).astype(np.uint8)
        cv2.rectangle(frame, (20, 20), (90, 70), (200, 60, 60), -1)  # 固定矩形
        cx = int(30 + (W - 60) * i / (FPS * SEC - 1))
        cv2.circle(frame, (cx, 150), 22, (0, 230, 255), -1)          # 移动亮圆 (BGR黄)
        vw.write(frame)
    vw.release()


def run_mode(mode, extra=None):
    out = os.path.join(OUT, f"test_{mode}.mp4")
    cmd = [PY, os.path.join(SKILL, "scripts/motion_extraction.py"),
           os.path.join(OUT, "test_input.mp4"), "--mode", mode, "-o", out, "--no-audio"]
    if extra:
        cmd += extra
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, f"{mode} 失败: {r.stderr[-800:]}"
    return out


def read_frame(path, idx):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    assert ok, f"读帧失败 {path}@{idx}"
    return frame


def ffprobe_ok(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True)
    return r.returncode == 0 and float(r.stdout.strip()) > 9.0


def main():
    os.makedirs(OUT, exist_ok=True)
    inp = os.path.join(OUT, "test_input.mp4")
    make_test_video(inp)
    results = {}

    # 中间帧：圆心约 x=160,y=150；静止区取左上矩形内部 (50,45) 与右下角 (300,220)
    mid = FPS * 5

    # 1 standard
    p = run_mode("standard")
    f = read_frame(p, mid).astype(np.float32)
    static_vals = [f[45, 50].mean(), f[220, 300].mean()]
    motion_dev = np.abs(f[130:170, 120:200].astype(np.float32) - 127.5).max()
    results["standard"] = {"static_px": [round(float(v), 1) for v in static_vals],
                           "motion_max_dev_from_gray": round(float(motion_dev), 1),
                           "pass": all(abs(v - 127.5) <= 3 for v in static_vals) and motion_dev > 30}

    # 2 black
    p = run_mode("black")
    f = read_frame(p, mid).astype(np.float32)
    static_max = max(f[45, 50].max(), f[220, 300].max())
    motion_max = f[130:170, 120:200].max()
    results["black"] = {"static_max": float(static_max), "motion_max": float(motion_max),
                        "pass": static_max <= 3 and motion_max > 80}

    # 3 rgb：通道时间分离 -> 圆区域通道差显著
    p = run_mode("rgb", ["--rgb-offsets", "6,12"])
    f = read_frame(p, mid).astype(np.int16)
    region = f[130:170, 100:220]
    chan_diff = np.abs(region[:, :, 2] - region[:, :, 0]).max()  # R vs B
    results["rgb"] = {"max_R_minus_B_in_motion_region": int(chan_diff),
                      "pass": chan_diff > 80}

    # 4 trail：圆经过位置（x≈80）在圆已离开后仍有残影
    p = run_mode("trail", ["--trail-length", "96", "--threshold", "3"])
    f = read_frame(p, mid).astype(np.float32)
    trail_val = f[140:160, 100:120].max()    # 圆约 1.7 秒前经过处，应有衰减残影
    far_val = f[10:30, 280:310].max()        # 从未经过的静止区
    results["trail"] = {"trail_residue_max": float(trail_val), "untouched_max": float(far_val),
                        "pass": trail_val > 25 and far_val <= 5}

    # 5 analyze
    r = subprocess.run([PY, os.path.join(SKILL, "scripts/analyze_video.py"), inp],
                       capture_output=True, text=True)
    info = json.loads(r.stdout)
    results["analyze"] = {"camera": info["camera"], "motion_level": info["motion_level"],
                          "motion_energy_median": info["motion_energy_median"],
                          "cuts": info["cut_points"], "recommend": info["recommendation"]["mode"],
                          "pass": info["camera"] == "fixed" and info["motion_energy_median"] > 0
                                  and info["cut_points"] == []}

    # 6 其余模式可运行+可播放
    for mode, extra in [("micro", ["--gain", "6", "--threshold", "1.5"]),
                        ("reference", []),
                        ("blend", []),
                        ("art", ["--colormap", "silver"])]:
        p = run_mode(mode, extra)
        results[mode] = {"ffprobe_ok": ffprobe_ok(p), "pass": ffprobe_ok(p)}

    print(json.dumps(results, ensure_ascii=False, indent=2,
                     default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o)))
    all_pass = all(v["pass"] for v in results.values())
    print("ALL PASS" if all_pass else "SOME FAILED")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
