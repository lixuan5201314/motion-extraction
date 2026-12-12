#!/usr/bin/env python3
"""Motion Extraction — 运动提取。

真实帧差算法（浮点计算，防 uint8 溢出）：
  标准: M(t) = 127.5 + 0.5 * [F(t) - F(t-d)]   静止区 -> 中性灰
  黑底: D(t) = abs(F(t) - F(t-d))              静止区 -> 黑

八种模式: standard / black / micro / reference / rgb / trail / blend / art
逐帧流式处理（环形缓冲），分镜重置，stabilization 相位相关配准，
音轨用 ffmpeg 从原视频复制合并。

示例:
  motion_extraction.py in.mp4 --mode black --frame-offset 2
  motion_extraction.py in.mp4 --auto
  motion_extraction.py in.mp4 --preset silver-particles --preview 5 --compare
"""
import argparse
import json
import os
import subprocess
import sys
from collections import deque

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SKILL_DIR = os.path.dirname(HERE)
sys.path.insert(0, HERE)

MODES = ["standard", "black", "micro", "reference", "rgb", "trail", "blend", "art"]
CUT_ENERGY = 25.0  # 帧差平均能量超过此值判定切镜


# ---------- 基础运算（全部 float32） ----------

def signed_diff(cur, delayed):
    return cur.astype(np.float32) - delayed.astype(np.float32)


def to_u8(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def apply_threshold(diff, threshold):
    """软阈值：|diff| <= threshold 的部分归零，超出部分减去阈值（保连续）。"""
    if threshold <= 0:
        return diff
    return np.sign(diff) * np.maximum(np.abs(diff) - threshold, 0.0)


def stabilize(cur_bgr, delayed_bgr):
    """分块相位相关估计全局平移，把延迟帧配准到当前帧。"""
    from analyze_video import block_shift
    g_cur = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY)
    g_del = cv2.cvtColor(delayed_bgr, cv2.COLOR_BGR2GRAY)
    dx, dy = block_shift(g_del, g_cur)
    if abs(dx) < 0.1 and abs(dy) < 0.1:
        return delayed_bgr
    h, w = cur_bgr.shape[:2]
    # 限制位移幅度，避免误配准把画面甩飞
    dx = float(np.clip(dx, -w / 4, w / 4))
    dy = float(np.clip(dy, -h / 4, h / 4))
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(delayed_bgr, m, (w, h), borderMode=cv2.BORDER_REPLICATE)


# ---------- 色彩映射（基于真实运动幅度） ----------

def make_lut(stops):
    """stops: [(pos0-255, (B,G,R)), ...] 线性插值生成 256x3 LUT。"""
    lut = np.zeros((256, 3), np.float32)
    for (p0, c0), (p1, c1) in zip(stops[:-1], stops[1:]):
        for i in range(p0, p1 + 1):
            t = (i - p0) / max(p1 - p0, 1)
            lut[i] = [c0[k] + (c1[k] - c0[k]) * t for k in range(3)]
    lut[stops[-1][0]:] = stops[-1][1]
    return np.clip(lut, 0, 255).astype(np.uint8)


COLORMAPS = {
    # 银白粒子：黑 -> 深灰 -> 银 -> 纯白
    "silver": make_lut([(0, (0, 0, 0)), (60, (70, 70, 75)), (160, (190, 195, 205)), (255, (255, 255, 255))]),
    # 蓝色流光：黑 -> 深蓝 -> 青蓝 -> 白
    "blue": make_lut([(0, (0, 0, 0)), (50, (90, 30, 0)), (140, (255, 160, 40)), (220, (255, 230, 180)), (255, (255, 255, 255))]),
    # 金色轨迹：黑 -> 暗金 -> 金 -> 亮黄白
    "gold": make_lut([(0, (0, 0, 0)), (50, (0, 60, 110)), (140, (30, 170, 235)), (220, (160, 235, 255)), (255, (255, 255, 255))]),
    # 黑白水墨：白纸 -> 淡墨 -> 浓墨（运动越强墨越浓）
    "ink": make_lut([(0, (245, 245, 240)), (60, (200, 200, 198)), (160, (90, 90, 92)), (255, (15, 15, 18))]),
}


def apply_colormap(magnitude_u8, name):
    if name == "rainbow":
        return cv2.applyColorMap(magnitude_u8, cv2.COLORMAP_TURBO)
    lut = COLORMAPS.get(name, COLORMAPS["silver"])
    return lut[magnitude_u8]


# ---------- 各模式 ----------

class Processor:
    def __init__(self, args, width, height):
        self.args = args
        self.width, self.height = width, height
        self.trail_acc = None
        self.reference = None

    def reset_shot(self):
        self.trail_acc = None

    def blank(self):
        base = 0 if self.args.mode in ("black", "trail", "art") else 127
        if self.args.mode == "art" and self.args.colormap == "ink":
            base = 245
        return np.full((self.height, self.width, 3), base, np.uint8)

    def process(self, cur, delayed, buf):
        """cur/delayed: uint8 BGR；buf: 环形缓冲（旧->新，不含 cur）。"""
        a = self.args
        mode = a.mode
        if delayed is None:
            return self.blank() if mode != "blend" else cur.copy()

        if a.stabilization and mode not in ("rgb",):
            delayed = stabilize(cur, delayed)

        if mode == "standard":
            d = apply_threshold(signed_diff(cur, delayed), a.threshold) * a.sensitivity
            return to_u8(127.5 + 0.5 * d)

        if mode == "black":
            d = np.abs(signed_diff(cur, delayed)) * a.sensitivity
            d = np.maximum(d - a.threshold, 0.0)
            return to_u8(d)

        if mode == "micro":
            d = apply_threshold(signed_diff(cur, delayed), a.threshold)
            d = d * a.gain * a.sensitivity
            if a.micro_base == "black":
                return to_u8(np.abs(d))
            return to_u8(127.5 + 0.5 * d)

        if mode == "reference":
            ref = self.reference if self.reference is not None else delayed
            d = apply_threshold(signed_diff(cur, ref), a.threshold) * a.sensitivity
            return to_u8(127.5 + 0.5 * d)

        if mode == "rgb":
            off_g, off_b = a.rgb_offsets
            frame_g = buf[-off_g] if len(buf) >= off_g else delayed
            frame_b = buf[-off_b] if len(buf) >= off_b else delayed
            out = np.empty_like(cur)
            out[:, :, 2] = cur[:, :, 2]        # R: 当前时刻
            out[:, :, 1] = frame_g[:, :, 1]    # G: t-off_g
            out[:, :, 0] = frame_b[:, :, 0]    # B: t-off_b
            return out

        if mode == "trail":
            d = np.abs(signed_diff(cur, delayed)) * a.sensitivity
            d = np.maximum(d - a.threshold, 0.0)
            decay = a.decay
            if self.trail_acc is None:
                self.trail_acc = d
            else:
                self.trail_acc = np.maximum(d, self.trail_acc * decay)
            if a.colormap:
                mag = to_u8(self.trail_acc.max(axis=2))
                return apply_colormap(mag, a.colormap)
            return to_u8(self.trail_acc)

        if mode == "blend":
            d = np.abs(signed_diff(cur, delayed)) * a.gain * a.sensitivity
            d = np.maximum(d - a.threshold, 0.0)
            motion = np.clip(d, 0, 255)
            if a.colormap:
                motion = apply_colormap(to_u8(motion.max(axis=2)), a.colormap).astype(np.float32)
            # 叠加高亮：原画面 + 运动图层 * opacity
            return to_u8(cur.astype(np.float32) + motion * a.opacity)

        if mode == "art":
            d = np.abs(signed_diff(cur, delayed)) * a.gain * a.sensitivity
            d = np.maximum(d - a.threshold, 0.0)
            mag = to_u8(np.clip(d, 0, 255).max(axis=2))
            return apply_colormap(mag, a.colormap or "silver")

        raise ValueError(f"未知模式: {mode}")


# ---------- 主流程 ----------

def load_presets():
    path = os.path.join(SKILL_DIR, "presets.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def parse_args():
    ap = argparse.ArgumentParser(description="Motion Extraction 运动提取")
    ap.add_argument("input", help="输入视频 (MP4/MOV/AVI/MKV)")
    ap.add_argument("-o", "--output", default=None, help="输出路径，默认 outputs/<name>_<mode>.mp4")
    ap.add_argument("--mode", choices=MODES, default="standard")
    ap.add_argument("--preset", default=None, help="presets.json 中的预设名")
    ap.add_argument("--auto", action="store_true", help="先分析视频，自动推荐模式与参数")
    ap.add_argument("--frame-offset", type=int, default=1)
    ap.add_argument("--sensitivity", type=float, default=1.0)
    ap.add_argument("--gain", type=float, default=3.0)
    ap.add_argument("--threshold", type=float, default=0.0)
    ap.add_argument("--opacity", type=float, default=0.7)
    ap.add_argument("--trail-length", type=int, default=24)
    ap.add_argument("--decay", type=float, default=None, help="轨迹衰减系数，默认由 trail_length 推导")
    ap.add_argument("--rgb-offsets", default="4,8", help="RGB 通道时间偏移，如 4,8")
    ap.add_argument("--reference-frame", type=int, default=0)
    ap.add_argument("--stabilization", action="store_true")
    ap.add_argument("--colormap", default=None,
                    choices=[None, "silver", "blue", "gold", "ink", "rainbow"])
    ap.add_argument("--micro-base", choices=["gray", "black"], default="gray")
    ap.add_argument("--output-resolution", default=None, help="如 1280x720，默认保留原分辨率")
    ap.add_argument("--output-fps", type=float, default=None)
    ap.add_argument("--preview", type=float, default=None, help="只处理前 N 秒预览")
    ap.add_argument("--compare", action="store_true", help="左右并排对比（原画面 | 处理结果）")
    ap.add_argument("--no-audio", action="store_true", help="不复制音轨")
    args = ap.parse_args()

    # 预设：仅覆盖未在命令行显式给出的参数（用默认值判断近似）
    if args.preset:
        presets = load_presets()
        if args.preset not in presets:
            raise SystemExit(f"未知预设 {args.preset}，可用: {', '.join(presets)}")
        defaults = {a.dest: a.default for a in ap._actions}
        for key, val in presets[args.preset].items():
            dest = key.replace("-", "_")
            if dest in defaults and getattr(args, dest) == defaults[dest]:
                setattr(args, dest, val)

    if args.auto:
        from analyze_video import analyze
        info = analyze(args.input)
        rec = info["recommendation"]
        print("[auto] 分析结果:", json.dumps(info, ensure_ascii=False), file=sys.stderr)
        args.mode = rec["mode"]
        args.frame_offset = rec["frame_offset"]
        args.gain = rec["gain"]
        args.threshold = rec["threshold"]
        args.stabilization = args.stabilization or rec["stabilization"]
        print(f"[auto] 采用 mode={args.mode} offset={args.frame_offset} "
              f"gain={args.gain} threshold={args.threshold} "
              f"stabilization={args.stabilization}", file=sys.stderr)

    args.rgb_offsets = tuple(int(x) for x in str(args.rgb_offsets).split(",")[:2])
    if len(args.rgb_offsets) < 2:
        args.rgb_offsets = (args.rgb_offsets[0], args.rgb_offsets[0] * 2)
    if args.decay is None:
        args.decay = float(0.05 ** (1.0 / max(args.trail_length, 1)))
    return args


def main():
    args = parse_args()
    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise SystemExit(f"无法打开视频: {args.input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_w, out_h = width, height
    if args.output_resolution:
        out_w, out_h = (int(x) for x in args.output_resolution.lower().split("x"))
    out_fps = args.output_fps or fps

    if not args.output:
        base = os.path.splitext(os.path.basename(args.input))[0]
        args.output = os.path.join(SKILL_DIR, "outputs", f"{base}_{args.mode}.mp4")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    # 参考帧预读
    proc = Processor(args, out_w, out_h)
    if args.mode == "reference":
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.reference_frame)
        ok, ref = cap.read()
        if ok:
            proc.reference = cv2.resize(ref, (out_w, out_h)) if (out_w, out_h) != (width, height) else ref
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    max_offset = max(args.frame_offset, max(args.rgb_offsets))
    buf = deque(maxlen=max_offset)
    writer_w = out_w * 2 if args.compare else out_w

    # ffmpeg 管道直写 H.264（避免中间文件二次色彩转换），音轨从原视频复制
    def start_ffmpeg(with_audio):
        cmd = ["ffmpeg", "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{writer_w}x{out_h}", "-r", str(out_fps), "-i", "-"]
        if with_audio:
            cmd += ["-i", args.input, "-map", "0:v:0", "-map", "1:a?", "-shortest"]
        cmd += ["-vf", "scale=in_color_matrix=bt709:out_color_matrix=bt709:"
                       "in_range=full:out_range=limited,format=yuv420p",
                "-colorspace", "bt709", "-color_primaries", "bt709",
                "-color_trc", "bt709", "-color_range", "tv",
                "-c:v", "libx264", "-crf", "18", "-preset", "medium",
                "-pix_fmt", "yuv420p", "-c:a", "aac",
                "-movflags", "+faststart", args.output]
        return subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    proc_ff = start_ffmpeg(with_audio=not args.no_audio)

    max_frames = int(args.preview * fps) if args.preview else None
    prev_gray = None
    idx = 0
    cuts = 0
    while True:
        if max_frames is not None and idx >= max_frames:
            break
        ok, frame = cap.read()
        if not ok:
            break
        if (out_w, out_h) != (width, height):
            frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

        # 切镜检测：不跨镜头算帧差
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev_gray is not None:
            energy = float(cv2.absdiff(gray, prev_gray).mean())
            if energy > CUT_ENERGY:
                buf.clear()
                proc.reset_shot()
                cuts += 1
        prev_gray = gray

        delayed = buf[-args.frame_offset] if len(buf) >= args.frame_offset else None
        result = proc.process(frame, delayed, buf)
        if args.compare:
            result = np.hstack([frame, result])
        proc_ff.stdin.write(np.ascontiguousarray(result).tobytes())
        buf.append(frame)
        idx += 1

    cap.release()
    proc_ff.stdin.close()
    err = proc_ff.stderr.read().decode(errors="replace")
    proc_ff.wait()
    if proc_ff.returncode != 0 and not args.no_audio:
        raise SystemExit(f"ffmpeg 写入失败: {err[-500:]}")
    print(f"处理完成: {idx} 帧, 切镜重置 {cuts} 次, mode={args.mode}", file=sys.stderr)
    print(args.output)


if __name__ == "__main__":
    main()
