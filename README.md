# Motion Extraction — 运动提取技能

用真实帧差算法消除视频的静态视觉信息，提取物体运动、光影变化、云层流动、水面波纹、植物摆动等动态信息，转换为具有艺术表现力的视频。不是文生视频模拟——每一像素都来自原视频的真实帧间变化。

![《济南的弧度》黑底银白运动版](assets/jinan-silver.jpg)

| 气球 · 黑底银白粒子 | RGB 时间通道分离（合成测试） |
|---|---|
| ![气球银白粒子](assets/balloons-silver.jpg) | ![RGB 时间分离](assets/rgb-time-split.png) |

## 原理

设当前帧 F(t)、延迟帧 F(t−d)：

- **标准运动提取**：`M(t) = 127.5 + 0.5 × [F(t) − F(t−d)]`（等价于延迟帧反相后 50% 透明度混合）。静止区域趋近中性灰，变化区域保留正负差值——变亮处偏白、变暗处偏黑。
- **黑底运动提取**：`D(t) = abs(F(t) − F(t−d))`。静止背景趋近黑色，运动呈现为明亮区域。

计算全程 float32，避免 uint8 溢出。

## 安装

```bash
git clone https://github.com/lixuan5201314/motion-extraction.git
cd motion-extraction
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

另需系统 `ffmpeg`（输出转 H.264、复制音轨）。

## 快速开始

```bash
PY=.venv/bin/python
S=scripts/motion_extraction.py
A=scripts/analyze_video.py

$PY $A video.mp4                      # 1. 分析：镜头/运动/切镜/推荐参数 (JSON)
$PY $S video.mp4 --auto               # 2. 自动参数处理
$PY $S video.mp4 --mode black --frame-offset 2 --preview 5 --compare
```

输出默认在 `outputs/<原名>_<mode>.mp4`。

## 八种模式

1. **standard** 标准运动提取：中性灰底，运动明暗轮廓。
2. **black** 黑底运动提取：纯黑底，仅运动与轨迹。
3. **micro** 微运动增强：gain 放大微小变化，threshold 抑制噪声；`--micro-base gray|black`。
4. **reference** 固定参考帧：所有帧与 `--reference-frame` 指定帧比较，看长时变化（日落、阴影移动）。
5. **rgb** RGB 时间通道分离：R/G/B 取不同时刻（`--rgb-offsets 4,8`），彩色运动轮廓。
6. **trail** 运动轨迹累积：衰减累积形成残影（`--trail-length` / `--decay`），可叠 `--colormap`。
7. **blend** 自然画面融合：运动图层以 `--opacity` 叠加回原画面。
8. **art** 运动艺术化：`--colormap silver|blue|gold|ink|rainbow`（银白粒子/蓝色流光/金色轨迹/黑白水墨/彩色），基于真实运动幅度映射。

## 参数一览

`--frame-offset`(1) 错帧数 · `--sensitivity`(1.0) 灵敏度 · `--gain`(3) 增强倍率 · `--threshold`(0) 噪声阈值 · `--opacity`(0.7) 融合透明度 · `--trail-length`(24) 轨迹长度 · `--decay` 衰减系数 · `--rgb-offsets`(4,8) 通道偏移 · `--reference-frame`(0) 参考帧 · `--stabilization` 画面稳定 · `--colormap` 色彩映射 · `--output-resolution` 输出分辨率 · `--output-fps` 输出帧率 · `--preview` 预览秒数 · `--compare` 并排对比 · `--preset` 预设 · `--auto` 自动参数 · `--no-audio` 不复制音轨。

预设见 `presets.json`：standard-gray / black-trails / micro-water / micro-clouds / sunset-reference / rgb-time-split / long-trail / silver-particles / blue-flow / gold-trail / ink-motion / natural-blend。

## 智能分析（analyze_video.py）

输出 JSON：分辨率、时长、帧率；镜头判定 fixed/moving/shaky（相位相关全局位移）；抖动量；切镜点与镜头数；运动能量中位数/p90 与等级 very_low/low/medium/high；曝光漂移；噪声底；推荐模式与参数及理由。

处理端据此：移动镜头开 stabilization 平移配准；多镜头分镜重置不跨镜算差；微运动自动加大 frame_offset 与 gain。

## 技术说明

- Python + OpenCV + NumPy + FFmpeg；逐帧流式处理，环形缓冲，不全载入内存。
- 输入 MP4/MOV/AVI/MKV 等；保留原分辨率/帧率，音轨 ffmpeg 复制合并。
- 支持短预览（--preview）、完整视频、左右并排对比（--compare）。
- 局限：stabilization 只补偿平移；大幅旋转/变焦运镜会残留相机运动；强压缩噪声需 threshold 抑制。

## 文件结构

```
motion-extraction/
├── SKILL.md                  技能定义与工作流程
├── README.md                 本说明
├── presets.json              预设参数
├── requirements.txt          依赖
├── scripts/
│   ├── motion_extraction.py  核心处理（八模式）
│   ├── analyze_video.py      视频分析与参数推荐
│   └── test_motion_extraction.py  合成视频验收测试
├── assets/                   README 示例帧
└── outputs/                  输出目录
```
