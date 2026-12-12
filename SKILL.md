---
name: motion-extraction
description: 运动提取 — 用真实帧差算法消除静态视觉信息，提取物体运动、光影变化、云层流动、水面波纹、植物摆动等动态信息，生成灰底/黑底/RGB时间分离/轨迹累积/艺术化运动视频。用户说"提取这个视频的运动""把水面的运动轨迹显示出来""放大视频中肉眼看不见的运动""做成黑底银白色运动效果""提取云层和光影的变化""做成RGB时间分离效果""用运动提取技术处理这个视频"时使用。
---

# Motion Extraction — 运动提取

通过计算视频不同时间帧之间的像素变化，消除静态视觉信息，提取真实运动。
**真实图像处理算法实现，不是文生视频模型模拟。** 艺术化效果也必须建立在真实运动数据上，不凭空添加运动物体。

核心公式（浮点计算，防 uint8 溢出）：

- 标准：`M(t) = 127.5 + 0.5 × [F(t) − F(t−d)]`，静止区 → 中性灰
- 黑底：`D(t) = abs(F(t) − F(t−d))`，静止区 → 黑

## 环境与调用

依赖装在专用 venv（系统 python 无 cv2）：

```bash
~/workspace/.venvs/motion/bin/python ~/workspace/custom-skills/motion-extraction/scripts/analyze_video.py <video>
~/workspace/.venvs/motion/bin/python ~/workspace/custom-skills/motion-extraction/scripts/motion_extraction.py <video> --mode black
```

依赖：`opencv-python-headless`、`numpy`（见 requirements.txt），另需系统 `ffmpeg`（转 H.264 + 复制音轨）。
重装：`python3 -m venv ~/workspace/.venvs/motion && ~/workspace/.venvs/motion/bin/pip install -r requirements.txt`

输出默认写到技能目录 `outputs/<原名>_<mode>.mp4`，可用 `-o` 指定。

## 触发条件

用户说以下或类似的话时自动调用本技能：

- 提取这个视频的运动
- 把水面的运动轨迹显示出来
- 放大视频中肉眼看不见的运动
- 做成黑底银白色运动效果
- 提取云层和光影的变化
- 做成 RGB 时间分离效果
- 用运动提取技术处理这个视频

## 工作流程

1. **先分析**：跑 `analyze_video.py <video>`，看分辨率/时长/帧率、镜头是否固定、抖动、切镜点、运动幅度、曝光变化和推荐模式。
2. **选模式与参数**：用户指定了效果就按指定；没指定就用 `--auto`（按分析自动推荐）或 presets.json 预设。不要要求用户每次手动设参数。
3. **先预览后完整**：长视频先 `--preview 5` 出 5 秒预览确认效果，再跑完整；需要对照时加 `--compare` 出左右并排对比。
4. **验证**：ffprobe 查输出时长/分辨率，抽帧看静止区是否抵消、运动是否被提取，再交付。

移动镜头优先 `--stabilization`（相位相关平移配准补偿相机运动）；多镜头视频自动分镜重置，不跨镜头算帧差。

## 八种模式（--mode）

| 模式 | 效果 | 适用 |
|---|---|---|
| `standard` | 中性灰底，保留运动明暗轮廓 | 通用、看清运动结构 |
| `black` | 纯黑底，仅运动与轨迹 | 轨迹展示、粒子感 |
| `micro` | 微运动增强（gain 放大 + threshold 抑噪） | 水波、云层、呼吸、光影微变 |
| `reference` | 所有帧与固定参考帧比较 | 日落、月亮移动、阴影长时变化 |
| `rgb` | RGB 三通道取不同时刻 | 彩色时间分离轮廓 |
| `trail` | 运动衰减累积残影 | 连续轨迹、光绘感 |
| `blend` | 运动图层叠加回原画面 | 保留自然环境突出运动 |
| `art` | 色彩映射艺术化 | silver 银白粒子 / blue 蓝色流光 / gold 金色轨迹 / ink 黑白水墨 / rainbow 彩色 |

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--frame-offset` | 1 | 错帧数量 d；运动越慢越大（云层 8–16） |
| `--sensitivity` | 1.0 | 运动检测灵敏度（差值倍率） |
| `--gain` | 3 | micro/art/blend 增强倍率 |
| `--threshold` | 0 | 噪声过滤阈值（软阈值，抑压缩噪声） |
| `--opacity` | 0.7 | blend 融合透明度 |
| `--trail-length` | 24 | 轨迹保留帧数（推导 decay） |
| `--decay` | 由 trail_length 推导 | 轨迹衰减系数 0–1 |
| `--rgb-offsets` | `4,8` | G/B 通道相对 R 的时间偏移帧数 |
| `--reference-frame` | 0 | reference 模式的参考帧号 |
| `--stabilization` | 关 | 相位相关配准补偿相机平移 |
| `--colormap` | 无 | silver/blue/gold/ink/rainbow（art 必用，trail/blend 可选） |
| `--micro-base` | gray | micro 底色 gray/black |
| `--output-resolution` | 原分辨率 | 如 `1280x720` |
| `--output-fps` | 原帧率 | 输出帧率 |
| `--preview` | 无 | 只处理前 N 秒 |
| `--compare` | 关 | 左右并排对比视频 |
| `--preset` | 无 | presets.json 预设名 |
| `--auto` | 关 | 分析后自动选模式参数 |
| `--no-audio` | 关 | 不复制原音轨 |

预设：`standard-gray`、`black-trails`、`micro-water`、`micro-clouds`、`sunset-reference`、`rgb-time-split`、`long-trail`、`silver-particles`、`blue-flow`、`gold-trail`、`ink-motion`、`natural-blend`。

## 示例

```bash
PY=~/workspace/.venvs/motion/bin/python
S=~/workspace/custom-skills/motion-extraction/scripts/motion_extraction.py

$PY $S lake.mp4 --preset micro-water            # 水面微运动
$PY $S clouds.mp4 --preset micro-clouds         # 云层流动
$PY $S dance.mp4 --preset silver-particles      # 黑底银白
$PY $S street.mp4 --mode rgb --rgb-offsets 6,12 # RGB 时间分离
$PY $S sunset.mp4 --mode reference              # 与首帧比较
$PY $S any.mp4 --auto --preview 5 --compare     # 自动参数+预览+对比
```

## 处理细节

- 逐帧流式处理，环形缓冲存延迟帧，不全载入内存。
- 切镜自动检测（帧差能量突变），重置缓冲与轨迹，不跨镜头算帧差。
- 保留原分辨率/帧率；音轨用 ffmpeg 从原视频复制合并，无音轨自动跳过。
- 输入支持 MP4/MOV/AVI/MKV 等 OpenCV 可读格式。
- stabilization 只补偿平移，不补偿旋转/缩放/透视；大幅运镜仍会残留相机运动痕迹，需如实告知用户。
