## 🥊 Boxer：将开放世界 2D 边界框鲁棒提升至 3D

![Boxer 系统架构](docs/images/boxer_system.jpg)

Boxer 将 2D 目标检测结果从有位姿的图像和半稠密点云中提升为静态、全局融合的 3D 有向边界框（OBB），专注于室内目标检测。本仓库包含推理所需的代码和预训练模型（仅推理，不含训练代码）。

[项目主页](https://facebookresearch.github.io/boxer) | [ArXiv](https://arxiv.org/abs/2604.05212) | [视频](https://youtu.be/YtZD4A70RN4) | [HF-模型](https://huggingface.co/facebook/boxer) | [HF-数据](https://huggingface.co/datasets/facebook/boxer) | [代码](https://github.com/facebookresearch/boxer)

---

## 环境安装

已在 macOS（MPS 加速）和 Fedora Linux（CUDA 加速）上测试通过。

```bash
# 安装 uv 包管理器（https://docs.astral.sh/uv/）
curl -LsSf https://astral.sh/uv/install.sh | sh

# 创建 Python 3.12 虚拟环境
uv venv boxer --python 3.12
source boxer/bin/activate

# 核心依赖（运行 Boxer 必须）
uv pip install 'torch>=2.0' numpy opencv-python tqdm dill

# 支持 Project Aria 数据加载（可选）
uv pip install projectaria-tools

# 3D 交互式可视化，用于 view_*.py 脚本（可选）
uv pip install moderngl moderngl-window imgui-bundle

# 代码质量工具（可选）
uv pip install ruff pytest pytest-cov
```

> **提示：** 虚拟环境目录 `boxer/` 已被 `.gitignore` 排除，不会提交到 git。

---

## 下载模型权重

BoxerNet、DINOv3 和 OWLv2 的模型权重托管在 [HuggingFace](https://huggingface.co/facebook/boxer)，下载到 `ckpts/` 目录：

```bash
bash scripts/download_ckpts.sh
```

---

## 支持的数据源

| 数据源 | 加载器 | 下载方式 |
|--------|--------|----------|
| Project Aria Gen 1 & 2 | `AriaLoader` | `bash scripts/download_aria_data.sh` |
| CA-1M | `CALoader` | `python scripts/download_ca1m_sample.py` |
| SUN-RGBD (Omni3D) | `OmniLoader` | `python scripts/download_omni3d_sample.py` |
| ScanNet | `ScanNetLoader` | 手动下载（见下文） |
| 通用 RGB+深度图 | `DepthCamLoader` | 自备数据 |

---

## Demo 演示

### Demo #1：无显示器模式运行（Hello World）

无需 GUI 显示，SSH 远程服务器也可运行。处理 `nym10_gen1` 序列前 90 帧，验证模型推理和在线追踪：

> Mac MPS 约 2 分钟，CUDA 约 15 秒内完成。

```bash
python run_boxer.py --input nym10_gen1 --max_n=90 --track
```

结果输出到 `output/nym10_gen1/`，包含图片和视频：

![Run Boxer Demo](docs/images/boxer_viz_current_hohen_gen1.jpg)

---

### Demo #2：交互式 2D 提示 Demo（Aria 数据）

需要本地显示器。支持手动框选 2D 边界框和输入文字提示驱动 OWLv2 检测：

```bash
python view_prompt.py --input nym10_gen1
# 其他序列：
python view_prompt.py --input hohen_gen1
python view_prompt.py --input cook0_gen2
```

![View Prompt Demo](docs/images/view_prompt_demo.jpg)

---

### Demo #3：离线融合可视化（需先运行 Demo #1）

Demo #1 会生成以下 CSV 文件：
- `output/nym10_gen1/boxer_3dbbs.csv`
- `output/nym10_gen1/owl_2dbbs.csv`

加载并融合 3D 边界框：

```bash
python view_fusion.py --input nym10_gen1
```

![View Fusion Demo](docs/images/view_fusion_demo.jpg)

---

### Demo #4：在线追踪可视化（需先运行 Demo #1）

```bash
python view_tracker.py --input nym10_gen1 --autoplay
```

---

### Demo #5：CA-1M 数据

```bash
python scripts/download_ca1m_sample.py
python view_prompt.py --input ca1m-val-42898570
```

![CA-1M Prompt](docs/images/ca1m_screenshot.jpg)

---

### Demo #6：SUN-RGBD 数据

```bash
python scripts/download_omni3d_sample.py
python view_prompt.py --input SUNRGBD
```

![SUNRGBD Prompt](docs/images/sunrgbd_screenshot.jpg)

---

### Demo #7：ScanNet 数据

从 https://github.com/scannet/scannet 手动下载数据，放到 `sample_data/scene0707_00`：

```bash
python view_prompt.py --input scene0707_00
```

![ScanNet Prompt](docs/images/scannet_screenshot.jpg)

---

### Demo #8：通用 RGB+深度图数据（自备数据，最易上手）

`detect3d.py` 是面向**自定义数据**的独立脚本，无需轨迹/位姿信息，只需 RGB 图、深度图和相机内参即可运行。

#### 输入数据格式

```
my_data/
├── camera_intrinsics.json   # 相机内参
├── rgb_0001.jpg             # RGB 图像，命名为 rgb_<stem>.jpg
├── depth_0001.npy           # 深度图，命名为 depth_<stem>.npy（float32，单位：mm）
├── rgb_0002.jpg
├── depth_0002.npy
└── ...
```

`camera_intrinsics.json` 示例：

```json
{
  "fx": 525.0,
  "fy": 525.0,
  "cx": 319.5,
  "cy": 239.5,
  "width": 640,
  "height": 480
}
```

> 深度图为 `float32` 类型 NumPy 数组，数值单位为**毫米（mm）**。RGB 和深度图须通过文件名 stem 一一对应。

#### 运行示例

```bash
# 基本用法（内置标签：chair, table, sofa, bed, desk, cabinet, monitor, laptop...）
python detect3d.py --data_dir my_data/

# 自定义检测类别
python detect3d.py --data_dir my_data/ --labels "chair,table,laptop,cup"

# 只处理前 10 帧
python detect3d.py --data_dir my_data/ --max_n 10

# 每隔一帧处理，降低置信度阈值
python detect3d.py --data_dir my_data/ --skip_n 2 --thresh2d 0.15 --thresh3d 0.25

# 自定义权重和输出目录
python detect3d.py --data_dir my_data/ --ckpt ckpts/my_ckpt.ckpt --output_dir results/
```

#### 输出结果

保存到 `output/<dir_name>/`：
- `<stem>_3d.jpg` — 将 3D 边界框投影到 RGB 图上，附带图例

#### 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data_dir` | *必填* | 包含 RGB、深度图和内参文件的目录 |
| `--labels` | `chair,table,sofa,...` | 逗号分隔的检测类别 |
| `--thresh2d` | `0.2` | 2D 检测置信度阈值 |
| `--thresh3d` | `0.3` | 3D 边界框置信度阈值 |
| `--max_n` | 全部 | 最多处理帧数 |
| `--skip_n` | `1` | 每隔 N 帧处理一次 |
| `--ckpt` | 自动 | BoxerNet 权重路径 |
| `--output_dir` | `output/` | 输出目录 |

#### 重力方向约定

默认假设相机 Y 轴朝下（正面朝前的标准相机），内部通过 Y→Z 旋转将重力映射到世界坐标 -Z 轴。若相机朝向不同，需修改 [loaders/depth_cam_loader.py](loaders/depth_cam_loader.py) 中的 `_T_wr_data`。

---

## run_boxer.py 完整用法

主推理脚本，支持**在线 3D 追踪**（`--track`）和**离线 3D 融合**（`--fuse`）。

```bash
# 基本运行
python run_boxer.py --input hohen_gen1

# 跳过可视化（仅输出 CSV，速度更快）
python run_boxer.py --input hohen_gen1 --skip_viz

# 自定义检测类别
python run_boxer.py --input hohen_gen1 --labels=chair,table,lamp

# 开启在线 3D 追踪
python run_boxer.py --input hohen_gen1 --track

# 开启离线 3D 融合
python run_boxer.py --input hohen_gen1 --fuse

# ScanNet 序列
python run_boxer.py --input scene0084_02

# CA-1M 序列
python run_boxer.py --input ca1m-val-42898570

# Omni3D 数据集
python run_boxer.py --input SUNRGBD

# 调整置信度阈值
python run_boxer.py --input hohen_gen1 --thresh2d 0.3 --thresh3d 0.6

# 强制指定精度（默认自动检测 bfloat16）
python run_boxer.py --input hohen_gen1 --force_precision float32
```

### 输出文件

结果保存到 `output/<序列名>/`：

| 文件 | 说明 |
|------|------|
| `boxer_3dbbs.csv` | 每帧 3D 边界框 |
| `owl_2dbbs.csv` | 每帧 2D 检测框 |
| `boxer_3dbbs_tracked.csv` | 追踪后的 3D 框（使用 `--track` 时） |
| `boxer_viz_final.mp4` | 可视化视频 |

### 完整参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--input` | *必填* | 输入序列名称或路径 |
| `--detector` | `owl` | 2D 检测器（目前仅支持 `owl`） |
| `--labels` | `lvisplus` | 逗号分隔的文字提示，或分类体系名称 |
| `--thresh2d` | `0.2` | 2D 检测置信度阈值 |
| `--thresh3d` | `0.5` | 3D 边界框置信度阈值 |
| `--track` | 关 | 开启在线 3D 追踪 |
| `--fuse` | 关 | 开启离线 3D 融合 |
| `--skip_viz` | 关 | 跳过可视化（默认开启） |
| `--force_precision` | 自动 | 强制推理精度（`float32` 或 `bfloat16`） |
| `--camera` | `rgb` | Aria 相机流（`rgb`、`slaml`、`slamr`） |
| `--pinhole` | 关 | 将鱼眼图像校正为针孔模型 |
| `--detector_hw` | `960` | 2D 检测器输入尺寸 |
| `--ckpt` | 见代码 | BoxerNet 权重路径 |
| `--output_dir` | `output/` | 输出目录 |
| `--gt2d` | 关 | 使用真值 2D 框作为输入 |
| `--no_sdp` | 关 | 禁用半稠密点输入 |
| `--force_cpu` | 关 | 强制使用 CPU 推理 |

---

## 项目结构

```
boxer/
├── run_boxer.py              # 主入口：无头模式检测与提升
├── view_prompt.py            # 交互式 Demo：2D 提示 + OWL 文字检测
├── view_fusion.py            # 可视化：预计算的 3D 边界框
├── view_tracker.py           # 可视化：在线 3D 追踪结果
├── detect3d.py               # 自备数据检测：RGB+深度图（无需轨迹）
├── boxernet/
│   ├── boxernet.py           # BoxerNet 模型（编码 → 交叉注意力 → 预测）
│   └── dinov3_wrapper.py     # DINOv3 视觉主干网络封装
├── owl/
│   ├── owl_wrapper.py        # OWLv2 开放词汇检测器
│   └── clip_tokenizer.py     # CLIP BPE 分词器 + 文本编码
├── loaders/
│   ├── base_loader.py        # 基类（含后台预取）
│   ├── aria_loader.py        # Project Aria 数据加载器
│   ├── ca_loader.py          # CA-1M 数据集加载器
│   ├── omni_loader.py        # Omni3D 数据集加载器
│   ├── scannet_loader.py     # ScanNet 数据集加载器
│   └── depth_cam_loader.py   # 通用 RGB+深度图加载器（自备数据）
├── scripts/
│   ├── download_ckpts.sh          # 下载模型权重
│   ├── download_aria_data.sh      # 下载 Aria 样本数据
│   ├── download_ca1m_sample.py    # 解压 CA-1M 样本数据
│   └── download_omni3d_sample.py  # 解压 Omni3D SUN-RGBD 样本数据
├── tests/                    # 单元测试（详见 tests/README.md）
└── utils/
    ├── viewer_3d.py          # 交互式 3D 可视化
    ├── tw/                   # TensorWrapper 几何类型（详见 utils/tw/README.md）
    │   ├── tensor_wrapper.py # 基类
    │   ├── camera.py         # CameraTW：相机内参与投影
    │   ├── obb.py            # ObbTW：有向边界框 + IoU 计算
    │   └── pose.py           # PoseTW：SE(3) 位姿 + 四元数运算
    ├── fuse_3d_boxes.py      # 3D 框融合（匈牙利算法）
    ├── track_3d_boxes.py     # 在线 3D 追踪器
    ├── file_io.py            # OBB 与标定数据 CSV 读写
    ├── image.py              # 图像工具 + 3D/2D 框绘制
    ├── gravity.py            # 重力方向对齐工具
    ├── taxonomy.py           # 语义标签分类体系
    ├── demo_utils.py         # 路径配置、计时工具
    └── video.py              # 视频 I/O 工具
```

---

## 新增功能说明

### `detect3d.py` — 自备数据快速推理

这是在**自定义 RGB+深度图数据**上运行 Boxer 的最简单方式，无需任何位姿或轨迹信息。

**与 `run_boxer.py` 的区别：**

| 特性 | `run_boxer.py` | `detect3d.py` |
|------|----------------|----------------|
| 需要位姿/轨迹 | 是 | 否 |
| 支持在线追踪 | 是 | 否 |
| 支持离线融合 | 是 | 否 |
| 数据格式 | Aria / CA-1M / ScanNet / Omni3D | 任意 RGB+深度图 |
| 输出 | CSV + 视频 | 逐帧 JPG 图像 |
| 适用场景 | 标准数据集评估 | 快速验证自备数据 |

### `loaders/depth_cam_loader.py` — 通用深度相机加载器

`DepthCamLoader` 继承自 `BaseLoader`，提供标准化接口将任意 RGB+深度图数据接入 Boxer 推理流水线。支持后台预取（prefetch），与其他加载器接口完全兼容。

---

## 接入自定义数据集

使用 BoxerNet 对单张图像进行最小化 3D 提升，需要：
- RGB 图像
- 相机内参标定（支持针孔和 Fisheye624 模型）
- 3D 重力方向
- 深度图（可选，但显著提升效果）

对视频序列还额外需要：
- 每帧的 6-DoF 位姿

---

## 代码质量

### 代码检查与格式化

使用 [ruff](https://docs.astral.sh/ruff/)：

```bash
uv pip install ruff

# 检查 lint 错误
ruff check .

# 自动修复
ruff check --fix .

# 格式化代码
ruff format .
```

### 单元测试

```bash
uv pip install pytest pytest-cov

# 运行所有测试
bash tests/run_tests.sh

# 运行单个测试文件
bash tests/run_tests.sh test_gravity

# 不自动打开覆盖率报告
bash tests/run_tests.sh --no-open
```

---

## 常见问题

**Q：能对任意图片运行，不提供其他信息吗？**
A：理论上可以，但需要先估计相机内参和重力方向，作者未对此场景进行测试。

**Q：会开源训练代码或评估代码吗？**
A：不会，因为维护成本较高。如有相关问题，可以给第一作者发邮件或在 GitHub 上提 Issue，但回复可能较慢。

**Q：支持 Windows 系统吗？**
A：未测试，但核心模型推理应该可以运行。

**Q：为什么深度图要用毫米（mm）而不是米（m）？**
A：`detect3d.py` 和 `DepthCamLoader` 内部统一使用 mm 输入，与 RealSense、Azure Kinect 等常见深度相机的原始输出格式一致，内部会自动转换为米。

---

## 引用

如果本工作对您的研究有帮助，请考虑引用：

```bibtex
@article{boxer2026,
      title={Boxer: Robust Lifting of Open-World 2D Bounding Boxes to 3D},
      author={Daniel DeTone and Tianwei Shen and Fan Zhang and Lingni Ma and Julian Straub and Richard Newcombe and Jakob Engel},
      year={2026},
}
```

---

## 许可证

Boxer 主体代码采用 **CC-BY-NC 4.0** 许可（非商业用途）。详见 [LICENSE](LICENSE)。部分组件采用独立许可证，详见 [NOTICE](NOTICE)。
