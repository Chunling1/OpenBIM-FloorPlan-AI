<div align="center">
  <h1>🏗️ OpenBIM FloorPlan AI</h1>
  <p><strong>建筑平面图语义分割系统 | Semantic Segmentation for Architectural Floor Plans</strong></p>

  <p>
    <a href="https://github.com/Chunling1/OpenBIM-FloorPlan-AI"><img alt="License" src="https://img.shields.io/badge/License-MIT-blue.svg"></a>
    <a href="https://github.com/Chunling1/OpenBIM-FloorPlan-AI"><img alt="Python" src="https://img.shields.io/badge/Python-3.12-green.svg"></a>
    <a href="https://github.com/Chunling1/OpenBIM-FloorPlan-AI"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.6+-EE4C2C.svg"></a>
    <a href="https://github.com/Chunling1/OpenBIM-FloorPlan-AI"><img alt="Model" src="https://img.shields.io/badge/mIoU-0.787-orange.svg"></a>
  </p>

  <p>
    <a href="#-快速开始">快速开始</a> •
    <a href="#-模型性能">模型性能</a> •
    <a href="#-标注工具">标注工具</a> •
    <a href="#-部署">部署</a> •
    <a href="#english">English</a>
  </p>
</div>

---

## 📖 项目简介

**OpenBIM FloorPlan AI** 是一个将 2D 建筑平面图（图片/扫描 PDF）自动转换为结构化语义数据的深度学习系统。系统自动识别 **墙体、窗户、门** 三大建筑构件，支持后续 BIM 建模和建筑能耗仿真。

### 核心特性

- 🎯 **高精度分割** — 基于 UNet + ResNet34，CubiCasa5K 数据集 mIoU 达 **0.787**
- 🔄 **域适应** — 专门优化了黑底 CAD 施工图的识别效果，解决学术数据集→实际工程图的域迁移问题
- ⚡ **CPU 部署** — 提供 ONNX Runtime 推理方案，无需 GPU，单张推理 < 1.5s
- 🌐 **Web 平台** — 开箱即用的 FastAPI 服务 + Glassmorphism 前端界面
- 🏢 **BIM 集成** — 分割结果可自动转换为 IFC 文件，接入建筑能耗计算引擎
- 🖌️ **标注工具** — 内置浏览器端语义标注工具，支持自定义数据集扩展

### 语义类别

| 类别 ID | 名称 | 颜色 | 说明 |
|---------|------|------|------|
| 0 | Background | — | 背景 |
| 1 | Wall | 🔴 红色 | 墙体 + 栏杆 |
| 2 | Window | 🔵 蓝色 | 窗户 |
| 3 | Door | 🟢 绿色 | 门（单开门/双开门/推拉门） |

---

## 🚀 快速开始

**[v1.5.1](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/releases/tag/v1.5.1)** 沿用 M2-DA，新增 CUDA 自动推理、CPU 回退和可选的 FP16 混合精度。第一次使用只需下载一个公开权重文件。支持 JPG、PNG、BMP 图片，扫描 PDF 请先将所需页面转成图片。

### 1. 克隆仓库

```bash
git clone https://github.com/Chunling1/OpenBIM-FloorPlan-AI.git
cd OpenBIM-FloorPlan-AI
```

### 2. 安装依赖

以下示例使用 Python 3.12。在仓库根目录创建并激活虚拟环境。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

在 Linux 或 macOS 上，将第二行换成 `source .venv/bin/activate`。

使用 NVIDIA GPU 时，先按 [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/#v2110) 选择与驱动匹配的版本。以下是本次测试使用的 CUDA 12.8 组合。只用 CPU 可跳过这一步。

```bash
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```

使用公开的 M2-DA 权重时，安装完整依赖并检查 CUDA 是否可用。

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### 3. 下载预训练模型

下载 [M2_DA_FT_v2_best.pt](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/releases/download/v1.0.0/M2_DA_FT_v2_best.pt)，保存到仓库根目录下的 `models/M2_DA_FT_v2_best.pt`。如果没有 `models` 目录，请先创建。

[v1.0.0 发布页](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/releases/tag/v1.0.0) 保留了以下三份权重。v1.5.1 的网页和命令行默认使用 M2-DA，M1、M3 供原版实验使用。

| 模型 | 文件 | 大小 | mIoU |
|------|------|------|------|
| M2-DA (推荐) | `M2_DA_FT_v2_best.pt` | 93 MB | **0.787** |
| M1-Light | `M1_LightUNet_best.pt` | 30 MB | 0.685 |
| M3-DeepLab | `M3_DeepLabV3p_EffB4_best.pt` | 72 MB | — |

v1.5.1 另支持 D、E 两个实验模型，需自备匹配权重。本次发布仅提供源码。文件名与 SHA-256 见 [models.json](models.json)，架构和阈值见 [模型说明](MODEL_CARD.md)。

### 4. 启动 Web 服务

```bash
python server.py
```

打开 [平面图识别](http://127.0.0.1:8070/) 或 [建筑能耗估算](http://127.0.0.1:8070/energy)。两个页面都能切换设备和精度，并显示实际推理设备。按 `Ctrl+C` 停止服务。

### 5. 用示例图试跑

在同一 Python 环境中生成示例图，识别第一个户型并按每像素 0.02 米导出 IFC。

```bash
python benchmark.py --examples --out examples-generated
python predict.py examples-generated/p01-clean.png --out output-M2 --scale 0.02
```

打开 `output-M2/overlay.png` 检查红色墙体、蓝色窗户和绿色门。`mask.npy` 和 `mask.png` 保存与原图对齐的类别 ID，`result.json` 记录模型、实际设备、精度及洞口信息。重新运行时请指定新的空输出目录。

---

## 📊 模型性能

### 模型对比

以下三张表与项目简介中的性能数字沿用 v1.0 的 CubiCasa5K 评估和原环境计时。M2-DA 的 0.787 为含背景的四类平均值。

| 模型 | 架构 | 骨干网络 | 输入尺寸 | 参数量 | mIoU | 推理速度 |
|------|------|---------|---------|--------|------|---------|
| M1 | LightUNet | 自定义 (5层) | 256×256 | ~1.5M | 0.685 | ~0.3s |
| **M2-DA** | **UNet** | **ResNet34** | **512×512** | **~24M** | **0.787** | **~0.8s** |
| M3 | DeepLabV3+ | EfficientNet-B4 | 512×512 | ~19M | — | ~1.0s |

### 分类 IoU 详情 (M2-DA)

| Background | Wall | Window | Door | **Mean** |
|-----------|------|--------|------|----------|
| 0.970 | 0.739 | 0.765 | 0.661 | **0.787** |

### 域适应效果

| 配置 | CubiCasa5K mIoU | CAD 黑底图效果 |
|------|-----------------|---------------|
| M2 原始 | 0.742 | 差 |
| M2 + 域随机化 | **0.787** | 好 |

### v1.5.1 合成图基准

10 个新生成的户型各渲染为清晰、低清、素描、蓝图、彩色批注和组合图，共 60 个输入。下表的 mIoU 只平均墙、窗、门三类，数据和统计口径均与上面的 CubiCasa5K 四类结果不同。

| 模型 | 骨干网络 | 输入尺寸 | 三类 mIoU（ONNX CPU） | ONNX CPU 中位耗时 | CUDA FP32 中位耗时 |
|------|----------|----------|----------------------|------------------|-------------------|
| **M2-DA** | ResNet34 | 512×512 | 77.76% | 422.4 ms | 68.1 ms |
| D | ResNet34 | 512×512 | 81.72% | 578.6 ms | 76.9 ms |
| E | ConvNeXt-Tiny | 768×768 | 72.76% | 1,908.3 ms | 154.2 ms |

本轮使用 RTX 5060 Ti，CPU 推理使用 4 个线程。计时包含图像预处理、推理、后处理和叠加，不含模型加载和文件读写。实测速度随设备与负载变化。

D、E 还输出高窗和无门通道候选层 `high_window.png`、`passage.png`，保留原来的四类 ID。本组合成图上两个模型的高窗 F1 均为 0，通道 F1 分别为 7.93% 和 11.82%，两层都需要人工复核。完整结果与适用范围见 [BENCHMARK.md](BENCHMARK.md)。

---

## 🏋️ 训练

以下保留 M1、M2、M3 的原版实验流程，需另备 CubiCasa5K 数据与对应检查点。D、E 的私有训练数据和标注未公开。

### 数据准备

```bash
# 1. 下载 CubiCasa5K 数据集
python -m pip install requests
python download_dataset.py

# 2. 预计算精确 Mask（从 SVG 标注生成）
python precompute_masks.py
```

### 开始训练

```bash
# 训练 M1 (轻量版, ~3h on RTX 4050)
python train_all.py --model m1

# 训练 M2 (推荐, ~11h on RTX 4050)
python train_all.py --model m2

# 训练 M3 (DeepLabV3+)
python train_all.py --model m3
```

### 域适应微调

```bash
# 对 M2 做域适应训练，提升 CAD 施工图识别能力
python finetune_domain.py
```

### 评估

```bash
# CubiCasa5K 测试集评估
python eval_test_set.py

# 完整 Benchmark (含消融实验)
python benchmark_eval.py
```

### v1.5.1 推理测试

使用公开 M2-DA 权重即可在 CPU 上复算合成图基准，无需下载训练集。

```bash
python -m pip install -r requirements-test.txt
python -m pytest tests -q
python benchmark.py --model M2-DA --backend torch --device cpu --out benchmark-output
python geometry_metrics.py benchmark-output
```

需要额外权重或 CUDA 的集成测试需显式启用，默认跳过。备齐三个模型的 ONNX 和 PyTorch 权重及 CUDA 环境后，可运行 `python benchmark.py --matrix --out benchmark-output-matrix`，对比 CPU ONNX、CPU PyTorch、CUDA FP32 和 CUDA FP16，共 720 次计分推理。

更多集成测试开关和环境配置见 [v1.5.1 运行手册](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/blob/v1.5.1/README.md)。

---

<a name="-标注工具"></a>

## 🖌️ 标注工具

内置浏览器端语义标注工具，支持对自定义建筑平面图进行像素级标注。

```bash
python label_tool/server.py --data-dir examples-generated --mask-dir output-labels
# 访问 http://127.0.0.1:8099
```

上例使用快速开始中生成的图片。标注自有图纸时，把 `--data-dir` 和 `--mask-dir` 指向 Git 仓库外的本地目录。

**功能特性**

- 画笔/橡皮擦工具，支持笔刷大小调节
- 墙体(红)/窗户(蓝)/门(绿) 三类标注
- 标注结果自动保存为 `.npy` 格式
- 实时标注进度统计

---

## 🚀 部署

### GPU 与 CPU 推理

命令行和网页默认自动选择。具备 CUDA、相应的 PyTorch 环境和模型权重时优先使用 GPU FP32。CPU 侧优先选用可用的 ONNX 文件，只有公开的 `.pt` 权重时也能用 PyTorch 在 CPU 上运行。

| 运行方式 | `predict.py` 参数 | 说明 |
|---------|-------------------|------|
| 自动 | 不指定设备 | 显存不足时重试 CPU，回退原因写入 `result.json` |
| GPU | `--device cuda` | 手动指定 CUDA 不可用时会报错 |
| GPU 混合精度 | `--device cuda --precision fp16` | 前向使用混合精度，概率和滑窗融合保留 FP32 |
| CPU | `--device cpu` | 加 `--backend torch` 可指定 PyTorch |
| ONNX | `--backend onnx` | 使用 ONNX Runtime 的 CPU 后端 |

```bash
python predict.py examples-generated/p02-blueprint.png --device cpu --out output-cpu
python predict.py examples-generated/p03-markup.png --device cuda --precision fp16 --out output-gpu
```

可用 `--model D` 或 `--model E` 切换实验模型，`--models` 或环境变量 `OPENBIM_MODELS` 指定权重目录。长边超过 1024 像素的大图可加 `--slide` 启用滑窗。FP16 的速度收益取决于硬件和模型。

### ONNX CPU 部署

已有匹配的 `models/M2-DA.onnx` 时，可在单独的 Python 环境中只安装 `requirements-onnx.txt`，无需 PyTorch 或 GPU。公开下载的 `.pt` 文件不能直接当作 ONNX 使用。

```bash
python -m pip install -r requirements-onnx.txt
```

```python
from deploy.floorplan_onnx import get_segmenter

segmenter = get_segmenter("models/M2-DA.onnx")
result = segmenter.predict("examples-generated/p01-clean.png", use_preprocessing=True)

# result['mask']     - 语义分割 Mask
# result['overlay']  - 可视化叠加图
# result['geometry'] - 墙/窗/门几何信息
```

### FastAPI 服务

运行 `python server.py`，在 [本机 API 文档](http://127.0.0.1:8070/docs) 查看请求参数。默认仅监听 `127.0.0.1`。

| 接口 | 用途 |
|------|------|
| `GET /api/health` | 检查版本、CUDA 设备和已找到的权重 |
| `GET /api/model-info` | 查询模型配置与语义类别 |
| `POST /api/predict` | 通过 `file` 上传图像，支持 `model`、`backend`、`device`、`precision`、`slide` 和 `preprocessing` |
| `POST /energy/ai_recognize` | 通过 `raster_file` 上传图像，用 `report_number` 关联识别结果 |
| `POST /energy/ai_simulate` | 在同一服务进程中使用相同的 `report_number` 估算能耗 |

---

## 🏗️ 扩展功能

### Mask → IFC 自动建模

指定 `--scale` 后，命令行会把分割结果转换为 IFC 2x3 几何草模。快速开始中的 `output-M2/model.ifc` 使用示例比例尺。处理实际图纸时，请用已知尺寸核定每个原图像素代表的米数。

```python
import numpy as np
from mask_to_ifc import mask_to_ifc

mask = np.load("output-M2/mask.npy", allow_pickle=False)
summary = mask_to_ifc(mask, "review.ifc", scale=0.02, door_state={})
```

省略 `door_state` 时按类别 3 导出门。传入空字典可先将门洞全部标为待核。对照 `result.json` 中的 `door_candidates`，可在 `review.json` 中写入 `{"1":"door","2":"passage"}`，再用相同图像和模型加上 `--door-state review.json --scale 0.02` 重跑。只有确认的门会生成 IfcDoor。掩膜变化后需重新核对编号。

门窗宽度按轴对齐跨度估算，斜墙和弧线需复核。窗台、窗高和门高使用示例参数。

### 建筑能耗计算

基于度日数法，内置哈尔滨、北京、上海、广州和昆明的气候参数。

```python
from energy_calc import calculate_building_energy

params = {"city_id": "beijing", "floor_area_m2": 120, "window_length_m": 8}
result = calculate_building_energy(params, {})
print(result["breakdown_eui"])
```

输出包含供暖、制冷、照明、设备、通风和热水六项能耗强度。网页识别的几何量可能包含内墙和内窗，结果仅供初步估算，不能用于合规判定。历史记录默认保存在本机 `energy_reports.db`，可用 `OPENBIM_DB` 指定其他路径。

---

## 📁 项目结构

```
OpenBIM-FloorPlan-AI/
├── train_all.py              # 统一训练脚本 (M1/M2/M3)
├── train.py / train_v2.py    # 历史训练版本
├── finetune_domain.py        # 域适应微调
├── precompute_masks.py       # CubiCasa5K Mask 预计算
├── download_dataset.py       # 数据集下载
├── predict.py                # 统一命令行推理和设备选择
├── models.json               # 模型配置、权重文件名与 SHA-256
├── MODEL_CARD.md             # 模型结构、预处理和使用限制
├── inference_api.py          # PyTorch 推理 API
├── server.py                 # FastAPI Web 服务
├── energy_calc.py            # 建筑能耗计算引擎
├── mask_to_ifc.py            # Mask → IFC 转换
├── eval_test_set.py          # 测试集评估
├── benchmark_eval.py         # 原版评估
├── benchmark.py              # 合成图推理基准
├── benchmark_cases.py        # 合成户型和渲染条件
├── geometry_metrics.py       # 几何诊断
├── BENCHMARK.md              # 指标定义和实测结果
├── tests/                    # 推理、标注和 IFC 回归测试
├── locks/                    # CPU 测试环境依赖版本
│
├── models/                   # 本地权重目录 (自行创建)
├── deploy/                   # ONNX 部署脚本
│   └── floorplan_onnx.py
├── web/                      # Web 前端
│   ├── index.html
│   ├── app.js
│   ├── runtime.js
│   ├── energy_calc_view.html
│   └── style.css
├── label_tool/               # 标注工具
│   ├── server.py
│   └── static/index.html
└── data/                     # 数据目录
```

---

## 🤝 Contributing

### 🏷️ 社区共建标注 — 最需要你的帮助！

我们正在构建一个**开放的建筑平面图标注数据集**，任何人都可以贡献标注！

仅使用可以公开分享的图纸和标注。导出脚本会将文件写入社区目录，私人图纸请留在本地。

```bash
# 1. Fork 并克隆仓库
# 2. 运行标注工具
python label_tool/server.py \
    --data-dir community_annotations/images \
    --mask-dir community_annotations/annotations

# 3. 在浏览器中标注: http://localhost:8099
# 4. 导出并提交 PR
python label_tool/export_contribution.py --annotator-name "你的名字"
git status --short --ignored community_annotations/
# 核对待公开的文件后，按贡献指南提交 PR
```

📖 详细步骤请参阅 [CONTRIBUTING.md](CONTRIBUTING.md)

感谢社区贡献的 [IFC 洞口宽度与标注配对修复](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/pull/7)，以及 [Li-Rui-Zhe 的彩色标注墙体修复](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/pull/9)。

### 其他贡献方向

- 🏢 **商业建筑数据集** — 收集标注办公楼、酒店、商场等商业建筑平面图
- 📐 **新语义类别** — 扩展识别楼梯、电梯、家具等更多构件
- 🧠 **模型优化** — 尝试更好的骨干网络或分割架构
- 🌍 **数据增强** — 更多域适应策略
- 📱 **前端优化** — React/Vue 重构前端

```bash
# Fork 仓库后
git checkout -b feature/your-feature
# 修改代码...
git commit -m "Add: your feature"
git push origin feature/your-feature
# 提交 Pull Request
```

---

## 📄 License

[MIT License](LICENSE) 适用于源码。模型权重的分发说明见 [MODEL_CARD.md](MODEL_CARD.md)。

---

<a name="english"></a>

## English

**OpenBIM FloorPlan AI** is a deep learning system that automatically converts 2D architectural floor plans into structured semantic data. It detects **walls, windows, and doors** with a domain-adapted UNet+ResNet34 model achieving **0.787 mIoU** on CubiCasa5K. Features include ONNX CPU deployment, a built-in web annotation tool, IFC export, and building energy simulation.

### What's new in v1.5.1

The default M2-DA model runs on CUDA when available and falls back to CPU in automatic mode. Download the [original M2-DA checkpoint](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/releases/download/v1.0.0/M2_DA_FT_v2_best.pt) into `models/`, install `requirements.txt` with Python 3.12 and run `python server.py`. Convert scanned PDF pages to images before inference.

The optional D and E models require separate weights. See the [model card](MODEL_CARD.md) and [synthetic benchmark](BENCHMARK.md). The benchmark averages only walls, windows and doors, while the original CubiCasa5K result includes the background class.
