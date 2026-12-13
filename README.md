# OpenBIM FloorPlan AI v1.5.1

将 JPG、PNG 或 BMP 平面图识别为墙、窗、门掩膜，在本机复核后导出 IFC。保留 M2-DA，增加 D、E 两个候选。D、E 另输出高窗和无门通道候选层。私有图纸、标注、训练库和原始检查点均不随包分发。

- [模型结构、阈值及限制](MODEL_CARD.md) · [机器可读配置及 SHA-256](models.json)
- [60 个合成输入的实测结果和指标定义](BENCHMARK.md)
- [上游 v1.0 时代的训练说明与历史口径](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/blob/cd54c7e150362c76e3fd00f8eceadefb785f2154/README.md)

## 在本机运行

命令行和两个网页默认自动选择设备。具备可用 CUDA、PyTorch 依赖及相应权重时，优先使用 GPU FP32。CPU 侧优先使用 ONNX，只有 PyTorch 权重时也能在 CPU 上运行。可在网页手动指定设备，结果中显示实际设备和精度。

### 从 GitHub 运行 M2-DA

Git 版本包含源码、配置、测试与基准报告。模型二进制单独管理。以下 PowerShell 示例使用 Python 3.12 和 [v1.0.0 的 M2-DA](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/releases/tag/v1.0.0)，下载目标为本机新建的 `models` 文件夹。已有权重可跳过下载。D/E 需要另外取得匹配 [models.json](models.json) 的权重，当前 Git 版本未提供下载。

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force -Path models | Out-Null
$url = "https://github.com/Chunling1/OpenBIM-FloorPlan-AI/releases/download/v1.0.0/M2_DA_FT_v2_best.pt"
if (-not (Test-Path "models/M2_DA_FT_v2_best.pt")) {
    Invoke-WebRequest -Uri $url -OutFile "models/M2_DA_FT_v2_best.pt"
}
```

若使用 NVIDIA GPU，可在安装项目依赖前选用与显卡驱动匹配的 PyTorch 构建。以下为本轮测试使用的 CUDA 12.8 版本组合，其他环境请见 [PyTorch 官方安装表](https://pytorch.org/get-started/previous-versions/#v2110)。CPU 用户跳过此段。

```powershell
& $py -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```

```powershell
& $py -m pip install -r requirements.txt
& $py -c "import torch; print(torch.__version__, torch.cuda.is_available())"
& $py benchmark.py --examples --out examples-generated
& $py predict.py examples-generated/p01-clean.png --out output-M2 --scale 0.02
& $py server.py
```

打开 [本机识别界面](http://127.0.0.1:8070/) 或 [简化能耗估算](http://127.0.0.1:8070/energy)。Ctrl+C 可停止服务。网页默认在本机运行，图纸通过回环地址提交。能耗历史保存在本地 `energy_reports.db`，可用 `OPENBIM_DB` 更改路径。已安装后可以断网使用。

### 已有独立模型包

解压权重，让 `models` 与 `predict.py` 同级，或用环境变量 `OPENBIM_MODELS` 指定权重目录。命令行也可用 `--models`。仅使用 ONNX CPU 时只需安装 `requirements-onnx.txt`。两份 `locks` 记录 CPU 验收环境，包含测试依赖。不要将 CPU 版 torch 锁文件覆盖到已安装 CUDA 的环境中。

| 模式 | 命令行参数 | 行为 |
|---|---|---|
| 自动 | 省略参数 | 可用时选 CUDA FP32。自动模式显存不足会重试 CPU 并在结果中记录回退原因 |
| GPU | `--device cuda` | 需要 PyTorch CUDA 和对应模型。显式请求失败时直接报错 |
| GPU 混合精度 | `--device cuda --precision fp16` | CUDA 自动混合精度前向，概率与融合计算保持 FP32 |
| CPU | `--device cpu` | 优先 ONNX，也可加 `--backend torch` 使用 CPU PyTorch |
| ONNX | `--backend onnx` | 本版本使用 CPUExecutionProvider |

FP16 为可选项。实际速度取决于模型、硬件和本机负载。当前选择、实际推理设备和显存回退分别可在网页与 `result.json` 的 `backend`、`device`、`precision`、`fallback` 中核对。

```powershell
python predict.py examples-generated/p02-blueprint.png --model M2-DA --device cpu --out output-cpu
python predict.py examples-generated/p03-markup.png --model E --device cuda --precision fp16 --out output-E
python predict.py plan.png --model D --slide --scale 0.01 --out output-plan
```

后续命令假定已启用对应 Python 环境。请用本机实际图片替换 `plan.png`。每次指定空输出目录，避免混入上一次的结果。PDF 请先将目标页面渲染为图片。

## 输出与复核

| 文件 | 用途 |
|---|---|
| mask.npy、mask.png | 与原始像素逐点对齐。0 背景，1 墙，2 窗，3 门。原始 ID 图肉眼接近黑色 |
| overlay.png | 原图叠加，红墙、蓝窗、绿门 |
| high_window.png、passage.png | 仅 D/E 提供，取值 0 或 255。高窗可叠在墙上。两层均需人工核验 |
| result.json | 模型、实际后端、哈希、预处理、滑窗状态、宽高和辅助层像素数。指定比例尺时增加洞口候选与导出统计 |
| model.ifc | 仅指定正数 `--scale` 时生成，单位为米/原图像素。示例图为 0.02，真实图需重新核定 |

```python
import numpy as np
from mask_to_ifc import mask_to_ifc
from energy_calc import calculate_building_energy

mask = np.load("output-D/mask.npy", allow_pickle=False)
summary = mask_to_ifc(mask, "review.ifc", scale=0.02, door_state={})
estimate = calculate_building_energy({"floor_area_m2": 120, "window_length_m": 0}, {})
```

未传 `door_state` 时兼容旧四类，按类别 3 导出门。在需要人工核定门扇的工作中，先传空字典让全部门洞待核。对照 `result.json` 的 `door_candidates`，按当前掩膜的连通域 ID 新建 JSON，例如 `{"1":"door","2":"passage"}`。重跑同图同模型时传 `--door-state review.json --scale 0.02`，仅明确的门生成 IfcDoor，通道和未指定项分别列入 `passage_ids` 与 `pending_door_ids`。改变输入或掩膜后需要重新核对 ID。辅助候选不自动修改四类结果。

## 现有标注工具和本地接口

```powershell
python label_tool/server.py --data-dir examples-generated --mask-dir output-labels
```

访问 [原标注工具](http://127.0.0.1:8099/)。标注文件保留在本机，自有图纸请放在 Git 工作区以外。社区贡献导出脚本会复制文件到社区目录，私有数据请勿运行该脚本。

- `GET /api/health` 返回版本、CUDA 设备、后端、已找到的权重类型和各模型自动模式的首选设备。加载时才校验完整性。
- `POST /api/predict` 使用 multipart 字段 `file`、`model`、`backend`、`device`、`precision`、`slide`、`preprocessing`。返回图像、几何、推理记录、辅助层 PNG 的 Base64。
- `POST /energy/ai_recognize` 的图片字段为 `raster_file`，另传 `report_number` 关联当前进程的几何缓存。会话内用同一编号提交 `POST /energy/ai_simulate`。
- `GET /api/model-info` 返回模型配置。服务默认只绑定 127.0.0.1。

## 验收与适用范围

```powershell
python -m pip install -r requirements-test.txt
python -m pytest tests -q
python benchmark.py --model M2-DA --backend torch --device cpu --out benchmark-output
python geometry_metrics.py benchmark-output
```

提供三模型的 ONNX 和 PyTorch 权重后，可执行 `python benchmark.py --matrix --out benchmark-output-matrix` 复算 720 次计分推理。矩阵模式依次运行 CPU ONNX、CPU PyTorch、CUDA FP32 与 CUDA FP16，不允许设备回退。也可只跑 `python benchmark.py --model M2-DA --device cuda --precision fp16`。有完整 CUDA 环境与三模型权重时设置 `OPENBIM_CUDA=1` 运行 GPU 滑窗测试。设置 `OPENBIM_PAIRED=1` 运行三模型真实滑窗比对，设置 `OPENBIM_ONNX_MODEL`、`OPENBIM_TORCH_MODEL` 为本地 M2-DA 文件路径可启用旧接口回归。可移植源码包不包含上游商业示例图，两条依赖该图的回归只在上游完整检出目录执行。

v1.5.1 包含 G01 至 G05 回归。按像素行合并墙体矩形，保留净空和真实厚度，复杂轮廓可能产生较多短墙段。房间按封闭背景计数，门窗宽度按轴对齐跨度估算，斜墙和弧线仍有限制。IFC 是几何草模，窗台、窗高和门高采用示例参数。IDF 仅完成矩形样例的文件结构检查。简化能耗页含内墙和内窗，不能用于合规判断。真实凹多边形、跨房间热边界和多区模拟属于后续工作。

社区贡献保留 PR #7 的洞口宽度和标注配对回归，以及 Li-Rui-Zhe 的 [PR #9](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/pull/9) 彩色标注修复。源码沿用 [MIT](LICENSE)。模型文件单独管理，授权范围见模型说明。

## English quick reference

Use Python 3.12 and the original M2-DA checkpoint from the v1.0.0 release. Install a suitable PyTorch build and `requirements.txt`, place the checkpoint under `models/`, then run `python server.py`. Auto mode prefers CUDA FP32. Use `--device cpu` to force CPU or `--device cuda --precision fp16` to request mixed precision. The public baseline can be evaluated with `python benchmark.py --model M2-DA --backend torch`. Running the full matrix requires separate weights. D/E auxiliary layers are experimental and require human review. Private training data is excluded.
