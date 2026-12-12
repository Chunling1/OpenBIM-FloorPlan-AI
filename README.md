# OpenBIM FloorPlan AI v1.5

将 JPG、PNG 或 BMP 平面图识别为墙、窗、门掩膜，在本机复核后导出 IFC。保留 M2-DA，增加 D、E 两个候选。D、E 另输出高窗和无门通道候选层。私有图纸、标注、训练库和原始检查点均不随包分发。

- [模型结构、阈值及限制](MODEL_CARD.md) · [机器可读配置及 SHA-256](models.json)
- [60 个合成输入的实测结果和指标定义](BENCHMARK.md)
- [上游 v1.0 时代的训练说明与历史口径](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/blob/cd54c7e150362c76e3fd00f8eceadefb785f2154/README.md)

## 在本机运行

在同一个空文件夹中解压源码包和所需权重包，让 `models` 目录与 `predict.py` 同级。以下命令以 Windows PowerShell 和 Python 3.12 为例。先安装 ONNX CPU 版。若还要用 PyTorch，将安装文件换为 `requirements.txt`。随包的 `locks` 文件记录两套验收环境（均含测试依赖）。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-onnx.txt
.\.venv\Scripts\python.exe benchmark.py --examples --out examples-generated
.\.venv\Scripts\python.exe predict.py examples-generated/p01-clean.png --model D --out output-D --scale 0.02
.\.venv\Scripts\python.exe server.py
```

打开 [本机识别界面](http://127.0.0.1:8070/) 或 [简化能耗估算](http://127.0.0.1:8070/energy)。Ctrl+C 可停止服务。网页默认在本机运行，图纸通过回环地址提交。能耗历史保存在本地 `energy_reports.db`，可用 `OPENBIM_DB` 更改路径。已安装后可以断网使用。

权重也可放在独立目录。命令行用 `--models` 或环境变量 `OPENBIM_MODELS` 指定，网页使用后者。CLI 默认 M2-DA + ONNX CPU。网页自动优先 ONNX，可手动选择 PyTorch。仅使用旧版时，把原版 `M2_DA_FT_v2_best.pt` 放进模型目录，安装完整依赖并指定 `--backend torch`。加载前按模型清单核对哈希。不要用不明来源的检查点。

```powershell
python predict.py examples-generated/p02-blueprint.png --model M2-DA --backend onnx --out output-M2
python predict.py examples-generated/p03-markup.png --model E --backend torch --out output-E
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

- `GET /api/health` 返回版本及各模型已找到的权重类型。加载时才校验完整性。
- `POST /api/predict` 使用 multipart 字段 `file`、`model`、`backend`、`slide`、`preprocessing`。返回图像、几何、推理记录、辅助层 PNG 的 Base64。
- `POST /energy/ai_recognize` 的图片字段为 `raster_file`，另传 `report_number` 关联当前进程的几何缓存。会话内用同一编号提交 `POST /energy/ai_simulate`。
- `GET /api/model-info` 返回模型配置。服务默认只绑定 127.0.0.1。

## 验收与适用范围

```powershell
python -m pip install -r requirements-test.txt
python -m pytest tests -q
python benchmark.py --out benchmark-output
python geometry_metrics.py benchmark-output
```

完整环境另可执行 `python benchmark.py --backend both --out benchmark-output-both`。设置 `OPENBIM_PAIRED=1` 运行三模型真实滑窗比对，设置 `OPENBIM_ONNX_MODEL`、`OPENBIM_TORCH_MODEL` 为本地 M2-DA 文件路径可启用旧接口回归。可移植源码包不包含上游商业示例图，两条依赖该图的回归只在上游完整检出目录执行。

v1.5 延续 v1.1 的 G01 至 G05 回归。按像素行合并墙体矩形，保留净空和真实厚度，复杂轮廓可能产生较多短墙段。房间按封闭背景计数，门窗宽度按轴对齐跨度估算，斜墙和弧线仍有限制。IFC 是几何草模，窗台、窗高和门高采用示例参数。IDF 仅完成矩形样例的文件结构检查。简化能耗页含内墙和内窗，不能用于合规判断。真实凹多边形、跨房间热边界和多区模拟属于后续工作。

社区贡献保留 PR #7 的洞口宽度和标注配对回归，以及 Li-Rui-Zhe 的 [PR #9](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/pull/9) 彩色标注修复。源码沿用 [MIT](LICENSE)。模型文件单独管理，授权范围见模型说明。

## English quick reference

Use Python 3.12, install `requirements-onnx.txt`, and place the ONNX files under `models/`. Run `python server.py` for the loopback UI. To reproduce the synthetic comparison, run `python benchmark.py`. D and E add experimental high-window and passage layers. These predictions need human review. The benchmark contains ten generated layouts with six renderings each. Private training data is excluded.
