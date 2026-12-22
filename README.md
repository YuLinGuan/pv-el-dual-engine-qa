# PV-EL Dual-Engine QA — 光伏电池片 EL 智能质检系统

[![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%2F%20CUDA-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8s-111827)](https://github.com/ultralytics/ultralytics)
[![PatchCore](https://img.shields.io/badge/Anomalib-PatchCore-D97706)](https://github.com/openvinotoolkit/anomalib)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit%201.68-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-059669.svg)](LICENSE)

面向真实工业长尾与未知缺陷场景的**光伏电池片 EL（电致发光）智能质检系统**。针对产线常见缺陷样本极度不均、新型缺陷不断出现导致单 YOLO 静默漏检的核心痛点，构建了一套 **「已知缺陷定位（YOLO）+ 未知异常无监督拦截（PatchCore）+ RAG 大模型质检员 + 人工复核数据闭环」** 的四层架构系统，支持**纯 CPU 本地离线运行**与一键部署。

---

## 核心亮点

- **开放集双引擎互补**：并行融合高分辨率 YOLOv8s 目标检测与仅用 **500 张正常片**训练的 PatchCore 无监督异常检测，在未覆盖的 5 类纯未知缺陷上将漏检率从单 YOLO 的 **`41.46%` 骤降至 `2.44%`（高召回档 `0.00%`）**。
- **真实工业大数据集无泄漏评测**：基于 **PVEL-AD（36,543 张近红外 EL 图）** 完成全量摸底、发现官方 `test/` 无公开标签后实施 `seed=42` 分层 70/15/15 划分及 1,300 张互斥正常片抽样，完成 **E1–E6** 全套可复现实验。
- **高可用 RAG AI 质检员**：内置《EL 缺陷判定与成因手册》（`[EL-01]`–`[EL-13]`）轻量关键词 RAG，默认直连 **DeepSeek**（支持切换 **Gemini** 多模态或任意 OpenAI 兼容本地模型如 Ollama/vLLM）；**断网或无 API Key 时无缝切换至本地规则引擎**，检测主流程零中断。
- **完整数据闭环与极致工程体验**：SQLite 持久化检测全轨迹，人工复核确认的未知缺陷自动归档至 `data/feedback/` 反哺迭代；默认暗色/亮色 5 套高对比离线主题 + 16 槽 JPEG LRU 缓存（回切 `< 70 ms`），纯 CPU 双引擎单张耗时约 **`336 ms`**。

---

## 界面预览

| 未知缺陷拦截：模型 A（0 框漏检）+ PatchCore（0.9496 拦截） | 切换自训模型 B：精准框出 7 处竖向位错（350 ms CPU） |
| :---: | :---: |
| ![Unknown Defect Intercepted](docs/assets/ui_unknown_intercept.jpg) | ![Model B 12-Class Detection](docs/assets/ui_model_b_detect.jpg) |

| RAG AI 质检员：结构化等级/成因/建议报告单 | 质检数据看板：KPI、缺陷谱分布与历史追溯 |
| :---: | :---: |
| ![AI Inspector Report](docs/assets/ui_ai_report.jpg) | ![Analytics Dashboard](docs/assets/ui_dashboard.jpg) |

---

## 系统架构

```mermaid
flowchart TD
    IN["输入：单张 / 批量 EL 图像"] --> Y["引擎 1：YOLO 已知缺陷检测<br/>模型 A 开源 7 类 ONNX / 模型 B 自训 12 类 YOLOv8s"]
    IN --> P["引擎 2：PatchCore 无监督异常检测<br/>仅用 500 张正常片训练 · 输出异常分数与热力图"]
    Y --> F["三态融合判定 (core/fusion.py)"]
    P --> F
    F -->|"YOLO 有框"| NG["NG（已知缺陷拦截）"]
    F -->|"0 框 且 分数 ≥ 0.6963"| UNK["疑似未知缺陷（待人工复核）"]
    F -->|"均无异常"| OK["OK（合格放行）"]
    NG --> L["AI 质检员（RAG + DeepSeek / 本地规则引擎）"]
    UNK --> R["人工复核队列 → data/feedback/（闭环回流）"]
    L --> DB["SQLite 持久化 & 数据看板"]
    OK --> DB
    R --> DB
```

---

## 核心实验结果（E1–E6，纯离线 CPU 实测）

完整数据、逐类指标与图表见 [`outputs/experiments/results.md`](outputs/experiments/results.md)。

| 实验 | 关键配置 | 核心实测结果 |
|---|---|---|
| **E1** 开源基线评估 | 模型 A（开源 7 类 ONNX，n=675 + 300 正常） | 7 类 `mAP@0.5 = 0.9339*` · 正常片 FPR **`11.00%`**（33/300） |
| **E2** 自主微调对比 | 模型 B（YOLOv8s 12 类，混入 300 张正常背景片） | 全 12 类 `mAP@0.5 = 0.7830` · 共享 7 类 **`0.9045`** · 正常片 FPR 降至 **`4.33%`**（↓60.6%） |
| **E3** 无监督异常检测 | PatchCore（500 正常片拟合，n=975 独立测试集） | **`AUROC = 0.7874`** · `AP = 0.9087` · 正常片 FPR **`2.33%`** · 报警样本 16px 定位 **`80.89%`** |
| **E4（核心）** 未知缺陷漏检率 | 模型 A 未覆盖 5 类纯未知缺陷（n=41，保守口径） | 单 YOLO **`41.46%`** → 双引擎 **`2.44%`**（降幅 **-94.12%**）· 高召回档 **`0.00%`** |
| **E5** 本地 CPU 速度 | 空闲 CPU 基准（30 张随机图，3 次预热） | 双引擎 B **`336.12 ms/张`（2.98 FPS）** · 双引擎 A `354.77 ms/张`（2.82 FPS） |
| **E6** 失败与互补分析 | 独立测试集典型样本挖掘 | 覆盖位错救回、极长尾划痕（全集 5 框）、孤立断栅 YOLO 互补与晶界暗纹误报 4 类 |

![E4 Unknown Defect Miss Rate Comparison](outputs/experiments/e4_miss_rate_comparison.png)

> *\* 注：模型 A 为第三方开源预训练模型（源自 PVEL-AD），无法排除其原始训练数据与本文划分测试集存在重叠的可能，故 E1 指标仅供参考。*

---

## 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/YuLinGuan/pv-el-dual-engine-qa.git
cd pv-el-dual-engine-qa
```

### 2. 下载模型权重并放入 `weights/`

为保持仓库轻量，模型权重通过 **GitHub Release [`v1.0.0`](https://github.com/YuLinGuan/pv-el-dual-engine-qa/releases/tag/v1.0.0)** 与原始开源仓库分发：

| 文件 | 来源 | 放置路径 | 说明 |
|---|---|---|---|
| `model_b_yolov8s.pt` (`21.5 MB`) | [Release `v1.0.0`](https://github.com/YuLinGuan/pv-el-dual-engine-qa/releases/tag/v1.0.0) | `weights/model_b_yolov8s.pt` | 本项目基于 `yolov8s.pt` 在 PVEL-AD 12 类上自主微调 |
| `patchcore_model.pt` (`245.1 MB`) | [Release `v1.0.0`](https://github.com/YuLinGuan/pv-el-dual-engine-qa/releases/tag/v1.0.0) | `weights/patchcore/model.pt` | 本项目仅用 500 张正常片拟合导出的离线 CPU PatchCore |
| `patchcore_metadata.json` | [Release `v1.0.0`](https://github.com/YuLinGuan/pv-el-dual-engine-qa/releases/tag/v1.0.0) | `weights/patchcore/metadata.json` | 验证集标定阈值（默认 `0.696274` / 高召回 `0.633140`） |
| `model_a_el.onnx` (`80.5 MB`，可选) | [azizasyd/yolov11-el-fault-detector](https://huggingface.co/azizasyd/yolov11-el-fault-detector) 或 [avinashreddy09/solar-defect-models](https://huggingface.co/avinashreddy09/solar-defect-models) | `weights/model_a_el.onnx` | 第三方开源 7 类基线模型（如需复现 E1/E4 与双模型切换） |

### 3. 一键启动（Windows，推荐）

直接双击根目录 **`start.bat`**（自动创建 `.venv`、通过清华 PyPI 镜像安装纯 CPU 依赖、自检权重并打开 `http://localhost:8501`）。

或命令行手动启动：

```bash
python -m venv .venv
.venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
cp .env.example .env
HF_HUB_OFFLINE=1 streamlit run app/Home.py
```

### 4. 大模型配置（可选）

系统核心双引擎检测、数据看板与人工复核 **100% 本地离线运行**。如需启用在线大模型生成增强版质检报告，编辑 `.env`：

```dotenv
LLM_PROVIDER=deepseek          # deepseek | gemini
DEEPSEEK_API_KEY=              # 留空则自动无缝切换至本地规则引擎（RAG 手册驱动）
DEEPSEEK_BASE_URL=https://api.deepseek.com   # 可改为内网 Ollama / vLLM 的 OpenAI 兼容地址
DEEPSEEK_MODEL=deepseek-chat
```

---

## 目录结构

```text
pv-el-dual-engine-qa/
├─ app/                  # 4 页面 Streamlit 工作台、主题 CSS 与离线壁纸
├─ core/                 # 配置、双引擎推理、三态融合、RAG、LLM 容错与 SQLite
├─ docs/
│  ├─ knowledge/         # 《EL 缺陷判定与成因手册》（[EL-01]–[EL-13]）
│  └─ assets/            # README 实机展示图
├─ notebooks/            # 云端训练参考 Notebook（YOLO / PatchCore）
├─ outputs/experiments/  # E1–E6 实测汇总、CSV、PNG 与失败案例 JSON
├─ samples/              # 10 张内置典型演示 EL 图像（已知 / 未知 / 正常）
├─ scripts/              # 数据摸底、分层划分、训练、离线评测与打包脚本
├─ weights/              # 本地权重放置目录（git 忽略，仅保留 .gitkeep）
├─ start.bat             # Windows 零代理一键启动脚本
├─ requirements.txt      # 固定版本号纯 CPU 运行依赖
└─ LICENSE               # MIT License
```

---

## 数据集、第三方模型与致谢

- **PVEL-AD 数据集**：B. Su, H. Chen, P. Chen, G. Bian, K. Liu, W. Liu, *"Deep Learning-Based Solar-Cell Manufacturing Defect Detection with Complementary Attention Mechanism"*, *IEEE Transactions on Industrial Informatics*, 2021, 17(6): 4084–4095.
- **PatchCore & Anomalib**：K. Roth et al., CVPR 2022; S. Akcay et al., IEEE ICIP 2022.
- **开源基线模型 A（非本项目训练）**：源自 Hugging Face 仓库 [`azizasyd/yolov11-el-fault-detector`](https://huggingface.co/azizasyd/yolov11-el-fault-detector)（`content/best.onnx`，卡片标注 Apache-2.0）及逐字节同源镜像 [`avinashreddy09/solar-defect-models`](https://huggingface.co/avinashreddy09/solar-defect-models)（`micro_crack_el_detector.onnx`，卡片标注 MIT）；ONNX 内嵌元数据标示 `AGPL-3.0`，请遵循原仓库许可证使用。
- **本项目自主完成部分**：PVEL-AD 数据摸底与防泄漏划分、开源模型校验与类别映射、YOLOv8s 12 类微调（模型 B）、PatchCore 无监督拟合与纯 CPU 离线部署改造、三态融合判定、E1–E6 全套对比实验、RAG 手册与容错 AI 质检员、SQLite 看板闭环及完整前端工作台。

## License

本项目原创代码基于 [MIT License](LICENSE) 开源；第三方数据集与模型权重遵循其各自原始许可证。
