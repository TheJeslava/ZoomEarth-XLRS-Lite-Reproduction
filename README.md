# ZoomEarth-3B XLRS-Bench-lite 复现实验（第二遍）

这个 `master` 分支保存第二遍完整复现所使用的代码、逐样本结果和诊断批次。第二遍修复了第一遍确认的答案格式冲突，以及 OCC/OCL/OMS 原图坐标被误当成缩略图坐标的问题。

第一遍实际运行代码和 `24.25%` 缺陷基线永久保存在 `former` 分支；两个分支的推理代码和结果不能混用。

## 最终结果

| 指标 | 第二遍 |
|---|---:|
| 样本 | 3,080 / 3,080 |
| Micro | 1,864 / 3,080 = **60.5195%** |
| Macro（13 类等权） | **49.8256%** |
| Stage 1 micro | 1,078 / 3,080 = 35.00% |
| Stage 2 修正 / 损害 | 931 / 145 |
| Runtime errors | 0 |

OCC、OCL、OMS 三个受坐标问题影响的类别共 1,660 条，第二遍分别为：

- Object color（OCC）：590 / 800 = 73.75%
- Object classification（OCL）：690 / 800 = 86.25%
- Object motion state（OMS）：46 / 60 = 76.67%

完整统计在 `results/zoomearth-xlrs-lite-final-metrics.json`，完整逐样本记录在 `results/zoomearth-xlrs-lite-final.jsonl`。

## 固定公开资产

- 权重：[HappyBug/ZoomEarth-3B](https://huggingface.co/HappyBug/ZoomEarth-3B)，revision `5fea01439638d26a33f5e7c038739a74196264a4`。
- 数据：[initiacms/XLRS-Bench-lite](https://huggingface.co/datasets/initiacms/XLRS-Bench-lite)，revision `e540ee2aa745ce9a83784ae76541ddb7f79f03ac`。
- 上游代码：[earth-insights/ZoomEarth](https://github.com/earth-insights/ZoomEarth)，commit `d5174519d8e3ab8dbbe7231143b80b97aa680d93`。

权重和数据集均公开且非 gated。它们体积很大，不提交进 Git；本仓库固定下载 revision 和全部本地 SHA256。

## 相对目录结构

从仓库根目录运行所有命令。下载后必须具有以下结构：

```text
repository-root/
├── checkpoints/ZoomEarth-3B/
│   ├── config.json
│   ├── model-00001-of-00002.safetensors
│   ├── model-00002-of-00002.safetensors
│   ├── model.safetensors.index.json
│   └── tokenizer/processor 配置文件
├── data/XLRS-Bench-lite/
│   ├── dataset_dict.json
│   └── train/
│       ├── data-00000-of-00074.arrow ... data-00073-of-00074.arrow
│       ├── dataset_info.json
│       └── state.json
├── src/eval/
├── run_scripts/
└── results/
```

代码默认相对读取 `checkpoints/ZoomEarth-3B` 和 `data/XLRS-Bench-lite`；脚本会先定位自身所在仓库根目录，因此不依赖克隆位置。

## 环境和下载

测试环境为 Python 3.10、PyTorch 2.4.1+cu121、Transformers 4.49.0、Datasets 3.2.0、Accelerate 1.2.1、RTX 4090 24GB。先创建环境并安装依赖：

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu121 \
  torch==2.4.1 torchvision==0.19.1
python -m pip install -r requirements-reproduction.txt
```

下载固定公开资产并验证：

```bash
python run_scripts/download_model.py
python run_scripts/download_xlrs_lite.py --workers 4
bash run_scripts/verify_assets.sh
```

默认使用 Hugging Face 官方公开地址，不需要 token。可通过 `--endpoint` 显式指定镜像；无论从何处取得文件，都必须通过 `verify_assets.sh` 的仓库固定 SHA256。

## 重新推理

```bash
bash run_scripts/run_master.sh
```

默认输出到 `results/reproduced-master.jsonl` 和对应 metrics，不会覆盖仓库内的权威 final 结果。中断后执行：

```bash
RESUME=1 bash run_scripts/run_master.sh
```

第二遍固定 `seed=20260721`，但 CUDA 生成、驱动和硬件差异仍可能导致逐 token 输出不具备跨机器位级确定性。所谓“原样复现”分两层：代码、版本、参数和数据顺序可以重跑；已发布运行则通过 JSONL/metrics 字节哈希和独立重评分做严格复核。

## 验证发布结果

以下命令不加载权重或数据：

```bash
bash run_scripts/verify_results.sh
```

它会检查 final 和 diagnostics 文件 SHA256、运行 17 项管线单测、重新计算 final metrics，并审计全部 3,080 条的位置/类别完整性及 1,660 条 OCC/OCL/OMS crop-local 坐标不变量。

外部资产放好后再运行：

```bash
bash run_scripts/verify_assets.sh
```

## 文件说明

- `src/eval/infer_xlrs_lite.py`：第二遍实际推理和评分适配器。
- `src/eval/test_infer_xlrs_lite.py`：答案协议、坐标映射、crop-local bbox 和 prompt 隔离单测。
- `src/eval/audit_xlrs_leakage.py`：选项旋转、错误 crop、空白 crop 等反事实泄露对照。
- `src/eval/diagnose_xlrs_stage2.py`：阶段二 prompt 结构诊断。
- `results/diagnostics/`：OCL/OMS 小批次、泄露审计和 remaining-50 验证，不参与 final 结果拼接。
- `docs/EXPERIMENT.md`：修复内容、完整分类结果和验收证据。

## 许可证和结果解释

ZoomEarth-3B 页面标注 Apache-2.0；XLRS-Bench-lite 页面标注 CC BY-NC-SA 4.0，并对若干图像来源附加限制。本仓库不分发权重或数据集，只提供下载定位和摘要。

论文 `40.20` 是完整版 XLRS-Bench 32,389 条上的 micro；本仓库是公开 XLRS-Bench-lite 3,080 条，因此第二遍 `60.52%` 不能被称作论文完整版 `40.20` 的同口径复现。
