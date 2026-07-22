# ZoomEarth-3B XLRS-Bench-lite 复现实验（第一遍）

这个分支保存第一遍完整复现所使用的适配代码、逐样本输出和统计结果。它对应修复前的实验管线；因此不要把它和 `master` 分支的第二遍坐标修复管线混用。

## 复现内容

- 数据集：公开的 [XLRS-Bench-lite](https://huggingface.co/datasets/initiacms/XLRS-Bench-lite)，固定 revision `e540ee2aa745ce9a83784ae76541ddb7f79f03ac`。
- 权重：公开的 [ZoomEarth-3B](https://huggingface.co/HappyBug/ZoomEarth-3B)，固定 revision `5fea01439638d26a33f5e7c038739a74196264a4`。
- 运行范围：3,080 条 `train` split 样本，原始顺序不变。
- 结果：`results/zoomearth-xlrs-lite.jsonl` 和 `results/zoomearth-xlrs-lite-metrics.json`。

第一遍结果为 `747/3,080 = 24.25324675%` micro，13 类 macro 为 `28.29166667%`。该结果是第一遍缺陷基线；后续修复版在 `master` 分支，不能用后者代码对本分支 JSONL 作“原样”解释。

## 目录和外部文件

仓库根目录是运行根目录。权重和数据集不提交到 Git，下载后必须放成下面的相对路径：

```text
repository-root/
├── checkpoints/ZoomEarth-3B/
│   ├── config.json
│   ├── model-00001-of-00002.safetensors
│   ├── model-00002-of-00002.safetensors
│   └── 其余 tokenizer/processor 文件
└── data/XLRS-Bench-lite/
    ├── dataset_dict.json
    └── train/
        ├── data-00000-of-00074.arrow ... data-00073-of-00074.arrow
        ├── dataset_info.json
        └── state.json
```

安装 Python 3.10 环境。CUDA 12.1 环境先从 PyTorch 官方索引安装已测试的 GPU wheel，再安装其余依赖：

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu121 \
  torch==2.4.1 torchvision==0.19.1
python -m pip install -r requirements-reproduction.txt
python run_scripts/download_model.py
python run_scripts/download_xlrs_lite.py --workers 4
bash run_scripts/verify_assets.sh
```

模型下载脚本和数据下载脚本都使用公开地址，不需要 Hugging Face token。网络受限时，可设置 Hugging Face Hub 的标准镜像或先把同一 revision 的文件放入上述相对路径，再运行校验。

## 运行第一遍

完整重新推理：

```bash
bash run_scripts/run_former.sh
```

默认输出为 `results/reproduced-former.jsonl`，不会覆盖随仓库发布的权威结果。中断后使用 `RESUME=1 bash run_scripts/run_former.sh` 续跑；也可通过相对路径环境变量 `OUTPUT_PATH`、`METRICS_PATH` 指定其他输出。

这会加载 `checkpoints/ZoomEarth-3B`、`data/XLRS-Bench-lite`，并把结果写回 `results/`。第一遍使用发布版适配器的采样设置：FP16 模型、Accelerate BF16、全局最长边 1024、crop 最小边 512、crop 最长边 512、`do_sample=True`、`temperature=0.01`、`max_new_tokens=1024`。第一遍没有人为固定 seed，因此 GPU 重新推理可能逐 token 不完全一致；固定提供的 JSONL 是该次运行的权威结果。

只验证仓库内提供的结果和评分：

```bash
bash run_scripts/verify_results.sh
```

运行结果完整性与重新评分测试：

```bash
PYTHONPATH=src/eval python -m unittest discover -s src/eval -p 'test_*.py'
```

## 文件说明

- `src/eval/infer_xlrs_lite.py`：第一遍实际运行的适配器；其 SHA256 为 `ba522c8a22bedcd5c26c7056b8bdc578f063a285fb9807a46acd718f138ae11a`。
- `src/eval/infer_upstream_reference.py`：公开 ZoomEarth `src/eval/infer.py` 的本地参考快照。
- `run_scripts/download_xlrs_lite.py`：固定数据 revision，仅下载 `load_from_disk` 所需的 77 个文件并做源摘要校验。
- `artifacts/model-sha256.txt`：11 个权重、tokenizer、processor 文件的 SHA256。
- `artifacts/xlrs-lite-sha256.txt`：数据文件本地 SHA256；`artifacts/xlrs-lite-source-digests.tsv` 保存上游摘要。

`results/` 中的 JSONL 保留了每条样本的 prompt、两阶段输出、bbox、预测、真值、耗时和错误状态，可用于审计，而不是只保留一个总分。

## 许可证和数据说明

代码沿用公开 ZoomEarth 仓库的许可证信息。ZoomEarth-3B 权重页面标注 Apache-2.0；XLRS-Bench-lite 页面标注 CC BY-NC-SA 4.0，并附带其图像来源的额外使用限制。使用者应遵守上游权重、数据集和图像来源的条款。
