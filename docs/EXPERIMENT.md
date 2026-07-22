# 第二遍实验记录

## 修复内容

第一遍的主要问题不是权重文件错误。模型文件与公开 revision 的哈希完全一致，根因在适配管线：

1. ZoomEarth 发布指令要求 `<answer>` 为 word/phrase，而 XLRS 评分需要字母；第一遍出现大量数字、颜色词和 Yes/No，官方字母提取后为空。
2. OCC、OCL、OMS 的题面包含 `Image resolution` 和原图 `Bounding box`。第一遍把这个原图 bbox 当作阶段一 1024px 全局图坐标，再乘缩放比，导致二次过度放大和错误 crop。

第二遍按类别只注入当前答案协议：11 类单选 A-D、OMS 单选 A-B、Overall land-use 生成 A-D 的有序子集。坐标处理改为：

1. 从题面解析 `(原图分辨率, 原图 bbox)`。
2. 阶段一将它映射到模型实际看到的最长边 1024 全局图，并同时重写题面分辨率。
3. 阶段二在原图上围绕原 bbox 做最小 512 crop。
4. 用 `原 bbox - crop 左上角` 得到 crop-local bbox；如 crop 被缩小，再按实际 x/y 比例映射并裁剪到 crop 边界。
5. 阶段二只输入 crop，题面中的分辨率和 bbox 均改为 crop-local 坐标。

## 完整结果

| L3 类别 | 正确 / 总数 | Accuracy |
|---|---:|---:|
| Regional counting | 38 / 100 | 38.00% |
| Complex counting | 31 / 100 | 31.00% |
| Overall land-use | 9 / 100 | 9.00% |
| Overall counting | 15 / 60 | 25.00% |
| Object color (OCC) | 590 / 800 | 73.75% |
| Object spatial relationship (OSR) | 107 / 500 | 21.40% |
| Object classification (OCL) | 690 / 800 | 86.25% |
| Counting with changing detection | 22 / 60 | 36.67% |
| Object motion state (OMS) | 46 / 60 | 76.67% |
| Route planning | 42 / 100 | 42.00% |
| Regional land-use | 132 / 200 | 66.00% |
| Anomaly | 64 / 100 | 64.00% |
| Environment | 78 / 100 | 78.00% |
| **Micro** | **1,864 / 3,080** | **60.5195%** |

13 类 accuracy 的算术平均 macro 为 `49.8256%`。Stage 1 为 `1,078/3,080 = 35.00%`；Stage 2 修正 931 条、损害 145 条。

## 完整性与坐标审计

- JSONL 行数 3,080；唯一位置 3,080；位置集合严格覆盖 `0..3079`（正式结果按批次合并，行顺序不作为评分条件）。
- 13 类数量与数据集固定 revision 完全一致。
- Runtime errors、缺失和重复均为 0。
- OCC/OCL/OMS 共 1,660 条全部为 `bbox_source=question`。
- 这 1,660 条全部执行 stage 2，`stage2_prompt_style=reference_crop_local`，`stage2_bbox_coordinate_space=crop_image`。
- 原图 crop 均在原图边界内；stage 2 bbox 均非空且位于 crop 内；题面重写分辨率等于实际输入图尺寸。
- 泄露审计结果保存在 `results/diagnostics/zoomearth-xlrs-lite-ocl28-leakage-audit-clipped.jsonl`。它是反事实诊断，不参与最终 3,080 条评分。
- 17 项单元测试全部通过。
- 模型 11 个文件、数据 77 个文件均通过仓库内 SHA256 清单。

## 运行配置

```text
Model: HappyBug/ZoomEarth-3B@5fea01439638d26a33f5e7c038739a74196264a4
Dataset: initiacms/XLRS-Bench-lite@e540ee2aa745ce9a83784ae76541ddb7f79f03ac
Global longest edge: 1024
Crop minimum size: 512
Crop longest edge: 512
Model dtype: FP16
Accelerate mixed precision: BF16
Batch size: 1
max_new_tokens: 1024
do_sample: true
temperature: 0.01
num_beams: 1
top_p/top_k: None/None
seed: 20260721
```

## 结果 SHA256

以 `artifacts/results-sha256.txt` 为唯一完整清单。正式结果核心摘要为：

```text
c8f30853d3d482974fef543dffd09959423749c284cb6141d7fdadb9e7d85245  results/zoomearth-xlrs-lite-final.jsonl
15d55ff71c6d4c48ccfe5f1e8e61a12eb7af3c048909f238e261969d6fd2f896  results/zoomearth-xlrs-lite-final-metrics.json
```

## 干净发布包冒烟

在不包含权重/数据的干净 `master` worktree 中，按 README 的相对路径接入通过清单校验的公开资产，然后运行 position 1120（OCC）：

- `status=ok`，runtime error 为 0。
- 原图 `7360 x 4912`，阶段一实际输入 `1024 x 683`，阶段二 crop `512 x 512`。
- `bbox_source=question`，`stage2_prompt_style=reference_crop_local`，坐标空间为 `crop_image`。
- 阶段二题面被重写为 `Image resolution: 512 x 512. Bounding box: [236, 228, 277, 285].`，bbox 完全位于 crop 内。

这个冒烟与 3,080 条既有完整结果不是替代关系；它用于证明克隆后的发布文件、README 相对目录和公开资产能重新组成可运行的第二遍管线。
