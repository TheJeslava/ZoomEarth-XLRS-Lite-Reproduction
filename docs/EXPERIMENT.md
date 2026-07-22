# 第一遍实验记录

本文件概括 `former` 分支的权威实验状态。第一遍在 2026-07-20 完成全部 3,080 条，运行错误、缺失位置和重复位置均为 0。

## 结果

| 指标 | 数值 |
|---|---:|
| Micro | 747 / 3,080 = 24.2532% |
| Macro（13 类等权） | 28.2917% |
| Stage 1 micro | 1,012 / 3,080 = 32.8571% |
| Stage 2 修正 / 损害 | 97 / 362 |
| 多图样本 | 60 |
| Runtime errors | 0 |

第一遍后来被确认存在两个适配问题：通用 `word/phrase` 指令和 XLRS 字母输出约束冲突；OCC/OCL/OMS 题面提供的原图坐标未被正确区分为原图坐标。这个分支的目的，是完整、可审计地保留第一遍实际代码和实际结果，而不是把它包装成有效的最终分数。

第一遍运行时未显式传入 seed。记录中的进程种子为：

```text
torch.initial_seed = 1840929767049794595
torch.cuda.initial_seed = 2881908851739980
```

由于 CUDA 生成和 `do_sample=True` 的执行环境依赖，重新推理的逐 token 输出不能跨 GPU/驱动承诺位级一致。仓库内固定 JSONL、metrics 和 SHA256 才是该次已完成运行的原样证据。

## 结果 SHA256

```text
ba887802e1b495442739acc06bbe084ec18e25957588b28c1810012cf5c492a5  results/zoomearth-xlrs-lite.jsonl
f42efae49b915a5631a4895bcf960fa77d8f513a82326f61c86502dc5a27b6a3  results/zoomearth-xlrs-lite-metrics.json
ba522c8a22bedcd5c26c7056b8bdc578f063a285fb9807a46acd718f138ae11a  src/eval/infer_xlrs_lite.py
```

## 干净发布包冒烟

在不包含权重/数据的干净 `former` worktree 中，按 README 的相对路径接入通过清单校验的公开资产，并运行 position 0：

- `status=ok`，runtime error 为 0。
- 原图 `4096 x 4096`，阶段一实际输入 `1024 x 1024`。
- 该样本没有模型 bbox，因此按第一遍原始回退逻辑不执行阶段二。

这个冒烟用于证明克隆后的发布文件、README 相对目录和公开资产能重新组成可运行的第一遍管线；固定 JSONL 仍是第一遍完整运行的权威结果。
