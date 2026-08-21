# TBV 650+530 人工答案判读审计

本目录保存 TBV 650 与 530 共 1180 条输出的逐条答案判读、完整模型输出、可重跑脚本和 XLRS-Lite 全量加权指标。

## 加权结果

按每个 XLRS-Lite 类别的全量样本数加权：

```text
类别人工判据准确率 = 该类别人工判读正确数 / 该类别已审阅样本数
类别等效正确数 = 类别人工判据准确率 * XLRS-Lite 该类别总样本数
总等效准确率 = sum(类别等效正确数) / XLRS-Lite 总样本数
```

### 各类别人工判据准确率

| 类别 | 人工判读正确 / 已审阅 | 人工判据准确率 | XLRS-Lite 全量样本数 | 加权等效正确数 |
|---|---:|---:|---:|---:|
| Complex reasoning / Anomaly Detection and Interpretation | 74 / 100 | 74.0000% | 100 | 74.0 |
| Complex reasoning / Environmental condition reasoning | 81 / 100 | 81.0000% | 100 | 81.0 |
| Complex reasoning / Route planning | 57 / 100 | 57.0000% | 100 | 57.0 |
| Counting / Counting with changing detection | 28 / 60 | 46.6667% | 60 | 28.0 |
| Counting / Counting with complex reasoning | 51 / 100 | 51.0000% | 100 | 51.0 |
| Counting / Overall counting | 10 / 60 | 16.6667% | 60 | 10.0 |
| Counting / Regional counting | 42 / 100 | 42.0000% | 100 | 42.0 |
| Land use classification / Overall Land use classification | 43 / 100 | 43.0000% | 100 | 43.0 |
| Land use classification / Regional Land use classification | 74 / 100 | 74.0000% | 200 | 148.0 |
| Object properties / Object classification | 40 / 100 | 40.0000% | 800 | 320.0 |
| Object properties / Object color | 42 / 100 | 42.0000% | 800 | 336.0 |
| Object properties / Object motion state | 40 / 60 | 66.6667% | 60 | 40.0 |
| Object spatial relationship / Object spatial relationship | 22 / 100 | 22.0000% | 500 | 110.0 |

### 等效总准确率算式

13 个类别分别按其 XLRS-Lite 全量样本数展开后：

```text
总等效准确率
= [(74/100)*100 + (81/100)*100 + (57/100)*100
   + (28/60)*60 + (51/100)*100 + (10/60)*60 + (42/100)*100
   + (43/100)*100 + (74/100)*200
   + (40/100)*800 + (42/100)*800 + (40/60)*60
   + (22/100)*500] / 3080
= (74 + 81 + 57 + 28 + 51 + 10 + 42 + 43 + 148
   + 320 + 336 + 40 + 110) / 3080
= 1340.0 / 3080
= 43.5064935% 约 43.5065%
```

结果：

- 已审阅：1180 条
- 人工判读正确：604/1180，51.1864%
- XLRS-Lite 加权等效正确：1340.0/3080
- XLRS-Lite 加权总准确率：**43.5065%**

## 文件

- `build_tbv_manual_judgment.py`：重建逐条判读结果和 metrics 的管线脚本
- `tbv650_530_manual_judgment.jsonl`：1180 条逐条结果，保留完整 `pred_output`
- `tbv650_530_weighted_metrics.json`：类别统计和 3080 加权总分
- `tbv650_530_manual_judgment.manifest.json`：源 blob、SHA、行数和产物校验信息

逐条结果中的 `correct_answer` 是 XLRS-Lite 基准答案，`human_judged_answer` 是从该条 TBV `pred_ans` 最终输出中读出的答案，`human_judged_exactly_correct` 是两者的严格集合匹配结果。
