# Qwen Reranker 实验结果（2026-11-28运行，2026-11-30发布）

冻结 Qwen3-Reranker-0.6B，由本人实现独立分类头及核心训练。train200训练20轮；固定、已看过的dev500仅作诊断。原始test未评估。

| 同一dev500上的方案 | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| 原生Reranker，同一语义相当指令，未做本轮适配 | 65.20% | 0.63147 |
| 本人训练的分类头 + 冻结Reranker | **83.40%** | **0.83398** |
| 历史Embedding + 余弦阈值 | 77.20% | 0.77199 |
| 历史Embedding + LR | 75.60% | 0.75534 |

本轮正确417对、错误83对，混淆矩阵按0/1排列为`[[211,67],[16,206]]`（行真实、列预测）。相对同检查点原生头提升18.2个百分点；历史余弦用2000对选择阈值，本轮头用200对训练，监督预算与检查点不同，不作为单一架构因素的严格对照。尚无未使用test、多种子或扩样结论。

## 查看证据

- `head_report.json`：原始训练报告，包含配置、train/dev指标、20轮loss和头文件指纹。
- `training_config.json`、`environment.json`：提取的运行配置及原编码/拟合环境。
- `training_loss.csv`：逐轮平均训练loss。
- `dev_predictions.json`：500对ID、标签、预测及yes概率分数；不含原始句子全文。
- `preparation.json`、`encoding_record.json`：原输入契约、固定版本、行序和冻结指纹。
- `verification.json`：发布包验收，重算500条缓存预测，并对解压后的完整模型做真实句对前向核对。
- `release_manifest.json`：模型包、头、源码及上游模型资源的SHA256。

这些是原产物的副本或明确派生摘要；没有覆盖本地产物，也没有为发布重新训练。指标解释和理解验收仍由本人完成。

## 下载可加载的模型

[Release下载页](https://github.com/BoPerYu/python-journey/releases/tag/qwen-reranker-train200-20261128-v1)

- [完整离线模型包](https://github.com/BoPerYu/python-journey/releases/download/qwen-reranker-train200-20261128-v1/qwen_reranker_lcqmc_full_offline.zip)：冻结官方主干、tokenizer、训练后的头、配置和预测脚本一起提供，约1.21GB。
- [轻量分类头包](https://github.com/BoPerYu/python-journey/releases/download/qwen-reranker-train200-20261128-v1/qwen_reranker_lcqmc_head.zip)：省略冻结主干；已有相同固定版本Qwen时可使用。
- [下载文件SHA256](https://github.com/BoPerYu/python-journey/releases/download/qwen-reranker-train200-20261128-v1/SHA256SUMS.json)。

本次训练模型是“未修改的官方冻结主干 + 独立训练的2048参数分类头”，不是全参数微调模型。两部分缺一不可；只用官方原生输出不能复现适配后成绩。模型包包含上游来源及Apache-2.0许可证。

解压完整包、安装其中`requirements.txt`所列依赖后，在解压目录运行：

```shell
python predict_reranker.py --s1 "怎么修改用户名？" --s2 "如何更改用户名？"
```

CPU float32推理；完整ZIP内的`README.md`说明批量JSONL输入和轻量包的`--base-model`用法。ZIP不包含原始LCQMC数据、缓存或优化器续训状态。
