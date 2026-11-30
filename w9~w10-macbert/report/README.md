# MacBERT-large 在 LCQMC 上的微调报告

更新：2026-11-30。项目横跨W9、W10；目标是使用作者公开的MacBERT-large预训练权重，复现LCQMC微调流程并比较评估结果。

## 结果与完成范围

已完成单种子3轮全量训练、每轮完整dev、dev选模、固定模型的正式test、断点迁移及本地结果核验。论文结果的同口径比较和本人理解验收仍待完成。

| 集合 | 轮次 | 样本数 | Accuracy | Macro-F1 |
| --- | --- | ---: | ---: | ---: |
| dev | 1 | 8802 | 89.3206% | 89.3204% |
| dev | 2 | 8802 | 89.8546% | 89.8324% |
| dev | 3（按dev选中） | 8802 | 90.5135% | 90.5104% |
| **test** | **3** | **12500** | **86.9600%** | **86.8673%** |

Test正确10870条、错误1630条。混淆矩阵 `[[4910,1340],[290,5960]]` 的行是真实类别、列是预测类别，顺序均为0、1。Test记录耗时44.22秒，包含入口校验、加载、推理和保存；不是纯前向计时。Dev与test相差3.5535个百分点，集合不同，不能仅凭该差值判断原因。

## 固定实验配方

- `hfl/chinese-macbert-large`，固定版本 `1cf2677c782975600ce58e2961656b1b29eddbae`；24层、hidden1024、16头。
- 原始train238766、dev8802、test12500；seed42、长度128、FP32、eager、TF32关闭。
- micro8累计8批，有效batch64；每轮尾部46条拆成23个micro2；每轮3731次更新，总11193次更新、716298次样本访问。
- PyTorch AdamW：lr2e-5、betas(0.9,0.999)、eps1e-6、weight_decay0.01，bias及LayerNorm不衰减；梯度范数上限1；warmup1119步后线性衰减，跨轮不重启。
- 每500次更新及轮末保存完整断点。按完整dev Accuracy最高选模，并列取较早轮；test固定batch8、argmax，同分取0，不依据test重新选模或调阈值。
- 实际AutoDL环境：RTX4090、Python3.12.3、PyTorch2.8.0+cu128、Transformers5.22.1、CUDA12.8。

这是一份记录差异的PyTorch实现：AdamW偏差校正与参考TF优化器不同，调度不宣称逐步等价；保留尾组、seed42、每轮dev及选模规则是本次显式选择。原始参考配方见 [historical_recipe.md](training/provenance/historical_recipe.md)，正式方案见 [运行方案](../colab/MacBERT_large_正式运行方案_2026-11-26.md)。单种子结果不冒充原文多次实验统计，不承诺论文数值或导师已认可范围。

## 可审阅证据

| 路径 | 内容 |
| --- | --- |
| [summary.json](summary.json) | 完成状态与结果汇总 |
| [recipe.json](recipe.json) | 实际训练配置 |
| [dev/](dev/) | 每轮完整dev指标 |
| [test/metrics.json](test/metrics.json) | 正式test指标 |
| [test/predictions_by_line.csv](test/predictions_by_line.csv) | 12500条原始行号、标签和预测，保留原行序；不重复发布数据原文 |
| [test/evaluation.json](test/evaluation.json) | 实际模型与数据指纹、环境和耗时 |
| [training/](training/) | 原始status、环境、迁移恢复验收、训练更新日志、断点标记与当时源码清单 |
| [model_manifest.json](model_manifest.json) | 发布模型的四个文件指纹、规模及test源文件指纹 |
| [evidence_manifest.json](evidence_manifest.json) | 发布证据的SHA256清单 |
| [migration.json](migration.json) | 本次目录更名映射与学生核心指纹核对 |

不下载模型也可核对公开证据及重算指标：在仓库根目录执行 `python w9~w10-macbert/report/verify_report.py`，成功标记为 `REPORT_VERIFIED`。如果已下载模型ZIP，可加 `--model-archive 路径` 校验模型包。

原始报告按字节复制，里面的旧Windows路径、AutoDL路径和旧目录名保留当时值，不用于猜测当前路径。`test/TEST_VALID.json` 是原始完整CSV的标记；公开CSV是其行号/标签/预测三列投影，公开文件由本目录 `evidence_manifest.json` 单独校验。完整CSV、三轮模型和约3.9GB可续训断点保留在本地 `artifacts/`。

## 下载训练后模型

[Release页面](https://github.com/BoPerYu/python-journey/releases/tag/macbert-large-lcqmc-seed42-20261130)

- [第3轮模型ZIP](https://github.com/BoPerYu/python-journey/releases/download/macbert-large-lcqmc-seed42-20261130/macbert-large-lcqmc-seed42-epoch3.zip)：约1.30GB，含 `model/` 下的训练后权重、配置和分词器，另含模型清单、来源说明及上游Apache-2.0许可证。
- [下载校验文件](https://github.com/BoPerYu/python-journey/releases/download/macbert-large-lcqmc-seed42-20261130/SHA256SUMS.txt)：同时在本目录保留 [MODEL_SHA256SUMS.txt](MODEL_SHA256SUMS.txt)。

ZIP不含优化器、调度器和随机状态，用于预测和评估。需要继续训练时使用完整 `state.pt`，不能把此推理导出当作完整断点。原始预训练模型来自 [HFL](https://huggingface.co/hfl/chinese-macbert-large)，上游项目为 [MacBERT](https://github.com/ymcui/MacBERT)，本次发布的是其LCQMC微调衍生权重。

## 下载后复核评估

在项目仓库根目录、已有PyTorch环境中操作。原GPU版本为PyTorch2.8.0+cu128；入口也允许CPU或其他可用CUDA环境，硬件/版本不同可能有细微数值差异，CPU可能明显较慢。原始LCQMC `test.txt` 请从自己的数据副本提供，SHA256必须与 `model_manifest.json` 一致。

```powershell
python -m pip install transformers==5.22.1
curl.exe -L https://github.com/BoPerYu/python-journey/releases/download/macbert-large-lcqmc-seed42-20261130/macbert-large-lcqmc-seed42-epoch3.zip -o macbert_model.zip
python -m zipfile -e macbert_model.zip w9~w10-macbert/artifacts/released_model
python w9~w10-macbert/autodl/evaluate_export.py --model-dir w9~w10-macbert/artifacts/released_model/model --test-file "D:/你的数据目录/LCQMC/test.txt" --output-dir w9~w10-macbert/artifacts/review_test_01 --device cpu
```

Linux下载命令将 `curl.exe` 换成 `curl`。GPU环境将最后的 `--device cpu` 换为 `--device cuda`。入口先检查模型和数据指纹，再复用正式dev/test评估函数；不更新参数、不设置新阈值。成功标记为 `RELEASE_MODEL_TEST_COMPLETE`，并生成指标、逐条预测和重载评估记录；已有输出目录不会覆盖。

准备训练包、恢复验收、长训和测试的原始入口在 [autodl/](../autodl/)；完整操作说明见 [AutoDL手册](../autodl/USER_GUIDE.md) 和 [正式test手册](../autodl/FINAL_TEST_GUIDE.md)。本报告整理和目录迁移没有重新训练，也没有重新进行一次完整test推理。

构建训练包时，`autodl/build_bundle.py` 可通过 `--model-dir` 与 `--data-dir` 指定自己的原始预训练权重和LCQMC数据目录，文件指纹检查仍然保留。旧迁移测试所需的轻量源码快照在 [fixtures/](../fixtures/)，不需要下载旧模型权重或原始训练断点。

## 学习分工

本人实现训练核心、解释指标及定位关键错误；AI负责约定的组批、优化器配置、调度、保存恢复、CLI、打包与外围验证。本人理解验收与实际训练/评估完成分别记录。后续布置核心实现前，仍须解释整体位置、上下游、输入输出类型与形状、新名词、最小例子及学习收益，再给文件接口与验收条件。
