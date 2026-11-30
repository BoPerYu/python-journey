# MacBERT-large：首次运行与中断恢复大纲

配套版本：`artifacts/w10/formal_large_candidate_20261126_03/`。使用其中的`MacBERT_large_正式训练.ipynb`和`macbert_large_formal_candidate.zip`，不要混用旧测速包或_01/_02。

目标：使用作者公开的MacBERT-large预训练权重，复现LCQMC微调主要流程并比较评估结果；PyTorch配方差异与单种子口径如实保留。今天先完成第1轮及完整dev评估，总调度从一开始按3轮设定。

## 首次开跑

下面按Notebook中的“代码格”计数，不把文字说明格算进去。

| 顺序 | 操作 | 预期关键结果 |
| --- | --- | --- |
| 准备 | 将配套ipynb上传到Colab，选择GPU运行时 | 有可用GPU；不会用本机CPU代跑 |
| 第1代码格 | 检查GPU并安装指定Transformers版本 | 输出torch版本和GPU名称 |
| 第2代码格 | 上传配套ZIP、核对指纹、挂载自己的Drive | PACKAGE_VALIDATION_OK、CORE_CLIP_OK |
| 第3代码格 | 核实账号实际剩余空间，在DRIVE_ACCOUNT_FREE_GIB填写数字；首次保持自动生成RUN_NAME；下载并准备固定版本large | 首次至少12GiB可用；打印RUN_NAME，立即复制保存 |
| 第4代码格 | 新run先训练2次完整更新，保存退出 | CHECKPOINT_VALID step=2、PAUSED_AT_VALID_CHECKPOINT |
| 第5代码格 | 新进程恢复断点，继续第3次更新，再保存 | GPU_RESUME_OK |
| 第6代码格 | 从同一断点继续第1轮，随后完整dev评估、导出模型 | REQUESTED_EPOCH_COMPLETE；status显示training_epochs=1、evaluation_epochs=1、planned_epochs=3 |
| 第7代码格 | 今天保持TARGET_EPOCH=None | 不启动第2、3轮 |

前3次更新属于这次正式训练的开头，后续不会丢弃或重新从零预热。第1轮共238766条训练样本、3731次完整更新。正常组micro8×8，尾组46条为micro2×23。

预计同类T4上第1轮纯训练约4小时22分；连下载、恢复验收、dev和Drive保存暂按5～7小时预留。该区间未经过完整正式运行测量，资源或存盘较慢时可能更久；以正式前段及首个断点保存的耗时校准。不需要持续盯守，GPU后台运行与本人学习投入分开计时。

## 成功后去哪里看

Google Drive：`MyDrive/macbert_large_formal/<RUN_NAME>/`。

- `epoch_1/model/`：完成第1轮微调后的模型、配置、分词器。
- `epoch_1/metrics.json`、`predictions.csv`：该模型的完整dev8802评估与BOM预测CSV。
- `latest.json`指向的`checkpoint_.../`：最近一次校验通过的完整续训断点，含state.pt和VALID.json。
- `status.json`：已完成训练/评估轮数及选模记录。

模型导出与完整续训断点用途不同。续训使用latest指向的完整断点，不只加载epoch_1/model重新创建空优化器。

## 中断后恢复（已出现GPU_RESUME_OK的正常情况）

1. 用同一_03 Notebook/ZIP，重新选择GPU运行时，执行第1、2代码格，重新挂载Drive。
2. 执行第3代码格之前，将自动生成RUN_NAME的那一整行替换为原来的名字，例如`RUN_NAME = 'large_seed42_原来的时间串'`。不要先运行自动生成新名字的行再期望找到旧断点。重新填写实际剩余空间；已有run续训代码要求至少预留5GiB。
3. 第3格会重新准备代码所需的原始预训练资源；随后恢复函数会用完整断点覆盖模型、Adam、调度及随机状态，这不代表重新开始训练。
4. 跳过第4、5代码格，直接执行第6代码格。它带--resume，会读取原run/latest.json，从最近有效完整断点继续至epoch1结束。
5. 若第1轮已经完成，第6格会提示REQUESTED_EPOCH_ALREADY_COMPLETE，不会重训第1轮。后续第2/3轮用第7格分别设TARGET_EPOCH=2/3，仍使用同一run和原3轮调度；今天保持None。

恢复要求包、数据、配方及记录的软件版本/GPU名称与原run匹配；不一致时当前代码会拒绝静默恢复。遇到该错误先带回日志，不自行绕过检查或改用base。

每500次更新及轮末保存，因此接续点是“最近成功保存的位置”，未保存的更新会重做。例如第1380步中断、latest仍是1000步，就从1000步断点继续执行下一组，不保证从1380步恢复。

若在最初恢复验收阶段就中断、尚未出现GPU_RESUME_OK，先看latest记录：已成功保存step=2时，完成第1～3格并设置原RUN_NAME后执行第5格，恢复到3步，验收成功再执行第6格。没有有效latest，或latest已到3但缺验收文件时，先保留目录与日志核查，不盲目重跑新建run格。

旧128条资源测速未保存训练后权重，不能从它续训；旧base断点不能作为large续训起点。

## 当前证据边界

_03核心CORE_CLIP_OK、组批/尾组、学习率边界、微型新进程恢复、损坏与身份拒绝、固定指标小例及解压包校验已通过。真实large的GPU保存恢复尚待执行第4/5格，正式large训练和dev尚未由返回报告验收，本人理解也不由代码测试自动判定。

三线每周合计最多20小时，周末每天最多3小时，已用时间未知。仅展开当天；课程作业和数据结构由本人安排。若后续有必要的新核心改动，先解释整体位置、上下游、输入输出类型与形状、新名词、最小例子和学习收益，再给接口与验收；不默认本人读懂全部AI外围，不要求另找AI，不代写主体。
