# Qwen3-Reranker 联合编码与分类头接口

新路线沿用本项目，旧Embedding代码、student_head.py、旧缓存和报告全部保留。
固定train200/dev500直接复用。新的模型、联合输入、特征缓存、分类头独立保存。
本轮不扩大样本、不做LoRA、不打开test；已看过dev500仅诊断，不用它找阈值。

## 整体位置与上下游

原候选句对 → 外围读取并套模型自带联合模板 → 冻结Qwen3-Reranker前向
→ 回答yes/no之前最后位置的1024维隐藏表示 → 本人的PairHead → 本人的训练
→ 外围预测、原生基线对照、指标和模型保存。

这次每一行表示一整对句子；不再将两个单句向量作差/相乘。隐藏表示不是模型输出的yes概率，也不保证每一维有可命名含义。
Reranker的原生输出是完整词表上的下一token分数，官方读取no/yes两个分数作为匹配判断；外围只保存这两列及其对应内部表示，不保存巨大的全词表缓存。
直接接模型的公开score只能得到一个数，无法凭空恢复1024维表示；外围通过主干的last_hidden_state取回答位置。使用左侧padding、保留模板末尾答案前缀，不截断、不额外L2归一化。

输入指令固定为判断两句是否表达相同含义，不沿用默认检索相关性指令。s1为Query，s2为Document，标签不进入提示词。相关性与语义相当不是同一任务，原生判断也需LCQMC诊断。源行顺序固定，不自动交换或扩充训练；联合模型可能对左右顺序敏感，这应单独诊断，不应宣称天然对称。

## 推荐的头及新名词

推荐一个无偏置的Linear(1024,2)，只训练2048个头参数。两行权重从预训练词表输出头的no/yes行复制，行序固定为0=no、1=yes。Qwen包括原词表输出头全部冻结，新的两行参数为独立副本，不能共享引用后更新原模型。

warm start：从已有判断权重开始训练。logits：尚未softmax的两类分数。CrossEntropyLoss：比较logits与整数标签的分类损失；输入logits时不要先softmax。优化器只接收新head.parameters()。

最小示意：一批两对句子产生features float32[2,1024]，标签torch.long[2]，例如[1,0]；头输出float32[2,2]。假设第一行logits为[1,3]，它更倾向yes；这是示意值。正式训练前，新头的输出应与缓存的原生no/yes两列分数近似相等，这是初始化验收，不是训练成绩。

学习收益：沿用已会的训练循环，新增重点是理解预训练输出头与新任务头的关系、独立复制参数、联合表示与单句表示的区别，以及冻结缓存与梯度更新边界。不要求重新学习完整PyTorch训练理论，也不要求先通读所有外围代码。

## 本人的实现范围

文件：student_reranker_head.py。

1. PairHead.__init__(initial_weight)：输入float32 Tensor[2,1024]；创建独立线性头并复制初始权重，不改输入，不引用Qwen可更新参数。可查nn.Linear、torch.no_grad、Tensor.copy_。
2. PairHead.forward(features)：float32 Tensor[B,1024] → float32 Tensor[B,2]，返回logits，不读取标签。
3. train_one_epoch(head,batches,optimizer)：batches逐批提供float32[B,1024]和torch.long[B]；用分类损失更新头，返回按样本数加权的平均loss，类型为Python float。可以从自己MacBERT实现迁移已经理解的步骤，无需另找AI问思路。

外围负责DataLoader、AdamW、固定随机种子、只给train200、外层epoch、模型重载、dev预测和结果保存。提案先固定20个epoch、batch16、学习率0.0001、weight_decay0、seed42；这不是已验证的最佳配置。没有dev早停或dev阈值搜索。若需改设置，应先新建明确配置，而非覆盖旧报告。

验收：初始输出与原生两列logits相等；形状/有限数正确；训练后头参数改变；缓存不变；仅用train更新；保存重载预测一致。真实训练、dev诊断、本人解释、理解验收分开记录。
失败时先看STUDENT_CORE_PENDING或异常最后一行。初始化不等先检查no/yes行序、偏置、权重是否复制；loss错误先检查logits形状和标签dtype。核心错误由本人定位，AI先补解释、再逐级提示，不擅自填写主体。

## 文件与命令

PowerShell工作目录 D:\Code\python-journey\w9~w10-qwen-head：

```powershell
Set-Location 'D:\Code\python-journey\w9~w10-qwen-head'
$py = 'D:\Code\python-journey\.venv-qwen313\Scripts\python.exe'
$run = 'artifacts/reranker/20261127_cpu_f32_v1'
& $py reranker_support.py --stage prepare --download-weights --output-dir $run
& $py -m unittest discover -s 'D:\Code\python-journey\w9~w10-qwen-head' -p 'test_*reranker*.py' -v
& $py reranker_support.py --stage probe --output-dir $run
# 只有测时和预算允许，才执行正式缓存；默认软上限900秒，逐批检查。
& $py reranker_support.py --stage cache --output-dir $run --max-encode-seconds 900
# 本人核心完成后再运行：
& $py reranker_support.py --stage fit --output-dir $run
```

已经存在的prepare/probe/cache不可重复覆盖；先读对应报告，新实验使用新run目录。下载中断可复用Hub下载缓存，不能把未下载文件写成完整模型。cache阶段会再次短探测；保守估时乘1.5超过预算就停止，不擅自开长任务。模型导入和加载另计，编码时间预算为软上限，单批可能跨过边界。

预期输出：PREPARATION_OK（注明权重是否存在）、FROZEN_JOINT_PROBE_OK、FROZEN_JOINT_CACHE_READY；核心未写时fit必须报STUDENT_CORE_PENDING，不能产生训练成功报告。

preparation.json固定提交号、文件哈希、完整输入契约和700行身份；probe.json记录实际冻结/维度/原生投影等价/计时。
正式cache保存pair_features.npy float32[700,1024]、native_logits.npy float32[700,2]、initial_weight.npy float32[2,1024]及cache.json。前200行train、后500行dev；不是把700行都交给训练。
fit结果另存head_run/head.pt、dev_predictions.json、head_report.json，报告同时给出原生头与训练后头的诊断结果。旧Embedding的分数也作为历史基线保留。

## 环境与状态

模型为Qwen/Qwen3-Reranker-0.6B，固定提交e61197ed45024b0ed8a2d74b80b4d909f1255473。
当前外围只支持本地CPU float32，不宣称Colab/GPU已运行。迁移时另建契约，记录dtype、设备、版本和输入模板差异，持久保存结果，不拼接两种契约缓存。
三线共用每周20小时，周末每天3小时，已用未知；机器运行时间不替代本人学习用时。本轮只处理当天，不安排课程作业或数据结构。

## 2026-11-27 实际核验

模型已下载，权重SHA256为27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b。
700对输入准备通过，最长123token；5项准备测试通过，核心未实现时fit确实以STUDENT_CORE_PENDING拒绝执行。
8条train探测真实通过，耗时10.916秒左右；CPU float32，无梯度、权重前后指纹一致，复制两行输出权重的投影与原生两列logits等价。
当前估算700对约955秒，是含首批原生对照前向与冷启动影响的小段保守外推；不是实测全量时间。乘1.5余量后超过默认900秒，所以未执行正式cache。
准确计时和冻结证据见本次artifacts/reranker/20261127_cpu_f32_v1/probe.json。
正式700对缓存未生成、分类头核心未实现、未训练、未做dev评估、本人理解未验收。没有Colab/GPU运行、没有提交或推送。
