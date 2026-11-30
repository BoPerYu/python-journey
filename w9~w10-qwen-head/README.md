# 冻结 Qwen 的句对分类实验

项目跨W9、W10，目录现为 `w9~w10-qwen-head`；此次仅迁移目录和更新操作路径，既有缓存、训练结果及学生核心内容保持不变。

## 当前状态：Reranker 分类头训练与固定 dev500 诊断已完成（2026-11-30汇总）

目标：**尝试基于 Qwen 的 LCQMC 句对分类方案，冻结预训练主干，由本人实现并训练分类头，比较训练前后的效果。** 当前方案使用 Qwen3-Reranker-0.6B 联合处理两句话，仅更新独立的二分类头；train200、20轮训练和固定 dev500 诊断均已真实完成，原始 test 尚未使用。

### 实际结果与结论

**给老师的在线入口**：[实验结果与原始报告](reports/reranker_train200_dev500_20261128/README.md) · [模型Release下载页](https://github.com/BoPerYu/python-journey/releases/tag/qwen-reranker-train200-20261128-v1) · [完整离线模型ZIP（约1.21GB）](https://github.com/BoPerYu/python-journey/releases/download/qwen-reranker-train200-20261128-v1/qwen_reranker_lcqmc_full_offline.zip) · [轻量分类头ZIP](https://github.com/BoPerYu/python-journey/releases/download/qwen-reranker-train200-20261128-v1/qwen_reranker_lcqmc_head.zip)。

`reports/`随代码提交指标、训练配置、环境、loss、500条预测（ID/标签/分数）及指纹。完整离线ZIP包含冻结主干、tokenizer、训练后的头、配置、依赖说明和[独立推理入口](predict_reranker.py)；模型大文件通过Release分发。未公开原始数据全文或将缓存加入Git。模型包解压后的加载、500条缓存预测重算及2对真实输入前向核验记录见[发布核验](reports/reranker_train200_dev500_20261128/verification.json)。

以下均为同一批固定 dev500 的诊断结果，**不是正式 test 成绩**：

| 方案 | 本任务使用的监督数据 | Accuracy | Macro-F1 |
| --- | --- | ---: | ---: |
| Qwen3-Embedding + 余弦阈值（历史基线） | 2000对 train 用于选阈值 | 77.20% | 0.77199 |
| Qwen3-Embedding + LogisticRegression（历史分类头） | 200对 train 用于拟合 | 75.60% | 0.75534 |
| Qwen3-Reranker 原生 no/yes 输出 | 本轮未适配；使用同一语义相当指令 | 65.20% | 0.63147 |
| **Qwen3-Reranker + 本人训练的分类头** | **200对 train，训练20轮** | **83.40%** | **0.83398** |

**本轮结论：在当前固定 dev500 上，对冻结 Reranker 的联合表示训练分类头取得了观察到的提升。** 相对同一 Reranker 的原生输出，Accuracy 提高18.20个百分点，正确数由326增加到417；当前方案比历史余弦基线高6.20个百分点，多答对31对。

Dev共正确417对、错误83对；混淆矩阵为 `[[211,67],[16,206]]`，行是真实类别、列是预测类别，类别顺序为0、1。标签0表示语义不相当，1表示语义相当；假阳性67对、假阴性16对。

训练集Accuracy为91.00%、Macro-F1为0.90450，平均训练loss从首轮0.46947降至末轮0.20339。正式700对联合编码耗时635.29秒，约10分35秒；不含模型加载、探测与指纹检查，分类头拟合耗时未单独记录。

这些结果支持本次小规模方案的阶段性汇报。dev500已经看过，尚无正式test、多种子或扩样结果；不能据此声称稳定泛化提升。历史余弦与当前方案的监督预算不同，检查点与输入结构也不同，结果不能单独归因于“单塔优于分别编码”或“分类头更强”。

| 阶段 | 当前验收状态 |
| --- | --- |
| 模型、联合输入与固定样本准备 | 已完成；固定模型提交、train200与既定dev500 |
| 真实冻结编码 | 已完成700对，缓存float32 `[700,1024]`；主干前后指纹一致、无梯度 |
| 本人核心代码与外围验收 | 已完成；11项针对性检查通过，含合成向量20轮端到端检查 |
| 真实分类头训练 | 已完成；20 epoch、每轮13次更新，共260次头参数更新 |
| 开发集诊断与结果复核 | 已完成500对；保存的头、预测、指标与缓存曾通过19项只读核对 |
| 原始test、重复种子与样本规模验证 | 尚未进行 |
| 本人指标解释、错例分析与理解验收 | 由本人完成；尚未标记全部通过 |

### 已执行的方案与配置

- 模型：`Qwen/Qwen3-Reranker-0.6B`，固定提交 `e61197ed45024b0ed8a2d74b80b4d909f1255473`；本地目录为 `../models/Qwen3-Reranker-0.6B`。
- 输入：同一条序列中包含Query与Document，使用模型自带联合模板；指令固定为判断两句话是否表达相同含义。标签不进入提示词，s1/s2顺序固定，没有自动交换扩充。
- 数据：保留原train20并从既定池补足train200，排除与完整原dev的重复句对；dev沿用已看过的固定500对。最大联合输入123 token，上限512，无截断。
- 表示：取准备回答yes/no之前最后有效位置的1024维隐藏表示；不额外做L2归一化。缓存前200行为train，后500行为dev。
- 分类头：PyTorch `Linear(1024,2,bias=False)`，2048个可训练参数；初始权重从原词表输出头的no/yes两行独立复制，输出列顺序为0=no、1=yes。训练前投影与原生两列logits一致。
- 训练：Qwen主干及原输出头全部冻结；只更新新头。CrossEntropyLoss、AdamW、lr=0.0001、weight_decay=0、batch16、20 epoch、seed42；每轮12个16对满批和1个8对尾批，不丢样本。平均loss按样本数加权。
- 预测：固定argmax规则，不在dev500上找阈值，也不使用dev标签更新参数；原生头与训练后头在同一批dev上作诊断对照。
- 环境：本地CPU、FP32、4线程；Python3.13.14、PyTorch2.15.0+cpu、Transformers5.22.1、NumPy2.5.4。没有将本轮记录为GPU或Colab实验，也没有微调Qwen主干或使用LoRA。

### 本人的具体工作与AI辅助范围

| 文件 / 函数 | 本人已完成的内容 |
| --- | --- |
| [student_reranker_head.py](student_reranker_head.py) / `PairHead.__init__` | 创建独立线性头，在无梯度上下文中复制no/yes初始权重；保留原模型冻结边界 |
| 同文件 / `PairHead.forward` | 将联合表示 `[B,1024]` 转换为原始分类分数 `[B,2]`，不提前softmax |
| 同文件 / `train_one_epoch` | 串起清梯度、前向、交叉熵、反向传播和优化器更新；正确统计不等大小批次的加权平均loss |
| [student_head.py](student_head.py) / `make_pair_features`（历史路线） | 用两个单句向量的逐维绝对差与逐维乘积构造对称句对特征，保持行序及输入不变 |
| 同文件 / `fit_head`（历史路线） | 将训练特征和标签交给sklearn分类器拟合，返回同一个已拟合对象 |

**AI辅助范围**：提供接口说明和学习骨架，准备数据读取与固定清单、模型下载和冻结、模板与特征缓存、DataLoader及优化器配置、外层运行入口、计时/指纹/测试、模型保存重载和指标记录。上述本人核心由本人编写；不将整个工程描述为本人独立实现，也不将库内部优化算法记为本人重写。

本人继续负责指标解释、错例分析和核心错误定位。后续新增本人核心前，仍须先说明整体位置、上下游、输入输出类型与形状、新名词、最小例子及学习收益，再给文件接口与验收条件；代码和实验通过不替代理解验收。

### 当前入口与本地证据

当前Reranker入口为 [reranker_support.py](reranker_support.py)，详细接口与运行说明见 [RERANKER_RUN.md](RERANKER_RUN.md)，核心验收与命令见 [RERANKER_REVIEW_20261128.md](RERANKER_REVIEW_20261128.md)。两份说明中较早日期的“尚未训练”只反映当时状态；当前实际完成情况以本README文首和本次结果报告为准。旧 `pipeline.py` 仅用于20/20，`expanded_pipeline.py` 对应历史Embedding的200/500实验。

以下路径相对于本项目；**`artifacts/`、预训练模型和虚拟环境仍被Git忽略，原始本地产物完整保留；公开报告副本位于`reports/`，可加载模型包位于上述Release**。当前运行目录为 `artifacts/reranker/20261127_cpu_f32_v1/`，日期是目录创建日期，实际编码及拟合完成于2026-11-28。

| 当前运行目录内的文件 | 用途 |
| --- | --- |
| `head_run/head_report.json` | 本轮训练配置、20轮loss、train/dev指标和文件指纹；当前结果的主要依据 |
| `head_run/head.pt` | 训练后的分类头参数；不包含Qwen主干 |
| `head_run/dev_predictions.json` | 500对的pair_id、真实标签、预测及yes概率分数 |
| `pair_features.npy` | 700对联合表示，float32 `[700,1024]` |
| `native_logits.npy`、`initial_weight.npy` | 原生两类分数 `[700,2]` 与训练前权重 `[2,1024]` |
| `cache.json` | 实际编码耗时、环境、行序、冻结证据及缓存指纹；其中feature_shape仍是小探测批形状，完整npy形状以上述实际数组为准 |
| `preparation.json`、`pair_inputs.jsonl` | 固定版本、输入契约及700对联合输入 |

本次模型权重SHA256为 `27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b`；保存的新头SHA256为 `f4ba01e35b2982f33d3ddbc44732719c1604e23f9c38072a7c98529bda2e15cc`。

历史Embedding分类头结果在 `artifacts/w10/expanded/20261126_cpu_f32_v1/head_report.json`；余弦基线在相邻项目 `../w8-d3/artifacts/dev500/metrics.json`。早期 `probe.json`、`session_summary.json` 是准备阶段快照，没有覆盖改写为训练完成。

当前只需运行针对性代码检查时，可在任意PowerShell工作目录使用：

```powershell
& 'D:\Code\python-journey\.venv-qwen313\Scripts\python.exe' -m unittest discover -s 'D:\Code\python-journey\w9~w10-qwen-head' -p 'test_*reranker*.py' -v
```

已有缓存、训练和报告不应重复覆盖。后续优先由本人梳理指标和错例，再确定是否开展扩样或正式test；当前未自动增加训练样本或更换分类头。

## 历史学习记录

以下保留W9小流程与W10初期准备原文，仅反映当时的模型、任务和文件状态。历史“今天”“待填写”“尚未训练”和时间安排不是当前任务；原始文件名也不代表文件现在仍存在。当前Reranker结果、分工与入口以上方汇总为准。

<details>
<summary>展开W9与W10初期的过程说明</summary>

## W10 当前入口

2026-11-24 已将 W10 候选清单准备脚本归回本项目，`student_head.py` 保持本人原实现。W9 train20/dev20小流程已通过；本周第二项交付继续围绕冻结Qwen、训练分类头推进。

`prepare_qwen_candidate.py` 仅负责下一轮候选准备。运行：

```powershell
& 'D:\Code\python-journey\.venv-qwen313\Scripts\python.exe' -B -X utf8 'D:\Code\python-journey\w9~w10-qwen-head\prepare_qwen_candidate.py'
```

预期输出 `QWEN_CANDIDATE_READY`，候选清单位于 `artifacts/w10/candidate/`：train200、原固定dev500、1392条不同句子；80条文本出现在旧缓存中，是否可复用须核查完整编码契约，另有1312条待编码。命令可重复核对，拒绝覆盖不一致的清单。

候选清单已准备，不代表这轮编码或训练完成。旧 `pipeline.py` 严格接受20/20，不能把200/500清单直接交给它。扩大轮的编码及拟合仍需独立外围入口；本人原特征和fit函数继续复用，不新增模型。

原固定dev500已被查看，仅作诊断；原始test不用于定设置。本项目 `artifacts/` 为本地缓存和运行产物，不进入Git。迁移后原33项检查通过，候选准备复跑一致；详细进度见 [W10D2任务卡](D:/Desktop/校/计算机/打卡训练/W10/W10D2_今日任务.md)。

## W9 train20 dev20 小流程记录

**11/20 完成验收**：本人已完成 `student_head.py` 两个核心。33项检查通过（学生固定用例4项、外围29项）；在 `artifacts/verified_20261120_review` 独立拟合，权重、偏置与预测均与原产物一致。原结果未覆盖。以下各节保留任务说明与复跑方法，不表示核心仍为 TODO。本人笔记批注与结果解释的验收状态见 [当日复核记录](D:/Desktop/校/计算机/打卡训练/W9/W9D5_完成检查与笔记反馈_2026-11-20.md)。

## 今天的唯一主要目标

用现有 Qwen 把句子变成固定向量，自己实现“把两个句向量变成一行句对特征”，再用 train 标签拟合逻辑回归分类头。本日只有 20 对 train，以及原 dev500 中的 20 对诊断样本，先把流程接通。

原始 test 不参与。dev20 是已经使用过的固定 dev500 的子集，不是完整 dev 或独立测试集，不凭这个小结果判断方法优劣。

## 1. 昨天与今天的区别

昨天 MacBERT：两句联合编码，分类损失推动主干与分类头更新。

今天 Qwen：两句分别编码，Qwen 参数冻结；句向量先保存到磁盘，之后训练分类头只读取这些向量。

```text
左句 → 固定的 Qwen → 左向量 ┐
                           ├→ 本人构造句对特征 → 分类头 → 匹配预测
右句 → 固定的 Qwen → 右向量 ┘                      ↑
                                             train 标签用于拟合
```

这里的分类头使用已经学过的 sklearn LogisticRegression。`.fit()` 内部负责拟合权重，本人不需要再写 PyTorch 的 backward/step。前向、梯度、优化器这些概念仍然成立，只是这次由库封装执行。分类头训练时不运行 Qwen，因而不会更新 Qwen 参数。

## 2. 本人只填写一个文件的两处

打开 `D:\Code\python-journey\w9~w10-qwen-head\student_head.py`。

### 任务 A：make_pair_features

输入 `left`、`right` 是两个形状相同的二维 NumPy 数组，均为 `[N,D]`。

- N 是句对数。第 i 行的左向量与第 i 行的右向量属于同一对。
- D 是每句向量维度，本地 Qwen 为 1024。
- 输出 `[N,2D]`。每一行前半部分是对应维度的绝对差，后半部分是对应维度的乘积。

这两部分保留了两句在不同维度上的关系，让分类头学习如何组合它们。单独某一维没有预先规定的语义，也不能把乘积的正负直接解释成句意匹配或不匹配。

先看一个缩成两维的教学例子：

| 内容 | 数值 |
| --- | --- |
| 左向量 | `[1, -2]` |
| 右向量 | `[-1, 2]` |
| 逐维绝对差 | `[2, 4]` |
| 逐维乘积 | `[-1, -4]` |
| 横向拼接后的一行特征 | `[2, 4, -1, -4]` |

输入只有一对时是一行，两对时就有两行，不要把它们合并成一行。沿 `axis=1` 接列，会保留句对的行数。可查阅 `np.abs`、数组逐元素乘法、`np.concatenate` 的作用，具体组合由本人实现。

不变量：交换两句，特征保持不变；不修改原始向量；不改变句对行顺序；不使用标签计算特征。

### 任务 B：fit_head

外围已配置好 `classifier`，你拿到的是：

| 对象 | 本次形状或含义 |
| --- | --- |
| `train_features` | `[20,2048]`，20 个句对，每对一行 |
| `train_labels` | `[20]`，与特征逐行对应的标签 |
| `classifier` | 已设置好参数、尚未 fit 的逻辑回归对象 |

本人将这组训练特征和训练标签交给 `.fit(X,y)`，返回同一个分类头。不要把 dev 标签用于拟合。这个步骤承接 W8 的 LR 使用经验，区别是输入特征从 TF-IDF 换成了你构造的 Qwen 句对特征。

## 3. 工程外围已准备什么

- train20 从 W8 原 threshold2000 中取两类各十对。原 threshold2000 仍按原始 clean train、fit_size=20000、threshold_size=2000、seed=42 的完整过程重建，不是重新随意抽样。
- dev20 是原固定 dev500 清单中的前20对，另存 ID 和原始行号，两句与标签核对原文件。
- 清单为 `data/smoke_manifest.json`。原始行号沿用 W8 从1开始，不能与 MacBERT 试验中的零起始 ID 数字直接混用。
- 对两组共80条不同句子统一编码，保存 `[80,1024]` 的 float32 向量缓存。两句都不加 query instruction，与 W8 的编码方式一致。
- CPU float32、最后 token pooling、向量 L2 归一化。编码长度上限设置512，并实际检查没有句子被截断；这是对原 W8 未显式设上限的补充记录。
- 生成缓存时 Qwen 设置为 eval，关闭参数梯度，使用 inference mode；编码前后比较全部参数指纹，并检查没有梯度。
- 修改本人函数后，训练分类头直接复用缓存，不重新运行 Qwen。

外围脚本是 `pipeline.py`；固定小例子的学生验收是 `test_student_head.py`；外围机制检查是 `test_support.py`。

## 4. 顺序与可复制命令

在 PowerShell 中先进入目录：

```powershell
Set-Location -LiteralPath 'D:\Code\python-journey\w9~w10-qwen-head'
```

**第一步：读任务 A 的例子，填写 make_pair_features，然后运行固定用例。**

```powershell
& 'D:\Code\python-journey\.venv-qwen313\Scripts\python.exe' -X utf8 -m unittest -v test_student_head
```

预期末尾是 `Ran 4 tests` 和 `OK`。没填写时会报 NotImplementedError，这是待完成标记，不是环境故障。

**第二步：填写 fit_head，运行整个小流程。**

```powershell
& 'D:\Code\python-journey\.venv-qwen313\Scripts\python.exe' -X utf8 pipeline.py --stage fit
```

预期 `HEAD_SMOKE_OK train=20 dev_diagnostic=20 features=(20, 2048)`。两处函数未填完时会输出 `STUDENT_TODO`，不会训练分类头。

它会保存 `artifacts/head_report.json`、`dev20_predictions.csv` 和 `head.joblib`。同时检查左右交换预测一致、缓存未改变、模型保存后重载预测一致。报告里的指标先由本人解释，不把20对诊断当作方法强弱结论。

**若只想看数据形状和缓存是否准备好：**

```powershell
& 'D:\Code\python-journey\.venv-qwen313\Scripts\python.exe' -X utf8 pipeline.py --stage inspect
```

预期 `CACHE_INSPECT_OK train_left=(20, 1024) dev_left=(20, 1024) train_labels=(20,)`。

**准备与检查工具的命令，仅在需要时使用：**

```powershell
& 'D:\Code\python-journey\.venv-qwen313\Scripts\python.exe' -X utf8 pipeline.py --stage prepare
& 'D:\Code\python-journey\.venv-qwen313\Scripts\python.exe' -X utf8 pipeline.py --stage encode
& 'D:\Code\python-journey\.venv-qwen313\Scripts\python.exe' -X utf8 -m unittest -v test_support
```

prepare 预期 `SAMPLES_READY train=20 dev_diagnostic=20 unique_texts=80`。encode 首次生成缓存后显示 `CACHE_READY`，以后相同设置会复用缓存。最后一条只检查外围工具，不替你实现核心。

## 5. 没通过时本人先看什么

| 现象 | 先检查 |
| --- | --- |
| 输出变成40行，或只有一行 | 拼接方向、是否把两句或不同句对混到行轴 |
| 数字用例不符 | 绝对差和逐维乘积是否各自保留了全部维度、两部分次序是否正确 |
| 交换两句后特征不同 | 是否加入了单独左句/右句特征，或用到了依赖句序的逻辑 |
| 原向量被修改 | 是否使用了原地操作 |
| 分类头尚未拟合 | fit_head 是否真的传入 train_features 与 train_labels 并调用 fit |
| 缓存或数据指纹不符 | 先定位输入或文件变化，不删除清单强行覆盖 |

## 6. 今天的时间安排

Python / NLP 最多约130分钟，包含读讲义、查接口、编码和排错，并计入本周20小时上限：约20分钟理解这条数据流，约40分钟实现与测试特征，约25分钟接通分类头，约20分钟检查实际产物，约25分钟作为返工缓冲。不要求用满，也不因此挤占 C++、力扣或周末休息。

今日完成标准是：本人两处核心能运行，能说明哪些参数被训练、哪些保持固定，能从预测文件中找到一条句对及其标签和预测。先不扩到200/2000对，不新增注意力理论。

API 依据：[逻辑回归 fit](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)、[SentenceTransformer 编码](https://sbert.net/docs/package_reference/sentence_transformer/model.html)。

## 7. 11/20 已实测的准备结果

`prepare` 与 `encode`、`inspect` 均已实际运行通过。共80条不同文本，缓存 `[80,1024]`，最长24个 token，无截断；Qwen 加载2.792秒、编码19.377秒（不含导入及额外校验等开销）。全部参数关闭梯度，编码前后参数指纹一致。

本人完成后，`fit` 已实际通过；原拟合调用约0.0666秒，独立复核约0.0194秒，二者均不含编码、文件校验等完整流程开销。分类头系数、偏置与20条预测完全相同，保存后重载与交换句序预测一致。

外围冻结记录已补强：指纹缺失、非64位十六进制或前后不同均拒绝。完整 `test_support test_student_head` 共33项通过。缓存读取继续核对 torch、NumPy、Sentence Transformers 版本及冻结记录；复核记录另保存当前依赖版本，未倒填原缓存的历史环境。

</details>
