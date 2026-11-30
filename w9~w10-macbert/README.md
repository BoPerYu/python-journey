# MacBERT 句对分类学习实验

**审阅入口：[正式实验报告与逐条结果](report/README.md) · [训练后模型下载（Release）](https://github.com/BoPerYu/python-journey/releases/tag/macbert-large-lcqmc-seed42-20261130)**

目录已按W9至W10更名为 `w9~w10-macbert`；原始训练报告保留当时目录名，详见 `report/migration.json`。

## 当前状态：三轮正式训练及完整 test 评估已完成（2026-11-30）

目标：**使用作者公开的 MacBERT-large 预训练权重，复现其在 LCQMC 上的微调流程，并比较评估结果。** 当前已经完成单种子微调、每轮完整 dev 评估、选模和最终 test；与作者结果的同口径对照及优化配方差异汇总仍待完成。

| 阶段 | 当前验收状态 |
| --- | --- |
| 正式训练入口、组批与训练包准备 | 已完成 |
| 保存后退出、新进程恢复验收 | 已完成；AutoDL 从原 Colab 第500步完整断点迁移，验证恢复状态后继续训练 |
| 真实训练 | 已完成原始 train 238766 条 × 3 epoch，共11193次更新、累计716298次样本访问 |
| 开发集评估与选模 | 每轮完整 dev 8802 条；按 dev Accuracy 最高、并列取较早轮，选中 epoch 3 |
| 正式测试集评估 | 已完成原始 test 12500 条；固定所选模型和 argmax 规则，无参数更新 |
| 本地备份及结果核验 | 已下载模型、完整断点和 test 结果；文件指纹及12500条预测重算通过 |
| 论文结果与实现差异的正式对照 | 待完成 |
| 本人理解验收 | 尚未标记完成；代码检查、训练和评估通过不代替理解验收 |

### 实际结果

| 集合 | 模型轮次 | 样本数 | Accuracy | Macro-F1 |
| --- | --- | ---: | ---: | ---: |
| dev | epoch 1 | 8802 | 89.3206% | 89.3204% |
| dev | epoch 2 | 8802 | 89.8546% | 89.8324% |
| dev | epoch 3（按dev选中） | 8802 | 90.5135% | 90.5104% |
| **test** | **epoch 3** | **12500** | **86.9600%** | **86.8673%** |

Test 正确10870条、错误1630条；混淆矩阵为 `[[4910,1340],[290,5960]]`，行是真实类别、列是预测类别，类别顺序均为0、1。Test Accuracy 比所选模型的 dev 低3.5535个百分点；两个集合不同，不能仅凭这个差值断言原因。测试记录总耗时44.22秒，包含入口校验、加载、预测及结果保存，不是纯前向耗时。

### 已执行的正式配置

- 模型：`hfl/chinese-macbert-large`，固定预训练版本 `1cf2677c782975600ce58e2961656b1b29eddbae`；24层、hidden_size 1024、16个注意力头。旧base训练结果及检查点单独保留为历史。
- 数据：原始train238766、dev8802、test12500；seed42、长度128、FP32、eager attention、TF32关闭。
- 组批：micro8累计8批，有效batch64；每轮尾组46条拆为23个micro2，保留全部样本；每轮3731次更新、总11193次。
- 优化：PyTorch AdamW，lr2e-5，betas(0.9,0.999)，eps1e-6，weight_decay0.01（bias和LayerNorm参数不衰减），梯度范数上限1.0；预热1119步后线性衰减，跨轮恢复不重启调度。
- 保存：每500次完整更新及轮末保存完整断点；保留各轮推理模型，按dev Accuracy选模。测试使用batch8、argmax，同分取类别0，不依据test调整阈值或重新选轮次。
- 实际AutoDL环境：RTX4090单卡；Python3.12.3、PyTorch2.8.0+cu128、Transformers5.22.1、CUDA12.8。Colab至AutoDL的迁移已记录，不声称跨硬件后续训练轨迹逐位相同。

本次是有明确差异记录的PyTorch微调实现：AdamW偏差校正与参考TF优化器不同，调度不声明逐步等价；seed42、保留尾组、每轮评估及选模规则为本次显式选择。仅运行一个种子，不冒充作者多次重复的max/mean，也不承诺论文数值或导师已认可复现范围。

### 当前入口与本地证据

当前正式训练及恢复入口为 `autodl/runner.py`，后台启动脚本为 `autodl/train_background.sh`；最终test入口为 `autodl/evaluate_test.py`，操作手册为 `autodl/FINAL_TEST_GUIDE.md`。旧 `experiment.py`、`prepare_model.py`、`run_formal_train.py` 的base入口仅用于历史实验。

以下路径相对于本项目目录；`artifacts/` 被Git忽略，完整断点、数据和完整原文预测保留本地；公开结果副本与逐条标签/预测位于 `report/`，选中模型通过Release下载：

- 三轮训练、dev及恢复验收：`artifacts/w10/autodl_results_20261129_01/large_seed42_20261127_102047_autodl/` 中的 `status.json`、`resume_acceptance.json`、各轮导出和最新完整断点。
- 选中模型：上述目录的 `epoch_3/model/`；`model.safetensors` SHA256为 `d5acf4ce0ab99a6590e4511cb65aec72960a955d5e710ef32c212a2b102472f1`。
- 正式test：`artifacts/w10/result/` 中的 `metrics.json`、`predictions.csv`、`evaluation.json` 和 `TEST_VALID.json`。
- Test原始文件SHA256：`8969f9c16050f40df9da6f591443a47bc14c17a504a354ee4cc4ab5b9aa303d9`。已对结果文件和模型/数据指纹核验，并按原始行序核对12500条预测、独立重算指标。

本人实现训练核心、解释指标并定位关键错误；AI负责约定的组批、保存恢复、运行入口、文档和外围验证。后续如需本人新增核心，仍须先解释整体位置、上下游、输入输出类型与形状、新名词及最小例子，再给接口和验收条件。

## 历史学习记录

以下保留11月早期的短测、方案准备和base学习说明，仅反映各自日期的状态。当前正式训练结果以上方2026-11-30汇总为准；历史命令不作为本次large正式入口。

<details>
<summary>展开2026-11-19至11-26历史记录</summary>

## 2026-11-26：GPU三档短测与正式方案固定

**micro2/4/8均已由本人在Colab实跑并返回，三档核对通过。** 相同记录环境Tesla T4/FP32/长度128/有效batch64，计时64条分别4.7555/4.5004/4.2057秒；reserved峰值5.4824/5.9883/7.0898GiB。各档同128条、2次完整更新，源码/样本/设备/梯度及调用次数检查通过。仅各1次计时，选8作为当前运行档位，不宣称统计最优。

**下一步固定：large、micro8累计8批、原始train238766、总3epoch、seed42、每轮完整dev8802；先完成epoch1并保存，再从完整断点续训。** 尾部46条分23个micro2，保留全部数据与现有等大小累积核心；每轮3731次更新，总11193次。正式PyTorch优化配方、梯度裁剪、保存/恢复验收要求及其与原文的差异见 [正式运行方案](colab/MacBERT_large_正式运行方案_2026-11-26.md)。

派生核对记录为 `artifacts/w10/colab_review_20261126_micro2_micro4_micro8/review.json`，只读核对脚本为 [review_gpu_results.py](colab/review_gpu_results.py)。未修改原始GPU报告或学生核心，未新启动训练。**此处是11/26的128条测速ZIP记录，不包含后续正式训练成果；正式训练与恢复验收的最新状态见文首。** 不再重复CPU试验或继续扩批次搜索。

### 以下为迁移准备及首轮结果历史

下方“尚未实跑”“建议比较”等描述仅反映当时状态；当前进度以文首2026-11-30汇总为准。

**当前micro4/8材料已准备**：[通用对照笔记本](colab/MacBERT_large_GPU_批次对照.ipynb) 支持两个新ZIP及原micro2包；micro4/8包位于 `artifacts/w10/colab_microbatch_20261126_01/`，见 [操作与续训说明](colab/GPU_4与8批次操作及续训说明_2026-11-26.md)。第一次换新版Notebook，之后同一Notebook第2格换ZIP，再跑第3/4格。两档仍保持原128条、1次预热+1次计时，实际分包分别4对累计16批、8对累计8批，有效batch均64。GPU实测尚未进行；本地包/分组/源码检查通过。学生核心和原2包未改。正式断点续训仍未实现，不把短测包当成全量入口。

**2026-11-26 首轮GPU结果已返回并核对**：来源 `colab/20261126_170611_3c525f/gpu_report.json`，状态GPU_PROBE_OK。Tesla T4实际完成128条、64个microbatch、2次参数更新；计时64条4.7555秒，约13.46对/秒，相对本地组合约28.53倍。PyTorch张量显存峰值5.39GiB、预留峰值5.48GiB，总可见显存14.56GiB。当前单次速度粗估3轮纯训练14.78小时，不含评估/断点等开销；不能假定一次免费会话足够。首轮核对见 `artifacts/w10/colab_review_20261126_170611_3c525f/review.json`。

当前下一步建议为有限的GPU micro2/4/8吞吐比较，保持有效batch64；每档预热后计时3次取中位数，再锁定配置。现有colab_probe.py固定micro2，重复运行不会变成新档位；此轮仅分析，没有改写核心或启动新云端实验。旧迁移准备说明如下，是否已实跑以本段及报告为准。

第一次使用Colab请先看 [逐格操作手册](colab/Colab_首次使用操作手册_2026-11-26.md)：包含文件选择、GPU设置、四个代码格、Drive结果位置及失败处理。

本地CPU两档比较已结束，本人选择将MacBERT正式训练优先迁至Colab GPU。已准备 [GPU短测笔记本](colab/MacBERT_large_GPU_短测.ipynb) 和 [迁移说明](colab/README.md)，配套ZIP在 `artifacts/w10/colab_migration_20261126_01/macbert_colab_migration_20261126.zip`。上传包在发出时仅通过本地校验；现在首轮GPU已实跑并通过，见上方记录。

先复用原128条、micro2、有效batch64和FP32，验证实际CUDA设备、时间和显存；报告保存Drive。包中含train/dev供后续使用，不含test或本地模型。当前笔记本不自动启动全量，正式入口的优化配方、断点恢复仍需准备和验证。

## 2026-11-25 至 11/26：MacBERT-large 本地短测历史

**2026-11-26 更新**：本人新增的 `train_one_update` 已通过6种等大小分包的数值检查，并由 `benchmark_accumulation.py` 完成microbatch2/4、有效batch64的两档large CPU实测。64条计时分别为135.65秒和135.23秒，峰值工作集5.86GiB和6.44GiB。本轮速度近似持平，暂保留microbatch2。当前记录见 [W10D4任务卡](D:/Desktop/校/计算机/打卡训练/W10/W10D4_今日任务.md)，完整结果为 `artifacts/w10/accumulation_20261126_01/comparison.json`。本轮支持非空、等大小、完整64组，不代表不等大小尾批已处理。

当前模型目录为 `D:\Code\chinese-macbert-large`，已核验官方固定版本的权重及配置，并实际加载24层、1024维、16头模型。11/25单步短测入口为 `probe_large.py`；它调用本人已有的 `student_step.train_one_step`，通过 `lcqmc_data.iter_train_rows` 读取原始train。11/26累积训练的当前入口为上方benchmark_accumulation.py。

large短测已完成：batch2、固定长度128、4次真实更新，原始8条样本，观察器检查通过。峰值工作集约5.53GiB、提交内存峰值约9.22GiB，计时预热后吞吐量约0.29对/秒。它是资源短测，不是论文batch64正式训练。完整说明见 [large短测说明](docs/large_短测说明_2026-11-25.md)，结果见 `artifacts/w10/large_probe_20261125_01/`。

batch64、学习率与epoch是需显式配置的实验超参数，不是模型自带设置。原train_one_step每次清梯度并step；本人新增的train_one_update已实现等大小完整组的梯度累积。11/25的单步短测保留为历史入口，11/26当前累积检查使用accumulation_checks.py及benchmark_accumulation.py；全量large尚未启动，正式配方及尾组仍需处理。

下方base命令为历史记录，`prepare_model.py`、`experiment.py`和旧`run_formal_train.py`仍有原base配置，不能当成当前large入口。

## W10 base 历史记录

2026-11-25 已沿用本人单句对循环完成正式训练，256条、256次更新，检查点位于 `artifacts/w10/formal_20261125_single_01/checkpoint/`。训练循环耗时约135.63秒。下方命令为本次运行入口，完整dev评估与重载核对继续作为下一段。

2026-11-24 已将分散在学校 `DSH_tools` 中的 W10 代码和实验文件归回本项目。继续沿用当前目录名；源码按功能维护，运行记录放在 `artifacts/w10/`。

当前沿用本人已经完成的单句对更新循环。固定样本为train256/dev200，正式训练显式选择每批1对、seed42、max_length128、AdamW学习率2e-5、1epoch，预期256次更新。源锁定配置中的batch2作为原设置留档，实际执行配置会在日志及config_used.json中记录批大小变化。

| 文件或目录 | 用途 |
| --- | --- |
| `student_step.py` | 本人已完成的单步训练 |
| `student_epoch.py` | 本人已完成并通过单对微小检查的整轮循环 |
| `check_epoch.py --batch-size 1` | 三个单对batch，检查三次真实更新 |
| `run_formal_train.py --batch-size 1` | 按单句对方式检查和正式运行 |
| `artifacts/w10/preparation/` | 固定manifest及源配置 |
| `artifacts/w10/timing_01/`、`timing_02/` | 原短测失败记录及通过记录 |
| `artifacts/w10/provenance/` | 迁移前锁定配置 |
| `artifacts/w10/formal_20261125_single_01/` | 当前单对训练输出目录 |

单对检查已通过，正式入口的检查模式会依据执行批大小选择同口径的微小测试。

```powershell
& 'D:\Code\python-journey\.venv-qwen313\Scripts\python.exe' -B -X utf8 'D:\Code\python-journey\w9~w10-macbert\run_formal_train.py' --stage check --batch-size 1
```

预期`EPOCH_LOOP_OK batches=3 samples=3 sizes=[1,1,1] updates=3`和`FORMAL_READY train=256 dev=200 batch=1 updates=256`。

```powershell
& 'D:\Code\python-journey\.venv-qwen313\Scripts\python.exe' -B -X utf8 'D:\Code\python-journey\w9~w10-macbert\run_formal_train.py' --stage train --batch-size 1 --output-dir 'D:\Code\python-journey\w9~w10-macbert\artifacts\w10\formal_20261125_single_01'
```

成功输出`FORMAL_TRAIN_SAVED samples=256 updates=256`，模型、tokenizer和日志写入该目录。执行日志保留源锁定配置的SHA256及执行参数差异。原短测使用batch2，单对正式轮的耗时按实际日志记录。

运行器保留每批2对的入口。若以后选择该设置，可传`--batch-size 2`，并由本人在对应时点完善核心对多种批大小的支持。当前学习流程按每批1对继续。

2026-11-25 批大小执行参数的外围回归10项通过。详细步骤见 [W10D3任务卡](D:/Desktop/校/计算机/打卡训练/W10/W10D3_今日任务.md)。

## W9 单步验证记录

**11/20 复核**：本人核心已完成，22项外围检查通过；当前源码在 `artifacts/verified_20261120_review/training_check.json` 再次完成一次真实更新，前向、反向、step 各1次。下文填写说明保留为原任务参考；本次复核没有改写本人核心。完整笔记批注见 [当日复核记录](D:/Desktop/校/计算机/打卡训练/W9/W9D5_完成检查与笔记反馈_2026-11-20.md)。

本实验先检验数据、预训练主干、分类头、损失和优化器能否接通。用户填写一个函数，外围工具记录每一步的证据。用的是现成 MacBERT，不需要重写 Transformer。

## 1. 当前要打开哪个文件

打开 `D:\Code\python-journey\w9~w10-macbert\student_step.py`，填写唯一的 `train_one_step` 函数。文件中有完整的输入、输出、边界、API 查阅提示和执行顺序。

其余文件暂时只在需要时看：

| 文件                        | 谁负责、做什么                                       |
| --------------------------- | ---------------------------------------------------- |
| `student_step.py`           | 本人串起前向、反向、一次更新                         |
| `experiment.py`             | AI 补齐数据读取、模型加载、观测、计时、结果保存      |
| `test_support.py`           | AI 验证外围会拒绝坏数据、缺失梯度和没有发生的更新    |
| `prepare_model.py`          | 固定官方版本，下载本实验需要的模型文件               |
| `data/sample_manifest.json` | 固定 4 对 train 样本，两类各两对，保存来源行号与指纹 |
| `artifacts/`                | 本地运行结果，不进入 Git                             |

## 2. 先分清三个名字

- **Python** 是你编写本实验的语言。
- **PyTorch**（代码中导入名为 `torch`）是计算张量、记录梯度关系、自动求梯度和更新参数的工具库。
- **Transformers** 是提供现成 MacBERT/BERT 结构、Tokenizer 和权重加载功能的库；本实验使用它的 PyTorch 模型。

你原来的 Python 函数、字典、变量和调用知识照常使用。先学本函数用到的 API，不要求先完成 PyTorch 全套课程。

可以把张量暂时理解成“带形状和数值类型的多维数组”。与普通 Python 列表相比，它还能参与库支持的高效运算和梯度计算。

## 3. 资源与本地加载

用户的 `D:\Code\BERT\config.json` 是 **24 层、1024 维**的 large 规格，原样保留。本实验改用独立目录：

```text
D:\Code\python-journey\models\chinese-macbert-base
```

官方来源为 `hfl/chinese-macbert-base`，固定版本：

```text
a986e004d2a7f2a1c2f5a3edef4e20604a974ed1
```

只需要配置、Tokenizer 文件和一份 PyTorch 权重，不需要同时下载 TensorFlow、Flax 的权重。`download_manifest.json` 保存文件大小、SHA-256 和来源。实验加载时只读本地，不自动联网，也不执行远程项目代码。

“浏览器下载”和“Python 下载”都是把文件保存到电脑。代码中写模型名称可以触发下载；代码中写本地目录则可以直接加载已经准备好的文件。本实验采用后者。

预训练权重尚未训练 LCQMC 二分类头。首次加载时，提示新分类头（有时包括 pooler）需要初始化是正常现象。编码器主干缺失权重会被外围拒绝。

## 4. 一批数据的含义

首轮使用清单中的前两对，batch size 为 2，最大序列长度为 64。4 对训练样本不代表正式训练规模。固定选两类各两条仅为检查流程，不能凭这点数据评价模型好坏。

| 字段             | 形状    | 含义                                    |
| ---------------- | ------- | --------------------------------------- |
| `input_ids`      | `[B,L]` | 词表中的整数编号                        |
| `attention_mask` | `[B,L]` | 哪些位置是真实输入，哪些为补齐          |
| `token_type_ids` | `[B,L]` | 哪些位置属于句段 A 或 B                 |
| `labels`         | `[B]`   | 每个句对的 0/1 标签，与句段编号含义不同 |

这里 `B=2`，`L` 是本批补齐后的 token 数，并不一定等于上限 64。各输入均为 CPU 上的 `torch.long` 张量。

`batch` 是保存上述字段的字典。`model(**batch)` 中的 `**` 表示按字典中的键名展开成关键字参数。它相当于把对应的输入分别交给模型，实际字段由外围已经准备好。

模型返回的 `outputs` 里：

- `outputs.logits` 是 `[B,2]`，每个句对有两个类别的原始分数。
- `outputs.loss` 是一个标量张量，由分数与 `labels` 计算得到，仍保留求梯度所需的计算关系。

库已经把分类头和分类损失接好，不需要本人再手动 softmax 或手写交叉熵。

## 5. 本人填写的职责与边界

函数签名是 `train_one_step(model, batch, optimizer, observe)`。`model`、`batch`、`optimizer` 都已准备好，`observe` 是外围递给你的观察工具。

本人根据函数内部注释串起数据流，调用三次 `observe`，分别标明前向完成、反向完成、更新完成。最后返回同一次前向的 `outputs`。预计是十行左右的核心连接代码，行数不是验收要求。

先对照这些用途思考再填写：

| API                                     | 改变什么                           |
| --------------------------------------- | ---------------------------------- |
| `model.train()`                         | 切换训练模式，本身不执行前向或更新 |
| `optimizer.zero_grad(set_to_none=True)` | 清理旧梯度                         |
| `model(**batch)`                        | 计算本次分数与损失                 |
| 张量的 `backward()`                     | 计算梯度                           |
| `optimizer.step()`                      | 用梯度执行参数更新                 |

不变量：一次前向、一次反向、一次更新；样本和标签不改动；主干与头都参与；不能把 loss 转成普通数字后再反向；不能用 `detach()` 切断训练关系；不要把整个训练函数包进 `no_grad()`。

`observe` 只观测和检查，不会替你运行反向传播或更新。AI 没有提供隐藏的参考训练实现。

## 6. 可直接复制的 PowerShell 命令

以下命令可从任何目录执行；只有外围测试要求先进入项目目录。

**准备样本**（已完成后重复运行会核对一致性）：

```powershell
& 'D:\Code\python-journey\.venv-qwen313\Scripts\python.exe' -X utf8 'D:\Code\python-journey\w9~w10-macbert\experiment.py' --stage prepare
```

预期关键输出：`SAMPLES_READY count=4 labels=2+2`。

**预检模型与前向**（这一步不训练）：

```powershell
& 'D:\Code\python-journey\.venv-qwen313\Scripts\python.exe' -X utf8 'D:\Code\python-journey\w9~w10-macbert\experiment.py' --stage preflight
```

预期关键输出：`PREFLIGHT_OK`、`no_parameter_update=True`，并生成 `artifacts\preflight.json`。不应出现 `UPDATE_VERIFIED`。

**本人填写后，执行一次真实更新**：

```powershell
& 'D:\Code\python-journey\.venv-qwen313\Scripts\python.exe' -X utf8 'D:\Code\python-journey\w9~w10-macbert\experiment.py' --stage train
```

未填写时预期输出 `STUDENT_TODO`，退出码为 2，并且不会开始加载训练模型。填写正确后预期输出 `UPDATE_OK step=1` 与 `UPDATE_VERIFIED`，生成 `artifacts\training_check.json`。这才是训练更新已验通的证据。

**一次更新通过后再测时**（首步热身，后五步统计中位数）：

```powershell
& 'D:\Code\python-journey\.venv-qwen313\Scripts\python.exe' -X utf8 'D:\Code\python-journey\w9~w10-macbert\experiment.py' --stage train --steps 6
```

此命令会继续在同一个小 batch 上更新六次，不能据此评价泛化效果。统计结果在 `median_seconds_excluding_first`。下载、导入、模型加载时间不混入训练步。该测时只对应当前 batch 和长度，不能直接当作论文配置耗时。

**检查外围工具**：

```powershell
Set-Location -LiteralPath 'D:\Code\python-journey\w9~w10-macbert'
& 'D:\Code\python-journey\.venv-qwen313\Scripts\python.exe' -X utf8 -m unittest -v test_support
```

测试文件就在本目录的 `test_support.py`，预期末尾为 `OK`。测试使用微小线性层与异常观测信号，不调用学生训练函数，也不是一次 MacBERT 真实训练。2026-11-19 已通过 19 项外围检查。

## 7. 不通过时先检查哪里

| 现象              | 本人先检查的位置                                         |
| ----------------- | -------------------------------------------------------- |
| `STUDENT_TODO`    | 是否填写并删除了函数末尾的 `raise NotImplementedError`   |
| 观测顺序错误      | 三次 observe 的阶段名和所在步骤                          |
| loss 没有梯度关系 | 是否 detach、取成 `.item()`，或错误关闭梯度              |
| 缺少梯度          | 是否执行了反向；是否冻结了主干                           |
| 更新前参数已变化  | 是否在指定边界之前执行了更新或直接修改参数               |
| 更新后参数未变化  | 是否执行优化器更新；先看失败日志指出的是哪组参数         |
| logits 形状不符   | 是否保留二分类模型和原始 batch，是否返回了同一次 outputs |

训练失败时，已捕获的观测写入 `artifacts\training_failure.json`。外围可告诉你在哪个环节失败，关键原因先由本人尝试解释和定位。

## 8. 今天到哪里结束

今天只完成一个训练函数，并解释它如何使用输入、标签、loss、梯度和优化器。先跑一次验收，再决定是否测时。先不加冻结对照、不扩数据、不继续筛论文。

本实验使用当前 PyTorch 实现及极小样本，属于 MacBERT 的下游学习实验。它尚不是原论文结果复现，也不检验模型是否达到约 87% 或 88%。原始 test 不参与这次试验。

2026-11-19 已执行 `prepare` 和 `preflight`。固定首批张量为 `[2,34]`、标签为 `[2]`，未截断，输出为 `[2,2]`，被观测参数保持一致。真实的 MacBERT 训练更新和训练测时等待本人填写核心后执行。观测工具还记录实际前向、本次 loss 反向传播和优化器更新的调用次数，防止只有人工参数变化却被误认为一次正常训练。训练总耗时包含验证开销，各阶段时间另列。

官方依据：[MacBERT 资源](https://github.com/ymcui/MacBERT)、[BERT 分类接口](https://huggingface.co/docs/transformers/model_doc/bert)、[PyTorch 自动微分](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)。

## 9. 本人填写后的首次验收（2026-11-19）

已按本人实际填写的 `student_step.py` 执行 `--stage train --steps 1`，核心顺序正确，未改本人训练主体。独立一行 `outputs.loss` 没有额外作用，`return` 后的模板异常不可达，可由本人日后清理。外围原先按源码字符串查 TODO 会误拦这份已完成的函数，现已修正为识别顺序骨架中可达的模板异常，并增加对应检查。

- 真实更新结果：`UPDATE_VERIFIED`，前向、反向、优化器更新计数均为 1。
- 单步合计 1.604249 秒，含第一次运行与观测开销，不是稳定训练速度。
- 阶段计时约为前向 0.442 秒、反向 0.508 秒、优化器更新 0.618 秒。阶段合计与单步合计的差额含观测检查等外围开销。
- 模型加载 1.435862 秒；整个 Python 程序从启动到结束为 110.640 秒，还包含导入、校验等，不能将它视为每一步训练成本。
- 分类头、主干第 1 层 Q 投影、第 12 层 Q 投影的梯度范数分别约为 6.008506、0.598266、0.293938，均为有限非零值。
- 上述三组被观测权重在反向后、更新前的最大绝对变化均为 0；更新后分别约为 0.0000200011、0.0000200272、0.0000200011。
- 完整外围检查已通过 22 项；真实日志为 `artifacts/training_check.json`，进程总计时及日志指纹为 `artifacts/process_timing.json`。

`batch` 是字典，一行对应一个完整句对，不是一行对应一个句子。本次两对样本分别有 34、21 个有效 token，第二对补 13 个 `[PAD]`，因此前三个字段均为 `[2,34]`。`labels=[1,0]` 每对只有一个标签，所以形状为 `[2]`。标签用于计算损失，不被当成输入 token 提供给主干。

`observe` 是 `StepObserver` 的可调用对象。创建时保存模型和选定参数的独立副本；之后三次调用分别检查阶段顺序、输出形状、梯度和参数差异。它还通过 hook（事件回调）记录给定模型的前向、本次 loss 的反向以及优化器更新次数。观测器读取数据，不代替学生运行训练。

三个阶段日志中的 loss 都是 0.5160534382，因为它们引用同一次前向得到的损失；后两次观察没有重新前向计算更新后的 loss。这不是参数未变化的证据，也不应据此评价分类效果。

</details>
