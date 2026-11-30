# large正式入口候选：使用与验收

2026-11-28接续Notebook复用修正：第三格固定用户提供的RUN_NAME=large_seed42_20261127_102047，预填账号剩余13GiB但运行前须重新核实。Notebook与训练脚本都不再用Drive挂载点disk_usage判定账号配额；通过--drive-free-gib传递手工核实值。账号配额仍要求新训练至少12GiB、恢复至少5GiB。第二格使用新ZIP指纹，第四格沿用initial_flags。旧11/27包及第一版save200包均限定兼容，源版本/环境校验不取消；恢复提示改为RESUME_PACKAGE_MIGRATED。已有完整断点执行第1～3格后直接第6格。此Notebook用于接续指定已有run，目录不存在会停下来核查，不自动另建实验。

2026-11-28覆盖项：用户明确要求每200次完整更新保存断点，替代旧方案的500次；实际保存点按全局步数200、400、600等及轮末。日志仍每10步打印。11/27_01包的既存完整断点可在原环境下迁移，模型/数据/核心/训练配方均由旧清单指纹及构建检查锁定，除save_every外不允许变化。新版另存policy_migrations与新源码证据，原identity/provenance/恢复验收记录保留。以下未更新的500步描述仅为旧流程背景，以本段200步为准。

已有断点：使用新配套Notebook/ZIP，前3代码格填写原RUN_NAME，跳过第4/5格，执行第6格；先看到SAVE_POLICY_MIGRATED与restored_step，再继续原epoch1，不重启预热。若旧包指纹或软件/GPU身份不匹配则停止，不自行跳过检查。不要删除旧目录或新建run替代续训。若从500步恢复，下一个常规保存点是600步，其后800、1000等；每轮末尾也保存。按当前每10步约1分钟估算，200步约20分钟纯训练，另加保存耗时。

2026-11-26启动重试修正：新包通过formal_startup区分新目录、无断点的初始化残留、有效断点。有身份/初始化记录且仅含初始化文件的残留会在重试时完整改名保留，再从零启动；已有断点只允许resume。目录中有未发布checkpoint、日志或其他训练证据时停止核查，不自动重启。失败子进程的stdout/stderr实时显示并保存至run父目录的_diagnostics；首次失败根因必须依据该日志，不能从“目录已存在”反推。旧包既存完整断点的身份不会自动迁移到新包。

此入口独立于旧base入口与128条测速包。当前是否具备核心裁剪，以本次build_report和行为检查为准；候选准备不等于GPU验收或训练完成。

## 今天的唯一核心项（由本人实现）

文件：`D:\Code\python-journey\w9~w10-macbert\student_step.py`，函数`train_one_update(model, micro_batches, optimizer)`。AI不修改该文件。

位置：外围取一组样本并分词 → 已有函数对等大小micro逐个前向和反向 → **本次新增一次梯度裁剪** → 已有optimizer.step → 外围scheduler.step与保存。

输入：model是共享的PyTorch分类模型；micro_batches是非空list[dict[str, Tensor]]。正常8个dict，每个input_ids/token_type_ids/attention_mask为CUDA long[8,128]、labels为long[8]；尾组23个dict，形状改为[2,128]与[2]。模型输出logits浮点[8,2]或[2,2]、标量loss。optimizer是共享的AdamW对象。返回值继续是Python float平均loss，无需新增返回值。

梯度是model各参数已有的`.grad`，形状与各自参数相同；不是logits或loss。总范数是把全部梯度视为一个长向量后的长度。库API `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`原地处理梯度，返回裁剪前范数的标量Tensor。需要可用的torch导入。

示意梯度[3,4]，范数5，裁剪到1后约[0.6,0.8]；范数0.5时保持原大小。裁剪不替代backward，不做预测，不直接更新参数。只在循环全部反向结束后、step之前调用一次；不对每个micro单独调用。学习收益：区分算梯度、处理梯度、更新权重，复习循环内外的作用域及库函数副作用；沿用本人已有累积主体。

验收命令（PowerShell，目录不限）：

```powershell
& D:\Code\python-journey\.venv-qwen313\Scripts\python.exe D:\Code\python-journey\w9~w10-macbert\colab\formal_large.py --bundle-root D:\Code\python-journey\w9~w10-macbert --check-core
```

预期`CORE_CLIP_OK`，事件顺序为zero、两次forward、一次clip、一次step，step处总范数不大于1。若失败先看events是否缺clip、是否出现多次、是否在step后；再核对循环缩进。不要先改优化器或数据。通过代码测试不等于本人理解验收；请本人解释裁剪为何放在循环外、step前。

## AI外围与本地验证

`formal_large.py`负责原始行号、seed42逐轮重建打乱、64条更新组和46条尾组、AdamW衰减分组、1119预热/11193总步调度、完整断点、dev预测、纯模型导出及Accuracy选模。`formal_checks.py`用微型dropout模型比较连续路径与退出后新进程恢复路径的模型/Adam/调度/RNG/进度/下一组输入，并检查损坏拒绝。它不加载large、不计算正式dev成绩。

```powershell
& D:\Code\python-journey\.venv-qwen313\Scripts\python.exe D:\Code\python-journey\w9~w10-macbert\colab\formal_checks.py --report D:\Code\python-journey\w9~w10-macbert\artifacts\w10\formal_large_preparation_20261126\checks_after_core.json
& D:\Code\python-journey\.venv-qwen313\Scripts\python.exe D:\Code\python-journey\w9~w10-macbert\colab\build_formal_large.py
```

第一条预期外围PASS，student_core单独报告真实状态；脚本中核心未通过时不会伪报核心完成。第二条新建独立artifacts目录，输出ZIP/Notebook/build_report；必须使用同一目录配套文件，不覆盖历史包。核心变化后必须重新测试、重建，旧ZIP指纹不会自动变化。源码不含预训练权重，train/dev是原文件副本，test不进入包。

## Colab执行顺序

1. GPU运行时，按配套Notebook上传ZIP并检查指纹、数据行数及核心。下载固定提交的large并逐文件核验。只接受24层/1024维/16头；不会回退CPU/base。
2. 检查账号实际Drive额度（文件系统空间不能替代账号配额）：首次建议至少12GiB，已有断点续跑至少预留5GiB用于新旧断点暂存和模型导出。实际以首个完整断点大小更新预算，若不足先解决空间。
3. 新run先两次真实更新后保存退出，再新进程恢复第三次更新。恢复逐项比较模型、Adam、调度和RNG，检查下一样本位置与非零LR参数变化；持久断点校验后生成`gpu_resume_acceptance.json`。这些是主实验前三步，不另丢弃重跑。
4. 验收通过后同一run继续epoch1，完成完整dev8802并保存epoch_1/model、metrics、BOM预测CSV及status。随后按同一总3轮调度接续epoch2/3。并列Accuracy保留较早轮；各轮模型均保留，best仅用指针记录，不额外复制模型。
5. 完整断点含state.pt及VALID.json，latest.json只在校验成功后发布；新断点有效后删除上一完整断点以控制空间。轮末导出模型独立保留。写盘中断的未发布目录与export_pending不作为可恢复断点；不要自行删除唯一有效断点。最新指针损坏时先带回日志处理，不自动猜测可用状态。

每500完整更新及轮末保存。第一步使用学习率0，这是既定预热实现；第二步起为非零。采样日志每10步记录该步loss/耗时/LR及累计实际样本数，不声称这些记录覆盖每一步计时。运行异常从最新有效断点接续，最近未保存的更新会重做；历史日志可能包含重做前的重复步号，统计时以完整断点和轮末状态为准。

同一run严格锁定包指纹、版本及GPU名称；环境改变会拒绝静默续训，需另行核对和显式迁移。micro4 OOM回退是方案允许的后续迁移，目前未启用自动切换。云端GPU型号、额度、回收及Drive远端同步不能由本地测试保证。Drive挂载的hash回读是持久文件校验，不是断网后云端同步证明。

## 证据边界和配方差异

batch64/长度128/3epoch/最大学习率2e-5按锁定方案执行；PyTorch AdamW带偏差校正，参考TF实现无偏差校正。eps1e-6、wd0.01分组、裁剪1.0、1119预热是显式工程配方，不声明逐步等同作者私有流程。尾组保留46条、seed42、逐轮dev/选模是本次选择；单seed不等于论文10次max/mean，不承诺论文分数或老师接受范围。详细依据随包归档在recipe_notes.md。

准备、微型验证、GPU保存恢复、真实large训练轮数、正式dev轮数、本人理解分别记录。三线每周共20小时、周末每天最多3小时，已用时间未知；只展开当天，课程作业和数据结构由本人安排。
