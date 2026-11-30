# 2026-11-28 分类头代码验收

结论：当前非空train200接口下未发现阻断性核心错误，可进入固定train200/dev500的真实数据编码和拟合。11项针对性检查通过；包含合成向量的完整20轮外围流程，不等于真实Qwen数据训练完成。

本人核心student_reranker_head.py保持原样，SHA256为8187662f773c62883ba3d5ceba3f3dda71fce23641bb201cbac9193cabffac43。
独立复制预训练权重、无偏置线性输出、前向不提前softmax、每批清梯度/反向/更新、按样本数加权loss及小尾批均通过。单样本和输入不变检查通过；整轮只提供train200，dev500不用于更新。

外围修正：test_reranker_support.py不再错误要求“核心未实现”；新增test_student_reranker_head.py。reranker_support.py在最终报告补充训练集与原生训练集的Accuracy/Macro-F1，用于与dev对照；不据此自动改超参或扩样。原外围文件已备份到D:\Desktop\校\DSH_tools\_backup\qwen-reranker-review-20261128-133234。

测试命令（可从任意目录运行，显式指定测试所在目录）：

```powershell
$py = 'D:\Code\python-journey\.venv-qwen313\Scripts\python.exe'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
& $py -m unittest discover -s 'D:\Code\python-journey\w9~w10-qwen-head' -p 'test_*reranker*.py' -v
```

预期11项OK。本次普通启动未返回用例结果，离线诊断运行定位到依赖导入；随后完整运行通过。新增集成测试最初使用MagicMock与源码占位检查器不兼容，改为普通函数替身后通过；均不是本人核心错误。

## 下一步唯一真实实验

固定train200/dev500，不重新prepare，不覆盖旧probe，不重采样。已有probe约955秒全量外推不是承诺；乘1.5余量约24分钟，默认900秒保护会阻止正式编码。下面命令显式给出30分钟机器编码软预算，本次审查没有执行它：

```powershell
Set-Location 'D:\Code\python-journey\w9~w10-qwen-head'
$py = 'D:\Code\python-journey\.venv-qwen313\Scripts\python.exe'
$run = 'artifacts/reranker/20261127_cpu_f32_v1'
& $py reranker_support.py --stage cache --output-dir $run --max-encode-seconds 1800
# 必须先看到FROZEN_JOINT_CACHE_READY，再运行下面拟合命令：
& $py reranker_support.py --stage fit --output-dir $run
```

缓存阶段仍会重新小段测时，若保守估计超过1800秒会停止，不应删除已有证据绕过保护。时间上限逐批检查，导入/加载/权重指纹另计。成功拟合输出TRAINED_HEAD_DIAGNOSTIC_COMPLETE；结果在head_run/head_report.json、head.pt、dev_predictions.json。失败先读最后一条异常和已有进度，禁止把部分npy或进度当完整缓存，不直接重复覆盖。

## 样本范围判断

现在不扩大。先回答：原生Reranker与训练后头在同一dev500上各是什么结果，train表现/损失曲线如何，训练是否有可重复的收益。200对是首轮验证规模，不代表最终规模已经充分。
若train表现好而dev改善有限，可进一步核查泛化、样本覆盖和扩样价值；若train和dev都差，先检查表示/输入指令/优化设置，不能把加数据当自动修复。确定训练设置后，再单独固定增量样本并测时；不自动扩到2000，不在已看过dev500搜索阈值，test留待正式评估。

状态分别记录：核心代码与合成端到端验收通过；真实700对缓存未执行；真实分类头拟合未执行；真实dev评估未执行；本人指标解释与理解验收待完成。三线共用周20小时、周末每天3小时，已用未知；机器耗时不作为本人已用学习时间。
