# 固定 train200 / 已看过 dev500 的独立入口

本入口仅负责外围。`student_head.make_pair_features`、`student_head.fit_head` 继续使用本人已完成的实现；旧 `pipeline.py` 保留20/20约束。当前模型是本地 Qwen3-Embedding-0.6B，主干冻结，实际训练 sklearn LogisticRegression。老师是否要求其他训练方式未知。

数据流：固定候选700对 → 按首次出现顺序提取1392句 → 冻结CPU float32编码 → 新缓存 → 本人句对特征 → 本人fit_head → 固定predict → 已看过dev500的诊断。

缓存每行对应一句，形状 float32[1392,1024]；取回句对后，train左右分别为[200,1024]，dev左右分别为[500,1024]。本人函数生成[200,2048]/[500,2048]。标签分别为int64[200]/[500]；只有train标签交给fit。所有这些形状须由运行报告确认，文档本身不是运行证据。

例如句子A、B在缓存第0、1行，句对(A,B)按索引取两行后交给已有特征函数；缓存不是分类结果。契约指纹用来核对“这些向量怎样生成”，不证明模型性能。旧80句虽文本相同，但历史transformers/tokenizers编码版本未记录，故本轮全部重编码，`reused_old_row_ids=[]`。

## 本地命令

PowerShell，项目目录 `D:\Code\python-journey\w9~w10-qwen-head`：

```powershell
$py = 'D:\Code\python-journey\.venv-qwen313\Scripts\python.exe'
$run = 'artifacts/w10/expanded/20261126_cpu_f32_v1'
& $py -m unittest test_student_head test_support test_expanded_support
& $py expanded_pipeline.py --stage audit --output-dir $run
& $py expanded_pipeline.py --stage probe --output-dir $run
& $py expanded_pipeline.py --stage encode --output-dir $run --max-encode-seconds 900
& $py expanded_pipeline.py --stage inspect --output-dir $run
& $py expanded_pipeline.py --stage fit --output-dir $run
& $py verify_expanded_run.py --output-dir $run
```

此目录若已有对应阶段产物，禁止重复写入；先读已有报告。新实验换唯一run目录，重新从audit开始；不删除旧证据以绕过检查。probe输出只表示32条探测编码；encode才生成正式缓存。预期依次为AUDIT_OK、PROBE_OK、CACHE_READY、CACHE_INSPECT_OK、HEAD_OK。只有最后报告存在且检查成功才算实际分类头拟合与诊断完成。

audit重建候选抽样、核对完整dev排除、源行内容、模型11文件、旧缓存和核心指纹。probe检查所有候选长度，记录实际预处理指纹、pooling、Normalize、dtype、设备、库版本、批次规则、模型加载与编码时间。实际encode还会再次探测，预估乘1.5超预算就停止；每32句检查预算。15分钟约束是编码阶段的软上限，单个32句块可能跨过上限；导入、加载和权重指纹耗时单独处理，不计入encode_seconds。

失败入口：先看异常最后一行和阶段日志。缓存错误核对cache.json的manifest、texts行序、向量SHA256和冻结证据；不自动重算覆盖。卡在导入/加载时查看startup_trace日志，不能把等待当编码耗时。特征检查失败才进入本人核心定位，AI先说明不清楚的数据流并逐级提示，不直接改写核心。

## 产物及边界

- audit.json：准备核验，包含抽样和模型身份，不代表编码完成。
- probe.json：短段实际编码与估时，不代表正式缓存或训练。
- encoding_progress.jsonl：真实编码进度；中断时不能当作完整缓存。
- embeddings.npy + cache.json：正式缓存与完整来源、行号、冻结检查。
- head.joblib + dev500_predictions.csv + head_report.json：实际拟合、预测和诊断；包含核心/脚本/产物指纹、编码与拟合环境。
- 本人指标解释、错例分析、理解验收：独立待验收，不由脚本成功代替。

当前不提供或宣称已跑通GPU/Colab。若迁移，先准备单独CUDA入口、与本地不同的contract/run目录和环境差异表；固定同一模型11文件、tokenizer、无prompt、last-token、L2、512长度策略、参数与输出dtype，再重新短段测时，1392句统一重编码，不拼接CPU80句。环境变更必须显式记录；即便都叫float32，也不视为同一CPU契约。

Colab执行前挂载持久存储，将新的run目录直接放入持久存储，或使用专用入口逐段保存并核对哈希；不能只留在临时/content。保存配置、环境、模型文件指纹、脚本、进度、完整缓存、预测、模型和报告；下载后验证SHA256。当前CPU入口只允许本项目artifacts/w10/expanded/<run>，不能未经修改和验证直接宣称支持Drive输出。以后本地只读缓存拟合时，记录编码环境与本地拟合环境差异，不强行把两者命名为同一契约。

本轮不打开原始test、不扩大train2000、不换头、不做LoRA、不用dev500找阈值。三线每周共20小时，周末每天最多3小时，已用未知；只展开当天，不把机器运行时间或未知余额算成本人已用/可用学习时间。

本轮没有新的本人实现项；学习收益是复用已经完成的“句向量 → 句对特征 → 只用train拟合”接口，并区分准备、编码、拟合、诊断和理解。以后如新增本人实现任务，必须先说明整体位置、上下游、类型/形状、新名词、最小例子和学习收益，再给具体文件接口与验收条件；不要求本人先通读全部AI外围，也不要求另找AI问思路。

## 2026-11-26 实际结果

运行目录：`artifacts/w10/expanded/20261126_cpu_f32_v1`。正式CPU编码1392句耗时284.267秒（不含短探测、加载和指纹），缓存float32[1392,1024]；旧缓存复用0行。头fit耗时0.031344秒，特征[200,2048]/[500,2048]，LR实际迭代10次。已看过的dev500诊断Accuracy=0.756、Macro-F1=0.7553384351，混淆矩阵按0/1排列为[[176,102],[20,202]]；这里只记录数值，解释与错例分析待本人完成。

36项单元检查通过，独立产物复核23/23通过。详见本次目录中的`audit.json`、`probe.json`、`cache.json`、`head_report.json`、`verification.json`和`session_summary.json`。候选原文件仍保持“候选准备”历史状态；本次实际完成状态由这些新增报告承载，不改写旧候选或旧20/20报告。没有Colab/GPU运行，没有打开原始test，没有提交或推送。
