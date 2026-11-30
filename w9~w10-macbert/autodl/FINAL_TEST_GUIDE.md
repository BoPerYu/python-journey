# MacBERT-large：最终 test 操作手册

日期：2026-11-30（北京时间）。针对已有 AutoDL 实例、已完成的 3 轮训练和已备份的结果。此次只运行固定模型的评估。

## 1. 本次评估的位置和数据流

已完成：原始 train 238766 条训练 3 轮，每轮对完整 dev 8802 条评估；按 dev Accuracy 最高、并列取较早轮，选中 epoch 3，dev Accuracy 为 90.5135%。这个数不是 test 成绩。

本次流程：

```text
epoch_3/model（训练好的主干、分类头及分词器）
    + 原始 test.txt（12500 条，保持原行序）
    → 分词和句对编码：[B,128] 的整数张量，B 通常为 8，尾批为 4
    → 模型给出 logits：[B,2] 的浮点张量
    → 每行 argmax 得到预测：[B]，值为 0 或 1；同分取 0
    → 与真实标签比较，输出 Accuracy、Macro-F1、混淆矩阵和逐条预测
```

logits 是模型给两个类别的原始分数。例如示意 `[0.2,1.3]` 选第 1 类；若该条真实标签也是 1，就预测正确。这里的数字仅作说明。

`eval()` 关闭训练时的 dropout 随机丢弃；`inference_mode()` 关闭梯度记录；本入口不创建优化器，不执行反向传播。复用已验证的 dev 评估函数，此次不增加学生核心实现任务。指标含义和错误样例仍由本人理解、解释。

长度128、batch8、FP32、eager attention、TF32关闭、argmax 规则全部固定。测试标签只用于统计分数。看完 test 后不再据此选轮次、调阈值或改配方后称为同一次独立测试。

## 2. 本地要上传什么

交付目录：

`D:\Code\python-journey\w9~w10-macbert\artifacts\w10\autodl_final_test_20261130_01`

只上传其中两个文件到 AutoDL `/root/autodl-tmp`：

- `macbert_large_final_test.zip`
- `FINAL_TEST_SHA256SUMS.txt`

小包内有 test 数据、独立评估入口、现有评估辅助代码、固定选择证据的指纹和本手册。不含模型，不需要再次上传训练包、Colab断点或最终 state.pt。训练结果继续使用服务器上已有的文件。

注意：数据盘顶层以前也有一个 `SHA256SUMS.txt`，本次直接上传已备好的 `FINAL_TEST_SHA256SUMS.txt`，不覆盖以前的校验文件。

## 3. 开机和打开终端

1. 在 AutoDL 原实例选择正常 GPU 模式开机，使用原来的 RTX4090。无需新建实例、重置镜像或重新训练。
2. 打开 JupyterLab，点击左上角“+”，打开 Terminal。
3. 执行以下命令，确认原模型仍在：

```bash
ls -lh /root/autodl-tmp/macbert_large_500/runs/large_seed42_20261127_102047_autodl/epoch_3/model/model.safetensors
nvidia-smi
```

应能找到约1.3GB的模型文件，并看到 RTX4090。如果文件不存在，先核对路径；不要改用 `bundle/model` 中的初始预训练权重。如果已释放原实例，则此手册的“复用服务器文件”前提不成立，需要另行上传本地已校验的训练结果。

## 4. 上传并解压小包

上传可用之前的 FileZilla，也可在 JupyterLab 左侧进入 `autodl-tmp` 文件夹，点击上箭头上传。JupyterLab 文件树中的 `autodl-tmp` 对应终端中的 `/root/autodl-tmp`。

上传完成后，在终端逐段执行：

```bash
cd /root/autodl-tmp
sha256sum -c FINAL_TEST_SHA256SUMS.txt
```

预期：`macbert_large_final_test.zip: OK`。

```bash
test ! -e /root/autodl-tmp/macbert_large_test && python -m zipfile -e macbert_large_final_test.zip /root/autodl-tmp/macbert_large_test
cd /root/autodl-tmp/macbert_large_test
ls
```

预期看见 `evaluate_test.py`、`test_background.sh`、`training_support.py`、`test_contract.json` 和 `data`。

若目录已存在，第一行不会重新解压；若它来自本次已成功解压的包，可以直接进入目录继续。若是不同历史包，先核查，不把新旧文件混合覆盖。

后续关机再开机，这一解压步骤不用重做。

## 5. 正式运行前检查

```bash
cd /root/autodl-tmp/macbert_large_test
export CUDA_VISIBLE_DEVICES=0
python evaluate_test.py preflight
```

关键输出：

```text
TEST_PREFLIGHT_OK selected_epoch=3 test_rows=12500 length=128 batch=8 float32 eager argmax; no predictions run yet
```

这只证明包、数据、选模记录和模型文件指纹通过；尚未预测、尚无 test 分数。该步骤读一遍约1.3GB模型文件计算指纹，短暂等待属于正常情况。

## 6. 后台启动 test

```bash
bash test_background.sh
tmux attach -t macbert_test
```

应先出现 `TEST_BACKGROUND_STARTED`，进入会话后依次看到：

```text
PROCESS_LOG: .../logs/test_日期时间_进程号.log
TEST_PREFLIGHT_OK ...
TRAINED_MODEL_LOADED no missing/unexpected keys; TEST_STARTED
TEST_PROGRESS 1600/12500
...
TEST_PROGRESS 12500/12500
FORMAL_TEST_COMPLETE
```

最后打印指标、结果目录，以及：

```text
TEST_PROCESS_EXIT=0
```

这里读取训练好的 epoch3，正常应无分类头 MISSING；若有缺失参数就会停止，不能把初始化的新分类头用于正式测试。

此处进度数字是**已预测样本数**，与训练日志中的参数更新次数不同。12500条、batch8，共1563个前向批次，无反向传播和优化器更新。通常比一轮训练短很多；以实际日志为准，不承诺具体分钟数。

离开后台：先按 Ctrl+b，松开，再按 d。关闭浏览器不主动终止 tmux 任务；实例关机仍会停止进程。

若显示 `tmux: command not found`，执行 `apt-get update` 和 `apt-get install -y tmux` 后再运行后台脚本。

如果当前终端提示 `python: command not found`，先试 `source /root/miniconda3/bin/activate`，再执行 `python --version`。不要在不知原因时重新安装CUDA版PyTorch。脚本会比较实际环境与原训练记录，不一致时保留完整报错再核对。

如果提示已有 `macbert_test` 会话，先 attach 查看现有任务，不同时启动第二份。若只显示 `no sessions`，说明没有该后台会话，查看结果文件或运行后台脚本即可。

## 7. 验收与结果导出

看到成功输出后，如果还处于 tmux 会话中，在空闲提示符输入 `exit` 返回原终端。执行：

```bash
cd /root/autodl-tmp/macbert_large_test
python evaluate_test.py verify-result
```

应输出指标和 `TEST_RESULT_VERIFIED`。它检查模型/数据指纹、结果文件哈希和CSV重算指标，不再次执行模型推理。

生成目录：

```text
/root/autodl-tmp/macbert_large_test/result/
    metrics.json          Accuracy、Macro-F1、混淆矩阵
    predictions.csv       原始行号、两句话、真实标签、预测类别
    evaluation.json       模型/数据指纹、选中轮次、配置、环境、耗时、完成状态
    TEST_VALID.json       本次结果有效标记及各文件指纹
```

把整个 `/root/autodl-tmp/macbert_large_test` 文件夹下载到本地交付目录下的 `received` 子目录；包和结果较小，可用 FileZilla。这样数据指纹、操作日志和结果都保留。若只通过 JupyterLab 逐个下载，至少下载上述四个结果文件和 `logs` 中本次日志，并保留本地已有 ZIP/校验文件。

下载后给我本地路径，我再核对。云端完成且结果已备份后，即可在控制台关机，无须再下载一次1.3GB模型或3.9GB完整断点。

## 8. 报错、重启和后续比较

- 报错先保留当前日志里**第一个 Traceback 至最后一行**；`TEST_PROCESS_EXIT`只是子进程退出码，不是原始原因。
- 失败时 `result_pending_*` 是未验收结果，不当成最终分数。保留它用于定位；确认进程结束、在空闲tmux中 `exit`，再运行后台脚本即可从头预测。此次测试较短，不设训练式断点。
- 若 `result` 已存在且有效，再运行会校验后提示 `TEST_ALREADY_COMPLETE`，不会再次预测；若文件损坏会拒绝，不覆盖历史结果。
- 训练完成、dev完成、test完成、本人理解完成分别记录。本包即使测试通过，也保持 `understanding_verified=false`，等待本人解释验收。
- 下一步用本次完整 test Accuracy 与作者相同数据集、模型规模和评估口径的结果比较；先核对论文/作者公开实现，再写差值和优化配方差异。当前不预填论文数字，不以旧base、dev分数或不同样本子集替代同口径比较。
