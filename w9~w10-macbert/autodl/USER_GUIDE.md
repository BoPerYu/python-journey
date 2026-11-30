# MacBERT-large：AutoDL 从创建实例到断点续训实操

日期：2026-11-28（Asia/Shanghai）。入口使用RTX 4090单卡、FP32、长度128、micro8×8、总3轮调度，**恢复每500次完整参数更新及轮末保存**。先完成epoch1及完整dev，再按同一run继续2/3轮。学生核心保持原样。

这是为本次迁移准备的操作手册。尚未取得真实AutoDL GPU环境和用户实际断点，当前不能保证具体镜像一定一次跑通；以doctor、原文件校验、保存后新进程恢复验收的实际输出为准。环境差异会记录，不能声称换卡前后训练轨迹逐位相同。

## 0. 开机计费前：在自己电脑备好两个ZIP

### 0.1 训练包

使用本目录配套的`macbert_large_autodl_500.zip`与`SHA256SUMS.txt`。训练包约1.24GiB，已包含固定提交的large PyTorch权重、分词器、原始train238766/dev8802和全部运行脚本，不需要从Hugging Face重新下载模型。test不进入包。不要上传以前的Colab测速ZIP替代它。

### 0.2 你的实际断点已核对并重新打包

本次已收到原始下载目录`D:\download\large_seed42_20261127_102047`。其中2个ZIP保存元数据，独立的`state-001.pt`是完整权重/优化器断点；它的SHA256与VALID.json完全一致。AI在工作区重建了正确目录并生成`colab_resume.zip`，没有改动原下载。

已确认实际有效断点是**500步、处理32000条句对、第1轮尚未完成、dev尚未评估**。模型为24层、分类头[2,1024]，Adam及scheduler进度均为500。截图中的800步不是已保存断点，500之后未保存部分仍需重做。

本次无需你再解压重组原下载或运行打包脚本。将交付目录中以下4个文件准备好，即可从下一节创建实例开始。`prepare_colab_transfer.py`只是以后重新备份时的备用工具。

交付目录：`D:\Code\python-journey\w9~w10-macbert\artifacts\w10\autodl_large_500_20261128_02\`。

待上传4个文件：

```text
macbert_large_autodl_500.zip
SHA256SUMS.txt
colab_resume.zip
colab_resume.json
```

## 1. 创建实例：页面逐项选择

1. 打开[AutoDL](https://www.autodl.com/)，进入控制台。
2. 在「我的实例／容器实例」选择「租用新实例」（页面名称可能略有变化）。
3. 计费方式选择**按量计费**。
4. GPU选择**RTX 4090，数量1**。
5. 主机内存优先**32GB及以上**，本次数据盘选择**50GB或更大**；开跑前doctor会检查剩余至少16GiB。
6. 镜像选择带CUDA版PyTorch的官方镜像：**Python至少3.11，PyTorch至少2.6**。例如页面若有PyTorch2.6/Python3.12/CUDA12.4组合，可作为候选；具体以镜像实际版本和doctor为准。不要选Python3.10镜像，固定Transformers5.22.1要求Python>=3.11。
7. 确认页面单价、余额和磁盘容量后创建实例，等待显示「运行中」。

实例运行中即开始计费，上传、安装环境时也在计时，关闭网页不等于关机。操作入口依据[官方快速开始](https://www.autodl.com/docs/quick_start/)，依赖要求见[Transformers5.22.1官方包](https://pypi.org/project/transformers/5.22.1/)。

如果文件上传很慢，可以先在控制台关机，再用「无卡模式」开机上传和解压；上传完关机，再用正常GPU模式开机。**无卡模式不要执行import-colab、probe或训练**：完整断点加载需要数GiB内存，无卡模式的低内存可能不够。无卡模式也可能有少量费用；见[官方节省费用说明](https://api.autodl.com/docs/save_money/)。这是一条可选省钱路径，不是必需步骤。

## 2. 开机后打开JupyterLab与终端

1. 在实例的快捷工具中点击「JupyterLab」。
2. 在新页面点击左上角「+」打开Launcher，点击「Terminal／终端」。
3. 终端输入并回车：

```bash
cd /root/autodl-tmp
pwd
```

预期显示`/root/autodl-tmp`。这是实例数据盘；名称里的tmp不表示关机即删除。重要结果仍要另存本地；实例释放、超期和磁盘故障与普通关机不同。见[官方实例数据说明](https://www.autodl.com/docs/instance_data/)。

## 3. 上传4个文件

小文件可以用JupyterLab上传按钮。几GiB的ZIP建议用FileZilla的SFTP：

1. 在AutoDL实例页面查看「SSH登录」，记下主机名、端口、root密码。
2. 在FileZilla中新建站点，协议选择**SFTP（SSH File Transfer Protocol）**。
3. 主机填SSH命令中的域名，端口填`-p`后面的数字，用户名填`root`，密码用实例页面提供的密码。
4. 连接后，右侧远程目录进入`/root/autodl-tmp`。
5. 从左侧本地文件区拖入上面的4个文件；等待传输队列完成。

SSH地址与端口必须来自你自己的实例，不照抄示例。[官方上传说明](https://www.autodl.com/docs/scp/)。

## 4. 校验上传与首次解压

以下命令都在AutoDL的JupyterLab终端执行。先确认4个文件在数据盘顶层：

```bash
cd /root/autodl-tmp
ls -lh macbert_large_autodl_500.zip SHA256SUMS.txt colab_resume.zip colab_resume.json
sha256sum -c SHA256SUMS.txt
```

预期：`macbert_large_autodl_500.zip: OK`。再校验断点ZIP（流式读取，不一次占用整个ZIP的内存）：

```bash
python -c "import hashlib,json; f=open('colab_resume.zip','rb'); expected=json.load(open('colab_resume.json'))['zip_sha256']; assert hashlib.file_digest(f,'sha256').hexdigest()==expected, 'checkpoint ZIP hash mismatch'; print('COLAB_ZIP_OK')"
```

预期`COLAB_ZIP_OK`。如果Python低于3.11导致没有file_digest，请回到镜像选择核对环境，不改成跳过校验。

首次解压执行：

```bash
mkdir -p /root/autodl-tmp/macbert_large_500/bundle
mkdir -p /root/autodl-tmp/macbert_large_500/imports
python -m zipfile -e macbert_large_autodl_500.zip /root/autodl-tmp/macbert_large_500/bundle
python -m zipfile -e colab_resume.zip /root/autodl-tmp/macbert_large_500/imports
cd /root/autodl-tmp/macbert_large_500/bundle
ls
```

应看到`runner.py`、`setup.sh`、`model/`、`data/`等。原Colab目录应在：

```text
/root/autodl-tmp/macbert_large_500/imports/large_seed42_20261127_102047/latest.json
```

这只是原始备份，正式AutoDL run会另建在`runs/..._autodl/`，不改写原目录。以后正常关机开机无需重新上传或解压。

## 5. 安装固定依赖并检查GPU

确认实例现在是**GPU模式运行中**，执行：

```bash
cd /root/autodl-tmp/macbert_large_500/bundle
export CUDA_VISIBLE_DEVICES=0
nvidia-smi
bash setup.sh
```

预期：

- nvidia-smi显示RTX4090、显存与驱动信息。
- `Keep existing CUDA torch: ...`：保留镜像已有CUDA版PyTorch，不自动替换为CPU版。
- `DOCTOR_OK`：Python/PyTorch/Transformers/CUDA和磁盘检查通过。
- `BUNDLE_OK ... save_every=500`与`CORE_CLIP_OK`：模型、原数据、源码和核心裁剪检查通过。

若显示没有CUDA，先检查是否仍是无卡模式；不要改成CPU跑large。若依赖安装失败，保留完整报错，不能随意换Transformers版本后称作同环境。

## 6. 检查并导入原断点

```bash
python runner.py inspect --source-run ../imports/large_seed42_20261127_102047
python runner.py import-colab --source-run ../imports/large_seed42_20261127_102047
```

inspect显示真实checkpoint和global_step。import预期：

```text
COLAB_IMPORT_OK saved_step=... next_group=...
```

工作目录自动使用：

```text
/root/autodl-tmp/macbert_large_500/runs/large_seed42_20261127_102047_autodl/
```

原模型、Adam两个历史统计、scheduler、epoch、下一更新组和随机状态都在完整state.pt中。只下载epoch模型不能完成这种恢复。重复import若源文件一致，会显示IMPORT_ALREADY_DONE并保留已推进进度，不会重置训练；源不同或目标可疑则拒绝覆盖。

## 7. 在AutoDL做一次保存→退出→新进程恢复验收

```bash
python runner.py probe
```

它会实际启动两个独立子进程：从原断点继续2次更新并保存退出，再重新载入并继续1次更新、保存。若恰在轮末边界，则按剩余更新数和待完成评估处理。每一步均保留在正式训练中，不丢弃、不重启预热。

关键成功输出：

```text
EXACT_STATE_RESTORED step=...
CHECKPOINT_VALID step=...
AUTODL_RESUME_OK
```

第一次加载原预训练结构时仍可能看到classifier MISSING、cls.* UNEXPECTED；后续EXACT_STATE_RESTORED才表示已把原训练断点完整覆盖载入。其他主干缺失、形状不匹配或恢复状态不一致会停止，不能跳过检查。

换GPU/软件环境这件事会记录在import.json、identity_autodl.json和resume_acceptance.json。验收证明保存状态能正确恢复，不宣称T4与4090的后续数值轨迹逐位相同。

## 8. 安装后台会话工具，开启第1轮剩余训练

先查看tmux是否存在：

```bash
tmux -V
```

若显示command not found，再依次执行：

```bash
apt-get update
apt-get install -y tmux
```

启动：

```bash
cd /root/autodl-tmp/macbert_large_500/bundle
bash train_background.sh 1
```

预期`BACKGROUND_STARTED until_epoch=1`。这表示“训练至总进度第1轮结束”，不是在原基础上额外再训练1轮。脚本通过tmux在后台运行，已存在同名会话时会拒绝重复启动。

查看实时画面：

```bash
tmux attach -t macbert_large
```

暂时离开画面：**先按Ctrl+b，松开，再按d**。这叫detach，只离开会话，不结束训练。随后可以关闭浏览器；只要实例和后台进程仍运行，本机断网不等于训练停止。[官方后台会话说明](https://www.autodl.com/docs/daemon/)。

不要把AutoDL实例关机当成“离开画面”，关机会停止训练。额度不足、实例故障或进程报错也仍可能中断；本入口每500步及轮末保存，届时从最近有效断点恢复。

## 9. 怎么看日志、识别正常进度

进度行示例（格式示意，不是真实实验指标）：

```text
UPDATE 1010/11193 epoch=1 loss=... lr=... seconds=...
CHECKPOINT_VALID step=1500 seconds=...
```

11193是3轮的更新总数，不是样本数；第1轮结束在3731步。日志仍每10步打印，常规完整断点每500步保存。首次迁移probe还有额外保存点。seconds一项是该更新耗时，CHECKPOINT_VALID后的seconds是保存耗时，两者分开。

不进入tmux也可以在JupyterLab终端找最新日志：

```bash
ls -t ../runs/large_seed42_20261127_102047_autodl/logs
```

复制列表最上方的文件名，再执行：

```bash
tail -f ../runs/large_seed42_20261127_102047_autodl/logs/这里替换为刚才的日志文件名.log
```

Ctrl+c只结束这个tail查看器，不会结束tmux中的训练。先用真实前段速度和首次存盘耗时更新剩余时间，不以4090理论算力承诺具体完成时间。

## 10. 第1轮完成后验收，再继续第2/3轮

训练完成时tmux显示`WORKER_COMPLETE phase=train ... epochs=1`与`TRAIN_PROCESS_EXIT=0`。执行：

```bash
python runner.py status
```

应看到已完成训练1/3、dev评估1轮。主要产物：

```text
../runs/large_seed42_20261127_102047_autodl/
    epoch_1/model/          第1轮模型与分词器
    epoch_1/metrics.json    完整dev8802指标
    epoch_1/predictions.csv
    latest.json            最新完整续训断点指针
    checkpoint_.../        模型/Adam/调度/RNG/进度
    import.json            原Colab来源与指纹
    resume_acceptance.json
    logs/
```

检查指标后，若按原计划继续第2轮：先`tmux attach -t macbert_large`，确认TRAIN_PROCESS_EXIT=0，在完成后的空闲会话中输入`exit`关闭它；回到JupyterLab终端再执行：

```bash
bash train_background.sh 2
```

第2轮完成并验收后，同样关闭空闲会话，再执行：

```bash
bash train_background.sh 3
```

这始终是原定总3轮调度，不重新预热；每轮完整dev后按Accuracy最高选模、并列取较早轮，保留全部轮末模型。若第1轮其实已在Colab完成，第1轮命令不会重训，可根据status继续至2。指标明显异常时先核对真实步数、loss/LR与重载预测，不擅自调整阈值或配方。

## 11. 中断后的操作

- **只是浏览器断网**：重新打开JupyterLab，`tmux attach -t macbert_large`查看原进程，不重复启动。
- **实例关机后再开机**：原文件仍在。进入bundle，`export CUDA_VISIBLE_DEVICES=0`，运行`python runner.py doctor`核对环境。环境保持一致且resume_acceptance有效时，`bash train_background.sh 1`（或当前目标2/3）从latest恢复。
- **GPU或镜像发生变化**：旧验收身份不再匹配时会拒绝长跑；先保留日志核对，不把检查删除。新AutoDL包不是任意跨版本转换器。
- **进程报错但tmux还在**：先看logs中最初的Traceback；确认进程已退出后，在空闲会话`exit`，再按目标轮次重新启动。不要同时启动两份写同一run的进程，程序还会用Linux文件锁阻止这种情况。

没有保存的更新需要重做。旧完整断点只在新断点写完、哈希校验并发布latest后才清理；未发布的临时目录不算有效断点。导入备份目录仍保留原Colab断点，不受工作run的轮换影响。

## 12. 下载结果并关机

先确认目标轮次完成、TRAIN_PROCESS_EXIT=0。用FileZilla把整个`runs/large_seed42_20261127_102047_autodl/`下载到Windows项目artifacts下的新目录；至少保留各轮模型/指标/预测、latest指向的完整断点、来源/环境/恢复验收与日志。大目录优先SFTP，不依赖浏览器一次打包数GiB。

下载核对后，在AutoDL控制台点击**关机**，确认状态变为**已关机**。只关网页不停止GPU实例计费；正常关机与释放实例不同，确认备份前不要释放。磁盘/文件存储可能仍有独立费用，以页面为准。[官方计费说明](https://api.autodl.com/docs/price/)。

本次范围是公开MacBERT-large权重的LCQMC单种子微调，不是整篇所有任务或重新预训练。PyTorch优化器与作者TF流程的已知差异随包historical_recipe.md保留，500步间隔以本手册为准。不承诺论文数值、老师认可范围或云平台不中断。

三线每周合计20小时、周末每天最多3小时，已用时间未知；机器后台时长与本人投入分开。只推进当前阶段。核心、关键定位和指标解释仍由本人负责；本次不新增学生核心。后续确需本人实现前，先说明整体位置、上下游、输入输出类型和形状、新名词、最小例子与学习收益，再给接口、验收命令和失败入口。
