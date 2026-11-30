# Colab迁移：先复用同一128条GPU短测

模型是hfl/chinese-macbert-large，固定版本1cf2677c782975600ce58e2961656b1b29eddbae。上传包保留本人student_step.py原始字节，不改训练核心；Colab从HF下载相同权重并校验，不上传本地1.3GB模型。

本轮只运行microbatch2、有效batch64、FP32、长度128；同一128条train分成64条预热和64条计时。下载/分词/数据搬运不计入训练计时。计时前后同步CUDA，检查模型、输入、标签和输出确实在GPU，并记录显存allocated/reserved峰值。

包中包含MacBERT代码、固定样本、原始train/dev及指纹，为后续全量迁移做准备；没有原始test、密钥或本地模型。原始train/dev未修改。数据在Colab本地/content读取，结果和上传包保存到本人Google Drive；此次不执行开发集评估。

## 使用

1. 将生成的MacBERT_large_GPU_短测.ipynb上传到Colab，将运行时硬件加速器选择为GPU。
2. 按顺序运行单元格，上传macbert_colab_migration_20261126.zip，并按Colab提示挂载自己的Drive。
3. 笔记本只执行GPU短测，输出GPU_PROBE_OK；查看gpu_report.json中的GPU型号、设备证明、64条耗时、显存峰值和粗略3轮训练时间。

transformers固定为本地已使用且PyPI可取得的5.22.1，要求Python>=3.11；保留Colab预装CUDA版PyTorch，不把本地CPU版环境整体复制到Colab。记录实际Python、PyTorch、Transformers及CUDA版本。没有GPU则立即停止，不自动退回CPU训练。

每个运行建立独立目录。小报告每个更新组结束写到Drive；运行代码与来源清单也保存到Drive。原模型缓存/content/models可在运行时回收后重新按固定版本下载。学生源码若在本地改动，应重新打包后再迁移，不能把旧包当成新代码。

## 什么时候进入全量

GPU短测成功、实测工期与显存可接受后，可以进入large单种子、全量train、3epoch的正式入口准备与运行，不必继续本地做8/32档资源比较。当前包不提供自动全量训练按钮；不宣称正式优化配方和断点续训已实现。

正式入口须明确优化器/调度等配方及其与论文的差异，并验证可恢复的断点：不仅保存权重，还保存优化器、调度器、epoch/更新进度和随机状态；测试重新加载后能继续。保存notebook或最后一个模型不等于具备断点续训。

固定micro2时，每个完整更新组含64条，最后46条仍可组成23个等大小小批次，现有平均方式可以复用；外层必须按实际数量组织和记录，不能把尾组记成64条。若改为micro4，46条的最后小批次只有2条，不能直接按小批次数平均。

Colab免费GPU型号、可用性、额度及运行时寿命不是固定承诺；Drive断点是应对回收的必要准备，不能用GPU粗测时间保证免费会话足够完成全量。

此上传包尚未在用户Colab账户中运行。打包检查、语法检查不等于CUDA实测成功。原作者未公开的代码/语料限制仍存在，沿用公开权重的下游复现范围及实现差异应如实披露。

来源：Google Colab官方FAQ https://research.google.com/colaboratory/faq.html ；PyTorch CUDA语义 https://docs.pytorch.org/docs/2.15/notes/cuda.html ；Hugging Face固定版本下载 https://huggingface.co/docs/huggingface_hub/guides/download 。
