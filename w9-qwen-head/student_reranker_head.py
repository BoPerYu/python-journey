"""本人新增核心；原 student_head.py 保持不变。先读 RERANKER_RUN.md 再实现。

位置：冻结Reranker联合编码缓存 → 本文件的头与训练 → 外围预测/诊断。
本文件当前没有训练实现；不能把外围准备、probe或缓存写成训练完成。
"""
import torch
from torch import nn


class PairHead(nn.Module):
    def __init__(self, initial_weight: torch.Tensor):
        """输入：float32 Tensor[2,1024]，行序为no/yes，来自预训练输出头。

        待本人实现：创建独立的可训练线性层，复制初始权重，不修改输入或Qwen。
        推荐Linear(1024,2,bias=False)，只训练本对象中的参数。
        新名词warm start：从已有权重开始，而非随机开始。
        """
        super().__init__()
        self.linear=nn.Linear(1024,2,bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(initial_weight)
        
        
        

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """float32[B,1024] → float32[B,2]，返回原始logits，不先做softmax。

        每行是一整对句子的联合表示，不是一个token或单句向量。
        """
        return self.linear(features)


def train_one_epoch(head: nn.Module, batches, optimizer) -> float:
    """待本人实现；不需要重复编写冻结/分词/模型加载。

    batches逐批给出(features, labels)：float32[B,1024]、torch.long[B]。
    全部来自train200；dev标签不可用于更新。优化器只持有head.parameters()。
    分类损失使用CrossEntropyLoss；返回按样本数加权的本轮平均loss(float)。
    本轮必须更新头参数；不原地修改缓存；有限loss。train/eval模式并不执行更新。
    与MacBERT训练循环相似，新增判断是：哪些表示被冻结、哪些参数独立可训练。
    """
    head.train()
    total_loss=0
    total_amount=0
    for features,labels in batches:
        optimizer.zero_grad()
        logits=head(features)
        loss_def=nn.CrossEntropyLoss()
        loss=loss_def(logits,labels)
        loss.backward()
        optimizer.step()
        total_loss+=loss.item()*len(labels)
        total_amount+=len(labels)
    return float(total_loss/total_amount)
    
