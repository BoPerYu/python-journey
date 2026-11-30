"""本人W10核心：把已经会的一步训练，串成一个完整epoch。"""


def train_one_epoch(model, train_batches, optimizer, make_observer, train_step):
    """按给定顺序训练所有批次，返回每批的记录列表。

    输入：
      model / optimizer：外围已创建；整轮共用，不在循环中重新创建。
      train_batches：非空列表，每项为一个batch字典。
        真模型的input_ids等为[B,L]，labels为[B]；最后一批B可能较小。
      make_observer：外围函数，调用make_observer(实际B)得到本批新检查器。
      train_step：已完成的W9函数train_one_step，通过参数传入。

    输出：
      一个列表；每批恰好一条字典，顺序与输入一致，字段如下：
        batch_size：本批labels的元素数。
        loss：本批outputs.loss.item()得到的Python数值，仅用于记录。
        observation：本批observer.finish(outputs)返回的检查记录。

    不变量：
      每个batch恰好交给train_step一次，共用传入的model和optimizer。
      每批新建observer，因为它保存的是这一步开始时的参数副本。
      本函数不访问dev/test，不手写反向或step；它们已在train_step中。
      不提前return漏掉后续批次；不把loss的普通数字拿去反向。

    今天只填此函数。建议先写清循环中每个变量的含义，再写调用。
    提示顺序：准备记录容器；逐批取得实际B；建立本批observer；
      调用传入的train_step；finish本批检查；保存三字段；整轮结束返回。
    observer.close()可在finally中确保异常路径也释放检查回调。
    """
    B=len(train_batches)
    records=list()
    for i in range(B):
        observer=make_observer(len(train_batches[i].labels))
        batch=train_batches[i]
        outputs=train_step(model,batch,optimizer,observer)
        record={
            "batch_size":1,
            "loss":outputs.loss.item(),
            "observation":observer.finish(outputs)
        }
        records.append(record)
    return records

