"""用微小批次检查本人循环：可选每批1条，或2条+1条；不加载MacBERT或原始数据。"""
from pathlib import Path
import argparse
import ast
import inspect
import math
import sys
import textwrap
from types import SimpleNamespace

from student_epoch import train_one_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-size', type=int, choices=(1, 2), default=2,
                        help='仅决定微小检查的每批样本数，不修改正式实验配置')
    args = parser.parse_args()
    source = ast.parse(textwrap.dedent(inspect.getsource(train_one_epoch)))
    body = source.body[0].body
    if len(body) == 2 and isinstance(body[-1], ast.Raise):
        print('STUDENT_TODO: 尚未填写student_epoch.py；未加载torch或训练模型。')
        return 2
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from experiment import StepObserver
    from student_step import train_one_step

    class TinyClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(3, 2)

        def forward(self, input_ids, labels):
            logits = self.linear(input_ids.float())
            return SimpleNamespace(logits=logits, loss=torch.nn.functional.cross_entropy(logits, labels))

    torch.manual_seed(42)
    torch.set_num_threads(1)
    model = TinyClassifier()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.0)
    all_inputs = torch.tensor([[1,2,3], [4,1,2], [2,3,1]])
    all_labels = torch.tensor([0,1,1])
    batches = [{'input_ids': all_inputs[start:start+args.batch_size].clone(),
                'labels': all_labels[start:start+args.batch_size].clone()}
               for start in range(0, len(all_labels), args.batch_size)]
    expected_sizes = [len(batch['labels']) for batch in batches]
    snapshots = [{k:v.clone() for k,v in b.items()} for b in batches]
    calls, observers = [], []

    def make_observer(batch_size):
        observer = StepObserver(model, optimizer, ['linear.weight', 'linear.bias'], batch_size)
        observers.append(observer)
        return observer

    def traced_step(given_model, batch, given_optimizer, observe):
        assert given_model is model and given_optimizer is optimizer, '不得替换模型或优化器'
        calls.append(id(batch))
        return train_one_step(given_model, batch, given_optimizer, observe)

    try:
        print(f'CHECK_INPUT type=list batches={len(batches)} sizes={expected_sizes}', flush=True)
        records = train_one_epoch(model, batches, optimizer, make_observer, traced_step)
        assert calls == [id(b) for b in batches], '每批必须按给定顺序执行一次'
        assert len(observers) == len(batches) and len({id(o) for o in observers}) == len(batches), '每批必须使用新observer'
        assert isinstance(records, list) and len(records) == len(batches), '每批须有一条记录'
        assert [r['batch_size'] for r in records] == expected_sizes, '记录中的B须等于实际labels数量，不能写死'
        for record, observer in zip(records, observers):
            assert isinstance(record['loss'], (int, float)) and math.isfinite(record['loss'])
            observation = record['observation']
            assert (observation['forward_count'], observation['backward_count'], observation['optimizer_step_count']) == (1,1,1)
            assert observation['stages'] == observer.stages, '记录须来自本批实际检查器'
            assert not observer.handles, '本批检查完须释放回调'
        assert all(torch.equal(b[k], saved[k]) for b,saved in zip(batches,snapshots) for k in b), '不能修改输入'
        sizes_text = '[' + ','.join(str(size) for size in expected_sizes) + ']'
        print(f'EPOCH_LOOP_OK batches={len(batches)} samples=3 sizes={sizes_text} updates={len(batches)}')
        print('微小模型检查通过；尚未执行MacBERT正式epoch。')
    finally:
        for observer in observers:
            observer.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
