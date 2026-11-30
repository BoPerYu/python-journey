"""Peripheral behavioral checks; never edits or substitutes the student's update."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import argparse
import json
import random
import subprocess
import sys
import tempfile

import torch
from formal_large import (RECIPE, epoch_order, micro_ids, optimizer_schedule, rng_state,
                          save_checkpoint, load_checkpoint, latest_folder, write_json, evaluate)


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = torch.nn.Linear(3, 2)
        self.dropout = torch.nn.Dropout(0.2)

    def forward(self, input_ids, labels):
        logits = self.classifier(self.dropout(input_ids.float()))
        return SimpleNamespace(logits=logits, loss=torch.nn.functional.cross_entropy(logits, labels))


def check_core(update):
    """Use deliberately large gradients; observe library call order and norm at optimizer.step."""
    torch.manual_seed(19)
    model = Tiny()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    inputs = dict(input_ids=torch.tensor([[100., -200., 300.], [-300., 200., 100.]]),
                  labels=torch.tensor([1, 0]))
    events, norms, before = [], [], []
    clip_api, original_step, original_zero = torch.nn.utils.clip_grad_norm_, optimizer.step, optimizer.zero_grad
    model.register_forward_hook(lambda *a: events.append('forward'))
    def clip(*args, **kwargs):
        events.append('clip')
        value = clip_api(*args, **kwargs)
        before.append(float(value))
        return value
    def step(*args, **kwargs):
        events.append('step')
        norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in model.parameters()]))
        norms.append(float(norm))
        return original_step(*args, **kwargs)
    def zero(*args, **kwargs):
        events.append('zero')
        return original_zero(*args, **kwargs)
    with patch('torch.nn.utils.clip_grad_norm_', side_effect=clip), patch.object(optimizer, 'step', step), patch.object(optimizer, 'zero_grad', zero):
        loss = update(model, [inputs, inputs], optimizer)
    expected = ['zero', 'forward', 'forward', 'clip', 'step']
    if events != expected or len(before) != 1 or before[0] <= 1 or not 0.9999 <= norms[0] <= 1.00001:
        raise AssertionError(f'CORE_CLIP_REQUIRED: expected {expected}; got {events}; gradient_norm_at_step={norms}')
    if not isinstance(loss, float) or not torch.isfinite(torch.tensor(loss)):
        raise AssertionError('finite Python float loss required')
    return dict(status='CORE_CLIP_OK', events=events, norm_before=before[0], norm_at_step=norms[0])


def tiny_worker(mode, output, core_root):
    sys.path.insert(0, str(core_root))
    from student_step import train_one_update
    random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    model = Tiny()
    optimizer, scheduler = optimizer_schedule(model)
    identity = dict(test='tiny-only', recipe=RECIPE)
    progress = dict(global_step=0, next_group=0, epoch=0, samples=0)
    output.mkdir(parents=True, exist_ok=True)
    if mode == 'resume':
        progress = load_checkpoint(latest_folder(output), model, optimizer, scheduler, identity)
    stop = 2 if mode == 'part' else 5
    for step in range(progress['global_step'], stop):
        rows = dict(input_ids=torch.randn(2, 3), labels=torch.tensor([step % 2, 1]))
        train_one_update(model, [rows, rows], optimizer)
        scheduler.step()
        progress.update(global_step=step+1, next_group=step+1, samples=(step+1)*4)
    save_checkpoint(output, model, optimizer, scheduler, progress, identity)
    # Next data RNG and next permutation group, without consuming the checkpoint state.
    torch.save(dict(rng=rng_state(), next_tensor=torch.randn(2, 3),
                    next_ids=micro_ids(epoch_order(238766, 0), progress['next_group'])), output/'next.pt')


def assert_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b), 'tensor mismatch'
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_equal(x, y)
    else:
        assert a == b, (a, b)


def run_checks(core_root, report_path):
    order = epoch_order(238766, 0)
    groups = [micro_ids(order, i) for i in range(3731)]
    flattened = [j for g in groups for m in g for j in m]
    assert len(flattened) == len(set(flattened)) == 238766
    assert sorted(flattened) == list(range(238766))
    assert len(groups[-1]) == 23 and all(len(m) == 2 for m in groups[-1])
    assert order == epoch_order(238766, 0) and order != epoch_order(238766, 1)
    model = Tiny()
    optimizer, scheduler = optimizer_schedule(model)
    assert optimizer.param_groups[0]['lr'] == 0
    assert optimizer.defaults['eps'] == 1e-6 and optimizer.defaults['betas'] == (0.9, 0.999)
    assert optimizer.param_groups[0]['weight_decay'] == 0.01
    assert optimizer.param_groups[1]['weight_decay'] == 0.0
    assert model.classifier.bias is optimizer.param_groups[1]['params'][0]
    for i in range(11193):
        optimizer.step()
        scheduler.step()
        if i+1 == 1119:
            assert optimizer.param_groups[0]['lr'] == 2e-5
    assert optimizer.param_groups[0]['lr'] == 0
    report = dict(group_coverage='PASS', tail='46 samples / 23 micro2 / one update',
                  lr_boundaries='PASS 0 / step1119=2e-5 / step11193=0',
                  large_gpu_resume='NOT_RUN', real_training='NOT_RUN', dev_evaluation='NOT_RUN',
                  student_understanding='NOT_VERIFIED')
    with tempfile.TemporaryDirectory(prefix='macbert_resume_') as tmp:
        root = Path(tmp)
        class FixedModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(1))
            def forward(self, input_ids):
                return SimpleNamespace(logits=torch.nn.functional.one_hot(input_ids[:, 0], 2).float())
        def fixed_tokenizer(a, b, **kwargs):
            return dict(input_ids=torch.tensor([[int(x)] for x in a]))
        metrics = evaluate(FixedModel(), fixed_tokenizer,
            [(1, '0', 'x', 0), (2, '1', 'x', 0), (3, '1', 'x', 1), (4, '1', 'x', 1)], root/'eval')
        assert metrics['confusion_matrix'] == [[1, 1], [0, 2]]
        assert metrics['accuracy'] == 0.75 and abs(metrics['macro_f1']-11/15) < 1e-12
        assert (root/'eval/predictions.csv').read_bytes().startswith(b'\xef\xbb\xbf')
        report['fixed_dev_metrics_and_bom_csv'] = 'PASS synthetic four-row check; not real dev'
        for mode, directory in [('full', 'full'), ('part', 'split'), ('resume', 'split')]:
            subprocess.run([sys.executable, __file__, '--worker', mode, '--output', str(root/directory),
                            '--core-root', str(core_root)], check=True)
        a = torch.load(latest_folder(root/'full')/'state.pt', weights_only=False)
        b = torch.load(latest_folder(root/'split')/'state.pt', weights_only=False)
        assert_equal(a, b)
        assert_equal(torch.load(root/'full/next.pt', weights_only=False), torch.load(root/'split/next.pt', weights_only=False))
        assert a['optimizer']['state'], 'empty Adam state'
        assert any(torch.count_nonzero(v['exp_avg']) > 0 for v in a['optimizer']['state'].values())
        model = Tiny()
        optimizer, scheduler = optimizer_schedule(model)
        try:
            load_checkpoint(latest_folder(root/'full'), model, optimizer, scheduler, {'test': 'changed_identity'})
        except ValueError:
            report['identity_change_rejected'] = True
        else:
            raise AssertionError('identity mismatch accepted')
        # Corruption rejection must occur before deserialization.
        path = latest_folder(root/'split')/'state.pt'
        with path.open('ab') as f:
            f.write(b'corrupt')
        try:
            latest_folder(root/'split')
        except ValueError:
            report['corruption_rejected'] = True
        else:
            raise AssertionError('corruption accepted')
        report['tiny_fresh_process_resume'] = 'PASS bitwise model/Adam/scheduler/RNG/progress/next_inputs'
    sys.path.insert(0, str(core_root))
    from student_step import train_one_update
    try:
        report['student_core'] = check_core(train_one_update)
    except AssertionError as exc:
        report['student_core'] = dict(status='BLOCKED_MISSING_CLIP', detail=str(exc))
    write_json(report_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--worker', choices=('full', 'part', 'resume'))
    p.add_argument('--output', type=Path)
    p.add_argument('--core-root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--report', type=Path)
    a = p.parse_args()
    if a.worker:
        tiny_worker(a.worker, a.output, a.core_root)
    else:
        if a.report is None:
            p.error('--report required')
        run_checks(a.core_root, a.report)
