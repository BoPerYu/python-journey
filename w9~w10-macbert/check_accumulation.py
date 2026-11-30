"""微型无dropout网络：核对本人梯度累积与整批64的数值等价性。"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import numbers
import sys
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        default=ROOT / 'artifacts/w10/accumulation_check_20261126_01')
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if not out.is_relative_to((ROOT / 'artifacts').resolve()):
        parser.error('检查记录必须位于本项目artifacts内')
    out.mkdir(parents=True, exist_ok=False)
    core = ROOT / 'student_step.py'
    core_hash = hashlib.sha256(core.read_bytes()).hexdigest()
    report = {'status': 'STARTED', 'student_step_sha256': core_hash,
              'scope': 'toy gradient equivalence, equal nonempty microbatches totalling64',
              'real_macbert_loaded': False, 'tail_batch_verified': False, 'cases': []}

    def save():
        (out / 'check_report.json').write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')

    save()
    try:
        print('IMPORTING_TORCH_FOR_TINY_MODEL_CHECK', flush=True)
        import torch
        from student_step import train_one_update
        torch.set_num_threads(1)
        torch.manual_seed(42)

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = torch.nn.Linear(5, 7)
                self.classifier = torch.nn.Linear(7, 2)
                self.forward_calls = self.backward_calls = 0

            def forward(self, inputs, labels):
                if not self.training:
                    raise AssertionError('学生函数须设置model.train()')
                self.forward_calls += 1
                logits = self.classifier(torch.tanh(self.backbone(inputs)))
                loss = torch.nn.functional.cross_entropy(logits, labels)

                def mark_backward(gradient):
                    self.backward_calls += 1

                loss.register_hook(mark_backward)
                return SimpleNamespace(logits=logits, loss=loss)

        class CountingSGD(torch.optim.SGD):
            def __init__(self, parameters):
                super().__init__(parameters, lr=0.1, momentum=0.8)
                self.zero_calls = self.step_calls = 0
                self.gradient_snapshots = []

            def zero_grad(self, *args, **kwargs):
                self.zero_calls += 1
                return super().zero_grad(*args, **kwargs)

            def step(self, *args, **kwargs):
                self.step_calls += 1
                snapshot = []
                for group in self.param_groups:
                    for parameter in group['params']:
                        gradient = parameter.grad
                        if gradient is None or not torch.isfinite(gradient).all() or gradient.norm() <= 0:
                            raise AssertionError('主干和分类头均须得到有效非零梯度')
                        snapshot.append(gradient.detach().clone())
                self.gradient_snapshots.append(snapshot)
                return super().step(*args, **kwargs)

        initial = TinyModel().state_dict()
        groups = [{'inputs': torch.randn(64, 5), 'labels': torch.randint(0, 2, (64,))}
                  for _ in range(2)]
        for micro_size in (2, 4, 8, 32):
            reference, student = TinyModel(), TinyModel()
            reference.load_state_dict(initial)
            student.load_state_dict(initial)
            ref_optimizer = CountingSGD(reference.parameters())
            optimizer = CountingSGD(student.parameters())
            case = {'micro_batch_size': micro_size, 'microbatches_per_update': 64 // micro_size,
                    'effective_batch_size': 64, 'updates': [], 'gradient_equivalence': False}
            report['cases'].append(case)
            for index, full_batch in enumerate(groups):
                reference.train()
                ref_optimizer.zero_grad(set_to_none=True)
                expected = reference(**full_batch)
                expected_mean = expected.loss.item()
                expected.loss.backward()
                ref_optimizer.step()
                micro_batches = [{name: value[offset:offset + micro_size]
                                  for name, value in full_batch.items()}
                                 for offset in range(0, 64, micro_size)]
                student.eval()
                forward_before, backward_before = student.forward_calls, student.backward_calls
                returned = train_one_update(student, micro_batches, optimizer)
                assert optimizer.zero_calls == index + 1, '每个完整更新只清梯度一次'
                assert optimizer.step_calls == index + 1, '每个完整更新只step一次'
                assert student.forward_calls - forward_before == len(micro_batches), '每个小批次前向一次'
                assert student.backward_calls - backward_before == len(micro_batches), '每个小批次反向一次'
                grad_error = param_error = 0.0
                for actual, target in zip(optimizer.gradient_snapshots[-1], ref_optimizer.gradient_snapshots[-1]):
                    torch.testing.assert_close(actual, target, rtol=1e-5, atol=1e-7)
                    grad_error = max(grad_error, (actual - target).abs().max().item())
                for actual, target in zip(student.parameters(), reference.parameters()):
                    torch.testing.assert_close(actual, target, rtol=1e-5, atol=1e-7)
                    param_error = max(param_error, (actual - target).abs().max().item())
                numeric_return = isinstance(returned, numbers.Real) and not isinstance(returned, bool)
                return_ok = numeric_return and math.isclose(float(returned), expected_mean, rel_tol=1e-5, abs_tol=1e-7)
                record = {'update_1based': index + 1, 'max_gradient_error': grad_error,
                          'max_parameter_error': param_error, 'reference_mean_loss': expected_mean,
                          'return_type': type(returned).__name__, 'mean_loss_return_contract_ok': return_ok}
                if hasattr(returned, 'loss'):
                    record['returned_outputs_loss'] = returned.loss.item()
                elif numeric_return:
                    record['returned_numeric_loss'] = float(returned)
                case['updates'].append(record)
            case['gradient_equivalence'] = True
            case['return_contract_ok'] = all(x['mean_loss_return_contract_ok'] for x in case['updates'])
            print(f'GRADIENT_OK micro_batch={micro_size} complete_updates=2 '
                  f'return_contract={case["return_contract_ok"]}', flush=True)
            save()
        if hashlib.sha256(core.read_bytes()).hexdigest() != core_hash:
            raise AssertionError('检查期间学生源码发生变化')
        complete = all(x['return_contract_ok'] for x in report['cases'])
        report.update(status='ACCUMULATION_CHECK_OK' if complete else
                      'GRADIENT_CHECK_OK_RETURN_CONTRACT_PENDING',
                      gradient_cases_passed=len(report['cases']), student_core_unchanged=True)
        save()
        print(report['status'], flush=True)
        print('OUTPUT=' + str(out), flush=True)
    except BaseException as error:
        report.update(status='FAILED', error_type=type(error).__name__, error=str(error))
        save()
        raise


if __name__ == '__main__':
    main()
