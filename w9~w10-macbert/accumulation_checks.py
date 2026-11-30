"""梯度累积外围检查；不执行学生训练主体，不修改其实现。"""
import copy
import math
from types import SimpleNamespace


class UpdateObserver:
    def __init__(self, model, optimizer, batch_size, total_samples, watched_names, progress=None):
        import torch
        self.torch = torch
        self.model, self.optimizer = model, optimizer
        self.batch_size, self.total_samples = batch_size, total_samples
        if total_samples % batch_size:
            raise ValueError('本次检查只接收等大小、完整的更新组')
        self.expected_calls = total_samples // batch_size
        self.parameters = dict(model.named_parameters())
        expected = {id(p) for p in self.parameters.values() if p.requires_grad}
        actual = [p for group in optimizer.param_groups for p in group['params']]
        if len(actual) != len(expected) or {id(p) for p in actual} != expected:
            raise ValueError('优化器必须持有所有且不重复的待训练参数')
        self.before = {name: self.parameters[name].detach().clone() for name in watched_names}
        self.forward_count = self.backward_count = self.zero_count = self.step_count = 0
        self.losses, self.gradient_norms, self.changes = [], {}, {}
        self.progress = progress
        self.original_zero = optimizer.zero_grad
        self.had_zero_override = 'zero_grad' in optimizer.__dict__
        optimizer.zero_grad = self._zero
        self.handles = [model.register_forward_hook(self._forward),
                        optimizer.register_step_pre_hook(self._before_step),
                        optimizer.register_step_post_hook(self._after_step)]

    def _zero(self, *args, **kwargs):
        if self.forward_count or self.zero_count:
            raise AssertionError('完整更新开始时只能清梯度一次，不能在小批次之间清空')
        self.zero_count += 1
        return self.original_zero(*args, **kwargs)

    def _forward(self, module, inputs, output):
        torch = self.torch
        if not module.training or self.zero_count != 1 or self.step_count:
            raise AssertionError('训练模式、清梯度或更新位置错误')
        if self.forward_count >= self.expected_calls:
            raise AssertionError('前向次数超出本组小批次数量')
        if output.logits.shape != (self.batch_size, 2) or not torch.isfinite(output.logits).all():
            raise AssertionError('logits应是有限的[B,2]')
        if output.loss.ndim != 0 or not output.loss.requires_grad or not torch.isfinite(output.loss):
            raise AssertionError('loss必须是保留梯度的有限标量')
        self.forward_count += 1
        self.losses.append(float(output.loss.detach()))
        self.handles.append(output.loss.register_hook(self._backward))

    def _backward(self, gradient):
        expected = self.batch_size / self.total_samples
        if gradient.numel() != 1 or not math.isclose(float(gradient), expected, rel_tol=1e-6):
            raise AssertionError('小批次loss的反向缩放与整组平均不一致')
        self.backward_count += 1
        if self.backward_count > self.forward_count or self.step_count:
            raise AssertionError('反向传播次数或顺序错误')
        if self.progress:
            self.progress(self.backward_count * self.batch_size, self.total_samples)

    def _before_step(self, optimizer, args, kwargs):
        torch = self.torch
        if (self.zero_count, self.forward_count, self.backward_count, self.step_count) != (
                1, self.expected_calls, self.expected_calls, 0):
            raise AssertionError('必须累计完整组的所有前向和反向后，才更新一次')
        for name, initial in self.before.items():
            parameter = self.parameters[name]
            if not torch.equal(parameter.detach(), initial):
                raise AssertionError('统一step前参数已改变')
            gradient = parameter.grad
            if gradient is None or not torch.isfinite(gradient).all() or gradient.norm().item() <= 0:
                raise AssertionError(f'未发现有限非零梯度：{name}')
            self.gradient_norms[name] = gradient.norm().item()

    def _after_step(self, optimizer, args, kwargs):
        self.step_count += 1
        for name, initial in self.before.items():
            delta = (self.parameters[name].detach() - initial).abs().max().item()
            if not math.isfinite(delta) or delta <= 0:
                raise AssertionError(f'更新后被监测参数没有变化：{name}')
            self.changes[name] = delta

    def finish(self, result):
        if (self.zero_count, self.forward_count, self.backward_count, self.step_count) != (
                1, self.expected_calls, self.expected_calls, 1):
            raise AssertionError('本组清梯度、前向、反向、step的计数不符')
        mean = sum(self.losses) / len(self.losses)
        if not isinstance(result, float) or not math.isfinite(result) or not math.isclose(result, mean, rel_tol=1e-6, abs_tol=1e-8):
            raise AssertionError('返回值应为本组平均loss的Python浮点数')
        return {'zero_grad_count': self.zero_count, 'forward_count': self.forward_count,
                'backward_count': self.backward_count, 'optimizer_step_count': self.step_count,
                'samples': self.total_samples, 'returned_mean_loss': result,
                'selected_gradient_norms': self.gradient_norms,
                'selected_parameter_max_changes': self.changes}

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        if self.had_zero_override:
            self.optimizer.zero_grad = self.original_zero
        else:
            self.optimizer.__dict__.pop('zero_grad', None)


def check_student_update(train_one_update):
    """无dropout微型模型：累积梯度/更新与直接64条均值基准比较。"""
    import torch

    class TinyClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.classifier = torch.nn.Linear(5, 2, dtype=torch.float64)

        def forward(self, input_ids, labels):
            logits = self.classifier(input_ids)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            return SimpleNamespace(loss=loss, logits=logits)

    torch.manual_seed(42)
    initial = TinyClassifier()
    features = torch.randn(64, 5, dtype=torch.float64)
    labels = (features[:, 0] + features[:, 1] > 0).long()
    reference = copy.deepcopy(initial)
    opt_ref = torch.optim.SGD(reference.parameters(), lr=0.05)
    reference.train()
    opt_ref.zero_grad(set_to_none=True)
    expected_loss = reference(input_ids=features, labels=labels).loss
    expected_loss.backward()
    expected_gradients = {n: p.grad.detach().clone() for n, p in reference.named_parameters()}
    opt_ref.step()
    checks = []
    for batch_size in (1, 2, 4, 8, 32, 64):
        model = copy.deepcopy(initial)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        # 故意留下旧梯度，验证学生函数确实在本组开始清理。
        for parameter in model.parameters():
            parameter.grad = torch.ones_like(parameter)
        batches = [{'input_ids': features[i:i+batch_size], 'labels': labels[i:i+batch_size]}
                   for i in range(0, 64, batch_size)]
        observer = UpdateObserver(model, optimizer, batch_size, 64, list(dict(model.named_parameters())))
        try:
            result = train_one_update(model, batches, optimizer)
            observation = observer.finish(result)
            error = 0.0
            for name, parameter in model.named_parameters():
                expected_parameter = dict(reference.named_parameters())[name]
                torch.testing.assert_close(parameter.grad, expected_gradients[name], rtol=1e-10, atol=1e-12)
                torch.testing.assert_close(parameter, expected_parameter, rtol=1e-10, atol=1e-12)
                error = max(error, (parameter.grad - expected_gradients[name]).abs().max().item())
            if not math.isclose(result, expected_loss.item(), rel_tol=1e-12, abs_tol=1e-12):
                raise AssertionError('返回平均loss与64条基准不一致')
            checks.append({'micro_batch_size': batch_size, 'max_gradient_error': error, **observation})
        finally:
            observer.close()
    return {'status': 'ACCUMULATION_CORE_OK', 'cases': len(checks), 'checks': checks,
            'scope': 'nonempty equal-size microbatches totaling64; unequal tail batches not covered'}
