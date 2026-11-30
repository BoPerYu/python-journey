"""Peripheral clip check; the student update remains unmodified."""

from types import SimpleNamespace
from unittest.mock import patch
import torch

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
