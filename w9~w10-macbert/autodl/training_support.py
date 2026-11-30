"""AutoDL shared support, mechanically reused from the validated Colab peripheral helpers."""

from pathlib import Path

import argparse

import csv

import hashlib

import json

import math

import os

import random

import shutil

import sys

import time

import uuid

import torch

RECIPE = dict(seed=42, epochs=3, rows=238766, dev_rows=8802, length=128,
              micro=8, effective=64, updates_per_epoch=3731, total_updates=11193,
              warmup=1119, lr=2e-5, weight_decay=0.01, eps=1e-6,
              betas=[0.9, 0.999], clip=1.0, save_every=500, dtype='float32',
              attention='eager', tf32=False, selection='dev_accuracy_then_earlier_epoch')

DATA_HASH = dict(train='8d9d196cb8b86e53a6ccb9d2c0682844d973eebe089590b2c46388a03d63f639',
                 dev='d3cd41ed89b8f6196a76ebff2aa03d5ecf42edcd12942aa865d34f7e570af7c2')

REVISION = '1cf2677c782975600ce58e2961656b1b29eddbae'

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def json_default(obj):
    """Transformers loading reports can contain sets; retain values without mutating the report."""
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=lambda value: (type(value).__name__, str(value)))
    raise TypeError(f'Object of type {type(obj).__name__} is not JSON serializable')

def write_json(path, obj):
    serialized = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False,
                            default=json_default) + '\n'
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(serialized, encoding='utf-8')
    os.replace(temp, path)

def read_rows(path, count):
    rows = []
    with Path(path).open(encoding='utf-8-sig') as f:
        for n, line in enumerate(f, 1):
            fields = line.rstrip('\r\n').split('\t')
            if len(fields) != 3 or fields[2] not in ('0', '1') or not all(fields[:2]):
                raise ValueError(f'{path}:{n}: invalid row')
            rows.append((n, fields[0], fields[1], int(fields[2])))
    if len(rows) != count:
        raise ValueError('raw row count mismatch')
    return rows

def epoch_order(count, epoch):
    ids = list(range(count))
    random.Random(RECIPE['seed'] + epoch).shuffle(ids)
    return ids

def micro_ids(order, group):
    ids = order[group*64:(group+1)*64]
    if not ids:
        raise ValueError('empty update')
    micro = 8 if len(ids) == 64 else 2
    if len(ids) % micro:
        raise ValueError('unequal tail microbatches')
    return [ids[i:i+micro] for i in range(0, len(ids), micro)]

def optimizer_schedule(model):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if name.endswith('bias') or 'LayerNorm.weight' in name else decay).append(p)
    optimizer = torch.optim.AdamW([
        dict(params=decay, weight_decay=0.01), dict(params=no_decay, weight_decay=0.0)],
        lr=2e-5, betas=(0.9, 0.999), eps=1e-6, foreach=False)
    def factor(step):
        return step / 1119 if step < 1119 else max(0.0, (11193-step)/(11193-1119))
    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, factor)

def rng_state():
    return dict(python=random.getstate(), cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])

def restore_rng(state):
    random.setstate(state['python'])
    torch.set_rng_state(state['cpu'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])

def verify_checkpoint(folder):
    marker = json.loads((folder/'VALID.json').read_text(encoding='utf-8'))
    for name, digest in marker['files'].items():
        if sha(folder/name) != digest:
            raise ValueError(f'corrupt checkpoint: {name}')
    return marker

def save_checkpoint(run, model, optimizer, scheduler, progress, identity):
    """New immutable directory; publish latest only after persistent readback hash verification."""
    started = time.monotonic()
    name = f'checkpoint_{progress["global_step"]:06d}_{uuid.uuid4().hex[:8]}'
    folder = run/name
    folder.mkdir()
    payload = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                   scheduler=scheduler.state_dict(), progress=progress.copy(),
                   rng=rng_state(), identity=identity)
    target = folder/'state.pt'
    with target.open('wb') as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    expected = sha(target)
    # Independent readback before committing the valid marker.
    if sha(target) != expected:
        raise IOError('checkpoint readback failed')
    write_json(folder/'VALID.json', dict(files={'state.pt': expected}, progress=progress))
    verify_checkpoint(folder)
    old_pointer = run/'latest.json'
    old = json.loads(old_pointer.read_text())['directory'] if old_pointer.exists() else None
    write_json(old_pointer, dict(directory=name, marker_sha256=sha(folder/'VALID.json')))
    # Keep predecessor until the new checkpoint is verified and latest is published.
    if old and old != name and Path(old).name == old and old.startswith('checkpoint_'):
        old_folder = run/old
        if old_folder.resolve().is_relative_to(run.resolve()) and old_folder.is_dir():
            shutil.rmtree(old_folder)
    print(f'CHECKPOINT_VALID step={progress["global_step"]} seconds={time.monotonic()-started:.2f}', flush=True)
    return folder

def latest_folder(run):
    pointer = json.loads((run/'latest.json').read_text())
    name = pointer['directory']
    if Path(name).name != name:
        raise ValueError('invalid checkpoint path')
    folder = run/name
    if sha(folder/'VALID.json') != pointer['marker_sha256']:
        raise ValueError('latest marker mismatch')
    verify_checkpoint(folder)
    return folder

def batch(rows, ids, tokenizer, device):
    selected = [rows[i] for i in ids]
    values = tokenizer([r[1] for r in selected], [r[2] for r in selected],
                       max_length=128, truncation='longest_first', padding='max_length', return_tensors='pt')
    values['labels'] = torch.tensor([r[3] for r in selected], dtype=torch.long)
    return {k: v.to(device) for k, v in values.items()}

def evaluate(model, tokenizer, rows, folder):
    folder.mkdir(parents=True, exist_ok=True)
    predictions, labels = [], []
    model.eval()
    device = next(model.parameters()).device
    with torch.inference_mode():
        for start in range(0, len(rows), 8):
            inputs = batch(rows, range(start, min(start+8, len(rows))), tokenizer, device)
            gold = inputs.pop('labels')
            predictions.extend(model(**inputs).logits.argmax(-1).cpu().tolist())
            labels.extend(gold.cpu().tolist())
    confusion = [[sum(a == i and b == j for a, b in zip(labels, predictions)) for j in range(2)] for i in range(2)]
    f1 = []
    for i in range(2):
        tp = confusion[i][i]
        denom = 2*tp + confusion[i][1-i] + confusion[1-i][i]
        f1.append(2*tp/denom if denom else 0.0)
    report = dict(rows=len(rows), accuracy=sum(a == b for a, b in zip(labels, predictions))/len(rows),
                  macro_f1=sum(f1)/2, confusion_matrix=confusion, rule='argmax, ties class0')
    with (folder/'predictions.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['source_line_1based', 'text_a', 'text_b', 'label', 'prediction'])
        writer.writerows([*row, pred] for row, pred in zip(rows, predictions))
    write_json(folder/'metrics.json', report)
    return report

def export_epoch(run, epoch, model, tokenizer, dev):
    final = run/f'epoch_{epoch+1}'
    if final.exists():
        marker = json.loads((final/'EXPORT_VALID.json').read_text())
        for name, digest in marker['files'].items():
            if sha(final/name) != digest:
                raise ValueError('epoch export corruption')
        return json.loads((final/'metrics.json').read_text())
    temp = run/f'export_pending_{uuid.uuid4().hex[:8]}'
    report = evaluate(model, tokenizer, dev, temp)
    model.save_pretrained(temp/'model', safe_serialization=True)
    tokenizer.save_pretrained(temp/'model')
    files = {p.relative_to(temp).as_posix(): sha(p) for p in temp.rglob('*') if p.is_file()}
    write_json(temp/'EXPORT_VALID.json', dict(files=files))
    os.replace(temp, final)
    return report
