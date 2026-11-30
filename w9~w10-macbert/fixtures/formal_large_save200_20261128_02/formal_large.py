"""Dedicated large FP32 runner. Never calls the historical base training entry."""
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
              betas=[0.9, 0.999], clip=1.0, save_every=200, dtype='float32',
              attention='eager', tf32=False, selection='dev_accuracy_then_earlier_epoch')
DATA_HASH = dict(train='8d9d196cb8b86e53a6ccb9d2c0682844d973eebe089590b2c46388a03d63f639',
                 dev='d3cd41ed89b8f6196a76ebff2aa03d5ecf42edcd12942aa865d34f7e570af7c2')
REVISION = '1cf2677c782975600ce58e2961656b1b29eddbae'
LEGACY_500_MANIFEST_SHA256 = '3c28716e31aa82e36de99b1416e68ecb1641f1809d88f98f652cd29f722cf8de'
PREVIOUS_200_MANIFEST_SHA256 = '91421d14c3e46613d26589e78db90fbb35db90fb13f0b5772917ae35027a2b44'


def check_resume_identity(source, target):
    """Allow pinned packages' save/quota policy changes, with training/environment locked."""
    if source == target:
        return False
    interval = {LEGACY_500_MANIFEST_SHA256: 500, PREVIOUS_200_MANIFEST_SHA256: 200}.get(source.get('manifest_sha256'))
    expected_source = dict(target, recipe=dict(RECIPE, save_every=interval),
                           manifest_sha256=source.get('manifest_sha256'))
    if interval is None or target.get('recipe') != RECIPE or source != expected_source:
        raise ValueError('model/data/recipe/source/environment identity changed; refusing silent resume')
    return True


def should_checkpoint(step, *, epoch_end=False, stop=False):
    return step > 0 and (step % RECIPE['save_every'] == 0 or epoch_end or stop)


def check_drive_quota(free_gib, *, resume):
    """Account quota is supplied by the user; Drive FUSE disk_usage is not authoritative."""
    required = 5 if resume else 12
    if free_gib is None or not math.isfinite(free_gib) or free_gib < required:
        raise ValueError(f'account Drive free space must be manually verified and supplied as '
                         f'--drive-free-gib >= {required}; mounted disk_usage is not used')
    return required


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


def load_checkpoint(folder, model, optimizer, scheduler, identity, *, return_source_identity=False):
    verify_checkpoint(folder)
    # Only a locally produced, hash-verified checkpoint is accepted; no third-party pickle.
    state = torch.load(folder/'state.pt', map_location='cpu', weights_only=False)
    check_resume_identity(state['identity'], identity)
    model.load_state_dict(state['model'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    restore_rng(state['rng'])
    def equal(a, b):
        if isinstance(a, torch.Tensor):
            return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
        if isinstance(a, (tuple, list)):
            return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
        return a == b
    for label, loaded in [('model', model.state_dict()), ('optimizer', optimizer.state_dict()),
                          ('scheduler', scheduler.state_dict()), ('rng', rng_state())]:
        if not equal(state[label], loaded):
            raise ValueError(f'restored {label} differs from checkpoint')
    progress = state['progress']
    if scheduler.last_epoch != progress['global_step']:
        raise ValueError('scheduler/global_step mismatch')
    return (progress, state['identity']) if return_source_identity else progress


def validate_bundle(root):
    manifest = json.loads((root/'bundle_manifest.json').read_text(encoding='utf-8'))
    for name, item in manifest['files'].items():
        p = (root/name).resolve()
        if not p.is_relative_to(root.resolve()) or sha(p) != item['sha256']:
            raise ValueError(f'bundle mismatch: {name}')
    if manifest['recipe'] != RECIPE or any('test.txt' in n for n in manifest['files']):
        raise ValueError('recipe or test boundary mismatch')
    for split, count in [('train', 238766), ('dev', 8802)]:
        p = root/'data'/f'{split}.txt'
        if sha(p) != DATA_HASH[split]:
            raise ValueError(f'{split} hash mismatch')
        read_rows(p, count)
    return manifest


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle-root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--drive-free-gib', type=float,
                        help='Actual free GiB checked in the Google account storage page')
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--check-core', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--retry-incomplete', action='store_true')
    parser.add_argument('--stop-after-updates', type=int)
    parser.add_argument('--stop-after-epoch', type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    root = args.bundle_root.resolve()
    sys.path.insert(0, str(root))
    from student_step import train_one_update
    from formal_checks import check_core
    if args.check_core:
        print(json.dumps(check_core(train_one_update)))
        return
    manifest = validate_bundle(root)
    if args.validate_only:
        print('PACKAGE_VALIDATION_OK raw_train=238766 raw_dev=8802 test_included=False')
        return
    check_core(train_one_update)  # Fail before model allocation when student clipping is missing.
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no CPU large training fallback')
    if args.run_dir is None or args.model_dir is None:
        parser.error('run-dir and pinned model-dir required')
    run = args.run_dir.resolve()
    from formal_startup import run_state, prepare_new_run
    if args.resume and args.retry_incomplete:
        parser.error('resume and retry-incomplete are mutually exclusive')
    state = run_state(run)
    if args.resume and state != 'CHECKPOINT':
        raise ValueError('no valid complete checkpoint available to resume')
    if not args.resume and state == 'CHECKPOINT':
        raise ValueError('valid checkpoint exists; use --resume')
    drive = Path('/content/drive/MyDrive')
    if not drive.is_dir() or not run.is_relative_to(drive.resolve()):
        raise ValueError('formal run must persist on mounted MyDrive')
    if args.stop_after_updates is not None and args.stop_after_updates < 1:
        parser.error('stop-after-updates must be positive absolute global_step')
    check_drive_quota(args.drive_free_gib, resume=args.resume)
    import transformers
    from transformers import BertForSequenceClassification, BertTokenizer
    spec = json.loads((root/'model_spec.json').read_text())
    if spec['revision'] != REVISION or spec['repo'] != 'hfl/chinese-macbert-large':
        raise ValueError('large revision mismatch')
    for name, item in spec['files'].items():
        if sha(args.model_dir/name) != item['sha256']:
            raise ValueError(f'pretrained file mismatch: {name}')
    versions = dict(python=sys.version.split()[0], torch=torch.__version__,
                    transformers=transformers.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0))
    identity = dict(recipe=RECIPE, manifest_sha256=sha(root/'bundle_manifest.json'), versions=versions)
    random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = BertTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model, loading = BertForSequenceClassification.from_pretrained(args.model_dir, num_labels=2,
        local_files_only=True, attn_implementation='eager', output_loading_info=True)
    if (model.config.num_hidden_layers, model.config.hidden_size, model.config.num_attention_heads) != (24, 1024, 16):
        raise ValueError('not large')
    if set(loading['missing_keys']) != {'classifier.weight', 'classifier.bias'} or loading.get('mismatched_keys') or loading.get('error_msgs'):
        raise ValueError(f'unexpected model loading: {loading}')
    if any(not name.startswith('cls.') for name in loading['unexpected_keys']):
        raise ValueError('unexpected backbone weights')
    model = model.float().to('cuda')
    optimizer, scheduler = optimizer_schedule(model)
    def guard_step(opt, positional, keyword):
        norms = [p.grad.detach().norm(2) for p in model.parameters() if p.grad is not None]
        norm = torch.linalg.vector_norm(torch.stack(norms)) if norms else torch.tensor(float('nan'))
        if not bool(torch.isfinite(norm)) or float(norm) > 1.0001:
            raise RuntimeError('invalid or unclipped gradient before optimizer.step; checkpoint not advanced')
    optimizer.register_step_pre_hook(guard_step)
    if args.resume:
        resume_source = latest_folder(run)
        progress, source_identity = load_checkpoint(resume_source, model, optimizer, scheduler, identity,
                                                    return_source_identity=True)
        resume_step = progress['global_step']
        write_json(run/'last_restore.json', dict(status='EXACT_STATE_RESTORED',
                   checkpoint=resume_source.name, global_step=resume_step, progress=progress,
                   next_ids=(micro_ids(epoch_order(238766, progress['epoch']), progress['next_group'])
                             if progress['next_group'] < 3731 else 'epoch_boundary_evaluation'),
                   identity=identity, source_identity=source_identity))
        if source_identity != identity:
            migration = run/'policy_migrations'/('save200_' + uuid.uuid4().hex[:8])
            migration.mkdir(parents=True)
            shutil.copytree(root, migration/'provenance', ignore=shutil.ignore_patterns('__pycache__'))
            write_json(migration/'migration.json', dict(reason='user requested save200 and manual account quota',
                source_identity=source_identity, target_identity=identity,
                source_checkpoint=resume_source.name, source_marker_sha256=sha(resume_source/'VALID.json'),
                progress=progress, exact_state_restored=True,
                next_scheduled_save=(progress['global_step']//200+1)*200))
            print(f'RESUME_PACKAGE_MIGRATED save_every={source_identity["recipe"]["save_every"]}->200 '
                  f'restored_step={resume_step} '
                  'optimizer_scheduler_rng_data_preserved=True', flush=True)
    else:
        prepare_new_run(run, retry_incomplete=args.retry_incomplete)
        shutil.copytree(root, run/'provenance', ignore=shutil.ignore_patterns('__pycache__'))
        write_json(run/'identity.json', identity)
        write_json(run/'loading.json', loading)
        model.config.save_pretrained(run/'configuration')
        tokenizer.save_pretrained(run/'configuration')
        progress = dict(epoch=0, next_group=0, global_step=0, samples=0, best=None, history=[])
        resume_step = None
    if (not 0 <= progress['next_group'] <= 3731
            or progress['global_step'] != progress['epoch']*3731 + progress['next_group']
            or progress['samples'] != progress['epoch']*238766 + min(progress['next_group']*64, 238766)
            or len(progress['history']) != progress['epoch']):
        raise ValueError('training/data/evaluation progress invariant violated')
    if args.stop_after_updates is not None and progress['global_step'] >= args.stop_after_updates:
        print('REQUESTED_UPDATE_ALREADY_COMPLETE')
        return
    if args.stop_after_updates is None or args.stop_after_updates > 3:
        proof = run/'gpu_resume_acceptance.json'
        if not proof.exists():
            raise RuntimeError('GPU resume acceptance required: first stop at 2, fresh-process resume to 3')
        acceptance = json.loads(proof.read_text())
        if acceptance.get('status') != 'GPU_RESUME_OK':
            raise RuntimeError('GPU resume acceptance status must be GPU_RESUME_OK')
        check_resume_identity(acceptance['identity'], identity)
    train = read_rows(root/'data/train.txt', 238766)
    dev = read_rows(root/'data/dev.txt', 8802)
    if progress['epoch'] >= args.stop_after_epoch:
        print('REQUESTED_EPOCH_ALREADY_COMPLETE')
        return
    while progress['epoch'] < args.stop_after_epoch:
        epoch = progress['epoch']
        order = epoch_order(len(train), epoch)
        for group in range(progress['next_group'], 3731):
            ids = micro_ids(order, group)
            lr_used = optimizer.param_groups[0]['lr']
            resumed_first = resume_step is not None and progress['global_step'] == resume_step
            before = model.classifier.weight.detach().clone() if resumed_first else None
            started = time.monotonic()
            loss = train_one_update(model, [batch(train, part, tokenizer, 'cuda') for part in ids], optimizer)
            if not isinstance(loss, float) or not math.isfinite(loss):
                raise RuntimeError('nonfinite loss; resume last valid checkpoint for diagnosis')
            scheduler.step()
            resumed_changed = bool(not torch.equal(before, model.classifier.weight)) if resumed_first else None
            if resumed_first and lr_used > 0 and not resumed_changed:
                raise RuntimeError('resumed nonzero-LR update did not change classifier')
            progress.update(next_group=group+1, global_step=progress['global_step']+1,
                            samples=progress['samples']+sum(map(len, ids)))
            step = progress['global_step']
            if step % 10 == 0 or group == 3730:
                with (run/'updates.jsonl').open('a', encoding='utf-8') as f:
                    f.write(json.dumps(dict(step=step, epoch=epoch+1, group=group, loss=loss,
                        lr_used=lr_used, lr_next=optimizer.param_groups[0]['lr'], samples=progress['samples'],
                        seconds=time.monotonic()-started))+'\n')
                print(f'UPDATE {step}/11193 loss={loss:.6f} lr={lr_used:.8g}', flush=True)
            stop = args.stop_after_updates is not None and step >= args.stop_after_updates
            if should_checkpoint(step, epoch_end=group == 3730, stop=stop):
                save_checkpoint(run, model, optimizer, scheduler, progress, identity)
            if stop:
                if resumed_first and resume_step == 2 and step == 3 and resumed_changed:
                    write_json(run/'gpu_resume_acceptance.json', dict(status='GPU_RESUME_OK', identity=identity,
                        restored_step=2, continued_step=3, next_ids=ids, lr_used=lr_used,
                        classifier_changed=True, exact_state_restore=True, persistent_checkpoint_verified=True))
                print('PAUSED_AT_VALID_CHECKPOINT', flush=True)
                return
        # A crash during evaluation restarts evaluation from the saved training boundary.
        report = export_epoch(run, epoch, model, tokenizer, dev)
        progress['history'].append(dict(epoch=epoch+1, **report))
        if progress['best'] is None or report['accuracy'] > progress['best']['accuracy']:
            progress['best'] = dict(epoch=epoch+1, accuracy=report['accuracy'])
        progress.update(epoch=epoch+1, next_group=0)
        save_checkpoint(run, model, optimizer, scheduler, progress, identity)
        write_json(run/'status.json', dict(training_epochs=progress['epoch'], planned_epochs=3,
                   evaluation_epochs=len(progress['history']), understanding_verified=False,
                   best=progress['best'], history=progress['history']))
    print('REQUESTED_EPOCH_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
