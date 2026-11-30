"""MacBERT-large AutoDL entry. Import a verified Colab run, probe in fresh processes, then resume."""
from pathlib import Path
from contextlib import contextmanager
import argparse
import gc
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import uuid

import torch
import training_support as s

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
DEFAULT_RUN = WORKSPACE/'runs/large_seed42_20261127_102047_autodl'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def tree_equal(a, b, label='state'):
    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor) or a.dtype != b.dtype or not torch.equal(a.cpu(), b.cpu()):
            raise ValueError(f'{label}: restored tensor differs')
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError(f'{label}: keys differ')
        for key in a:
            tree_equal(a[key], b[key], f'{label}.{key}')
    elif isinstance(a, (tuple, list)):
        if len(a) != len(b):
            raise ValueError(f'{label}: length differs')
        for index, (x, y) in enumerate(zip(a, b)):
            tree_equal(x, y, f'{label}[{index}]')
    elif a != b:
        raise ValueError(f'{label}: value differs')


def validate_progress(progress):
    epoch, group, step = progress['epoch'], progress['next_group'], progress['global_step']
    if (not 0 <= epoch <= 3 or not 0 <= group <= 3731 or step > 11193
            or step != epoch*3731+group
            or progress['samples'] != epoch*238766+min(group*64, 238766)
            or len(progress['history']) != epoch):
        raise ValueError('checkpoint data/epoch/update/history progress is inconsistent')


def validate_bundle():
    manifest = read_json(ROOT/'bundle_manifest.json')
    if manifest['recipe'] != s.RECIPE or s.RECIPE['save_every'] != 500:
        raise ValueError('AutoDL recipe must use 500-update checkpoints')
    for name, item in manifest['files'].items():
        path = (ROOT/name).resolve()
        if not path.is_relative_to(ROOT.resolve()) or s.sha(path) != item['sha256']:
            raise ValueError(f'bundle fingerprint mismatch: {name}')
    for split, count in [('train', 238766), ('dev', 8802)]:
        path = ROOT/'data'/f'{split}.txt'
        if s.sha(path) != s.DATA_HASH[split]:
            raise ValueError(f'original {split} changed')
        s.read_rows(path, count)
    spec = read_json(ROOT/'model_spec.json')
    if spec['repo'] != 'hfl/chinese-macbert-large' or spec['revision'] != s.REVISION:
        raise ValueError('wrong pretrained model revision')
    print('BUNDLE_OK large/train238766/dev8802/core/model_hashes save_every=500', flush=True)
    return manifest


def environment(require_gpu=True):
    import transformers
    major_minor = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2])
    if sys.version_info < (3, 11) or major_minor < (2, 6) or transformers.__version__ != '5.22.1':
        raise RuntimeError('need Python>=3.11, PyTorch>=2.6, transformers==5.22.1; do not replace CUDA torch blindly')
    if require_gpu and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError('need one visible CUDA GPU; export CUDA_VISIBLE_DEVICES=0, use GPU boot mode')
    return dict(python=platform.python_version(), torch=str(torch.__version__),
                transformers=transformers.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)


def identity():
    return dict(platform='autodl', recipe=s.RECIPE, manifest_sha256=s.sha(ROOT/'bundle_manifest.json'),
                versions=environment())


def authorize_source(source_identity, target_identity):
    if source_identity == target_identity:
        return 'same_autodl_environment'
    known = read_json(ROOT/'source_manifests.json')
    source = known.get(source_identity.get('manifest_sha256'))
    if source is None or source_identity.get('recipe') != source['recipe']:
        raise ValueError('unrecognized checkpoint package or training recipe; no silent identity bypass')
    training_recipe = dict(source_identity['recipe'], save_every=500)
    if training_recipe != s.RECIPE or target_identity['recipe'] != s.RECIPE:
        raise ValueError('model training settings differ beyond save interval')
    return 'explicit_colab_to_autodl_migration'


def load_payload(folder):
    s.verify_checkpoint(folder)
    return torch.load(folder/'state.pt', map_location='cpu', weights_only=False)


def restore(folder, model, optimizer, scheduler, target_identity):
    payload = load_payload(folder)
    mode = authorize_source(payload['identity'], target_identity)
    validate_progress(payload['progress'])
    model.load_state_dict(payload['model'], strict=True)
    optimizer.load_state_dict(payload['optimizer'])
    scheduler.load_state_dict(payload['scheduler'])
    if torch.cuda.is_available() and len(payload['rng']['cuda']) != torch.cuda.device_count():
        raise ValueError('CUDA RNG device count differs; do not reseed or discard saved RNG automatically')
    s.restore_rng(payload['rng'])
    for key, actual in [('model', model.state_dict()), ('optimizer', optimizer.state_dict()),
                        ('scheduler', scheduler.state_dict()), ('rng', s.rng_state())]:
        tree_equal(payload[key], actual, key)
    if scheduler.last_epoch != payload['progress']['global_step']:
        raise ValueError('scheduler step would restart or drift')
    progress, origin = payload['progress'], payload['identity']
    del payload
    gc.collect()
    print(f'EXACT_STATE_RESTORED step={progress["global_step"]} mode={mode}', flush=True)
    return progress, origin


def inspect_run(run):
    folder = s.latest_folder(run)
    marker = read_json(folder/'VALID.json')
    print(json.dumps(dict(checkpoint=folder.name, progress=marker.get('progress'),
                          note='actual optimizer/data progress; screenshot log is not a saved checkpoint'),
                     ensure_ascii=False, indent=2), flush=True)
    return folder


def import_colab(source, run):
    source = source.resolve()
    run = run.resolve()
    if source == run or run.is_relative_to(source) or source.is_relative_to(run):
        raise ValueError('keep source Colab run and AutoDL working run separate')
    folder = inspect_run(source)
    digest = s.sha(folder/'state.pt')
    if run.exists():
        receipt = run/'import.json'
        if receipt.is_file() and read_json(receipt)['source_state_sha256'] == digest and (run/'latest.json').exists():
            s.latest_folder(run)
            print('IMPORT_ALREADY_DONE; existing progress was not overwritten', flush=True)
            return
        raise ValueError('target run already exists; preserve and inspect it rather than overwrite')
    payload = load_payload(folder)
    known = read_json(ROOT/'source_manifests.json')
    origin = payload['identity']
    source_manifest = known.get(origin.get('manifest_sha256'))
    if source_manifest is None or origin['recipe'] != source_manifest['recipe']:
        raise ValueError('source checkpoint does not match a supported, fingerprinted Colab package')
    if dict(origin['recipe'], save_every=500) != s.RECIPE:
        raise ValueError('source training recipe differs')
    validate_progress(payload['progress'])
    progress = payload['progress']
    del payload
    gc.collect()
    run.parent.mkdir(parents=True, exist_ok=True)
    # Build an import next to the target, then publish it; never mutate the source run.
    pending = run.with_name(run.name+'_import_pending_'+uuid.uuid4().hex[:8])
    pending.mkdir()
    copied = pending/folder.name
    shutil.copytree(folder, copied)
    s.verify_checkpoint(copied)
    if s.sha(copied/'state.pt') != digest:
        raise ValueError('checkpoint changed while copying; stop source training before importing')
    for export in source.glob('epoch_*'):
        if export.is_dir():
            valid = read_json(export/'EXPORT_VALID.json')
            for name, item in valid['files'].items():
                if s.sha(export/name) != item:
                    raise ValueError('source epoch model export corrupted')
            shutil.copytree(export, pending/export.name)
    s.write_json(pending/'latest.json', dict(directory=copied.name, marker_sha256=s.sha(copied/'VALID.json')))
    s.write_json(pending/'import.json', dict(source=str(source), source_checkpoint=folder.name,
        source_state_sha256=digest, source_identity=origin, imported_progress=progress,
        checkpoint_bytes_unchanged=True, old_source_untouched=True))
    os.replace(pending, run)
    print(f'COLAB_IMPORT_OK saved_step={progress["global_step"]} next_group={progress["next_group"]}', flush=True)


@contextmanager
def run_lock(run):
    # Linux advisory lock is released by the OS even if a worker is killed.
    import fcntl
    with (run/'training.lock').open('a+') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('another process is already using this run; do not start twice')
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def initialize_model():
    from transformers import BertForSequenceClassification, BertTokenizer
    from core_checks import check_core
    from student_step import train_one_update
    check_core(train_one_update)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = BertTokenizer.from_pretrained(ROOT/'model', local_files_only=True)
    model, loading = BertForSequenceClassification.from_pretrained(ROOT/'model', num_labels=2,
        local_files_only=True, attn_implementation='eager', output_loading_info=True)
    if (model.config.num_hidden_layers, model.config.hidden_size, model.config.num_attention_heads) != (24, 1024, 16):
        raise ValueError('not MacBERT-large')
    if (set(loading['missing_keys']) != {'classifier.weight', 'classifier.bias'}
            or loading.get('mismatched_keys') or loading.get('error_msgs')
            or any(not name.startswith('cls.') for name in loading['unexpected_keys'])):
        raise ValueError('unexpected model loading report: '+str(loading))
    model = model.float().to('cuda:0')
    optimizer, scheduler = s.optimizer_schedule(model)
    def guard(opt, positional, keyword):
        norms = [p.grad.detach().norm() for p in model.parameters() if p.grad is not None]
        norm = torch.linalg.vector_norm(torch.stack(norms)) if norms else torch.tensor(float('nan'))
        if not bool(torch.isfinite(norm)) or float(norm) > 1.0001:
            raise RuntimeError('invalid accumulated gradient; last checkpoint retained')
    optimizer.register_step_pre_hook(guard)
    return model, tokenizer, optimizer, scheduler, loading


def update_loop(run, model, tokenizer, optimizer, scheduler, progress, target, *, stop_global=None, until_epoch=1):
    from student_step import train_one_update
    train = s.read_rows(ROOT/'data/train.txt', 238766)
    dev = s.read_rows(ROOT/'data/dev.txt', 8802)
    continued = 0
    while progress['epoch'] < until_epoch:
        epoch = progress['epoch']
        order = s.epoch_order(len(train), epoch)
        for group in range(progress['next_group'], 3731):
            if stop_global is not None and progress['global_step'] >= stop_global:
                return continued
            ids = s.micro_ids(order, group)
            lr = optimizer.param_groups[0]['lr']
            before = model.classifier.weight.detach().clone() if continued == 0 else None
            started = time.monotonic()
            loss = train_one_update(model, [s.batch(train, part, tokenizer, 'cuda:0') for part in ids], optimizer)
            if not isinstance(loss, float) or not math.isfinite(loss):
                raise RuntimeError('nonfinite training loss; resume last valid checkpoint for diagnosis')
            changed = not torch.equal(before, model.classifier.weight) if continued == 0 else None
            if continued == 0 and lr > 0 and not changed:
                raise RuntimeError('first resumed nonzero-LR update did not change classifier')
            scheduler.step()
            progress.update(next_group=group+1, global_step=progress['global_step']+1,
                            samples=progress['samples']+sum(map(len, ids)))
            continued += 1
            step = progress['global_step']
            if step % 10 == 0 or stop_global is not None or group == 3730:
                row = dict(step=step, epoch=epoch+1, loss=loss, lr_used=lr,
                           lr_next=optimizer.param_groups[0]['lr'], samples=progress['samples'],
                           update_seconds=time.monotonic()-started)
                with (run/'updates.jsonl').open('a', encoding='utf-8') as f:
                    f.write(json.dumps(row)+'\n')
                print(f'UPDATE {step}/11193 epoch={epoch+1} loss={loss:.6f} lr={lr:.8g} '
                      f'seconds={row["update_seconds"]:.3f}', flush=True)
            stop = stop_global is not None and step >= stop_global
            if step % 500 == 0 or group == 3730 or stop:
                s.save_checkpoint(run, model, optimizer, scheduler, progress, target)
            if stop:
                return continued
        # Pending evaluation from a pre-evaluation checkpoint is redone without retraining the epoch.
        report = s.export_epoch(run, epoch, model, tokenizer, dev)
        progress['history'].append(dict(epoch=epoch+1, **report))
        if progress['best'] is None or report['accuracy'] > progress['best']['accuracy']:
            progress['best'] = dict(epoch=epoch+1, accuracy=report['accuracy'])
        progress.update(epoch=epoch+1, next_group=0)
        s.save_checkpoint(run, model, optimizer, scheduler, progress, target)
        s.write_json(run/'status.json', dict(training_epochs=progress['epoch'], evaluation_epochs=len(progress['history']),
                     planned_epochs=3, best=progress['best'], history=progress['history'], understanding_verified=False))
    return continued


def worker(run, phase, stop_global=None, until_epoch=1):
    validate_bundle()
    target = identity()
    with run_lock(run):
        if phase == 'train':
            proof = read_json(run/'resume_acceptance.json')
            if proof['status'] != 'AUTODL_RESUME_OK' or proof['identity'] != target:
                raise ValueError('AutoDL fresh-process probe required in this environment before long training')
        model, tokenizer, optimizer, scheduler, loading = initialize_model()
        checkpoint = s.latest_folder(run)
        progress, origin = restore(checkpoint, model, optimizer, scheduler, target)
        s.write_json(run/'last_restore.json', dict(source=checkpoint.name, origin=origin, target=target,
                                                  progress=progress, exact_state_restored=True))
        s.write_json(run/'loading_autodl.json', loading)
        s.write_json(run/'identity_autodl.json', target)
        if not (run/'provenance_autodl').exists():
            names = read_json(ROOT/'bundle_manifest.json')['files']
            for name in [*names, 'bundle_manifest.json']:
                if name.startswith(('model/', 'data/')):
                    continue
                dest = run/'provenance_autodl'/name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT/name, dest)
        start = progress['global_step']
        count = update_loop(run, model, tokenizer, optimizer, scheduler, progress, target,
                            stop_global=stop_global, until_epoch=until_epoch)
        if phase == 'train':
            s.write_json(run/'status.json', dict(training_epochs=progress['epoch'],
                evaluation_epochs=len(progress['history']), planned_epochs=3, history=progress['history'],
                best=progress['best'], understanding_verified=False))
        if phase != 'train':
            # Also covers a checkpoint exactly at an epoch boundary with no further update available.
            if count == 0:
                s.save_checkpoint(run, model, optimizer, scheduler, progress, target)
            s.write_json(run/f'{phase}.json', dict(identity=target, source_identity=origin,
                start_step=start, end_step=progress['global_step'], continued_updates=count,
                exact_state_restored=True, checkpoint_verified=True))
        print(f'WORKER_COMPLETE phase={phase} step={progress["global_step"]} epochs={progress["epoch"]}', flush=True)


def launch(run, extra):
    logs = run/'logs'
    logs.mkdir(exist_ok=True)
    path = logs/(extra[0]+'_'+uuid.uuid4().hex[:8]+'.log')
    command = [sys.executable, '-u', str(ROOT/'runner.py'), *extra, '--run-dir', str(run)]
    print('PROCESS_LOG:', path, flush=True)
    with path.open('w', encoding='utf-8', buffering=1) as f:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   encoding='utf-8', errors='replace', bufsize=1)
        try:
            for line in process.stdout:
                print(line, end='', flush=True)
                f.write(line)
            code = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
        finally:
            process.stdout.close()
    if code:
        raise RuntimeError(f'worker exited {code}; original traceback preserved in {path}')


def probe(run):
    validate_bundle()
    environment()
    payload = load_payload(s.latest_folder(run))
    p = payload['progress']
    validate_progress(p)
    start = p['global_step']
    cap = min((p['epoch']+1)*3731, 11193)
    epoch = min(p['epoch']+1, 3)
    del payload
    gc.collect()
    launch(run, ['probe-save', '--stop-global', str(min(start+2, cap)), '--until-epoch', str(epoch)])
    launch(run, ['probe-verify', '--stop-global', str(min(start+3, cap)), '--until-epoch', str(epoch)])
    first, second = read_json(run/'probe-save.json'), read_json(run/'probe-verify.json')
    if first['end_step'] != second['start_step'] or first['identity'] != second['identity']:
        raise ValueError('fresh process probe did not resume the committed checkpoint')
    s.write_json(run/'resume_acceptance.json', dict(status='AUTODL_RESUME_OK', identity=second['identity'],
        imported_start_step=start, end_step=second['end_step'], probe_updates=second['end_step']-start,
        exact_loaded_state=True, cross_hardware_continuous_trajectory_bitwise_equal_claimed=False))
    print('AUTODL_RESUME_OK; probe updates are retained in the main experiment', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['doctor', 'verify', 'inspect', 'import-colab', 'probe',
                                          'probe-save', 'probe-verify', 'train', 'status'])
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--source-run', type=Path)
    parser.add_argument('--stop-global', type=int)
    parser.add_argument('--until-epoch', type=int, choices=[1, 2, 3], default=1)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.action == 'doctor':
        info = environment()
        info['data_disk_free_gib'] = round(shutil.disk_usage(WORKSPACE).free/1024**3, 2)
        if info['data_disk_free_gib'] < 16:
            raise RuntimeError('need >=16 GiB free on AutoDL local data disk for checkpoint/export overlap')
        print(json.dumps(info, ensure_ascii=False, indent=2))
        print('DOCTOR_OK', flush=True)
    elif args.action == 'verify':
        validate_bundle()
        from core_checks import check_core
        from student_step import train_one_update
        print(json.dumps(check_core(train_one_update)))
    elif args.action == 'inspect':
        inspect_run(args.source_run or run)
    elif args.action == 'import-colab':
        if args.source_run is None:
            parser.error('--source-run required')
        validate_bundle()
        import_colab(args.source_run, run)
    elif args.action == 'probe':
        probe(run)
    elif args.action == 'status':
        inspect_run(run)
        for name in ['status.json', 'resume_acceptance.json']:
            if (run/name).exists():
                print(name, (run/name).read_text(encoding='utf-8'))
    elif args.action in ['probe-save', 'probe-verify']:
        if args.stop_global is None:
            parser.error('--stop-global required for probe worker')
        worker(run, args.action, args.stop_global, args.until_epoch)
    else:
        # Controller streams and persists the actual child traceback.
        launch(run, ['train-worker', '--until-epoch', str(args.until_epoch)])


if __name__ == '__main__':
    # Keep the long-running worker separate from the supervising console process.
    if len(sys.argv) > 1 and sys.argv[1] == 'train-worker':
        p = argparse.ArgumentParser()
        p.add_argument('action')
        p.add_argument('--run-dir', type=Path, required=True)
        p.add_argument('--until-epoch', type=int, choices=[1, 2, 3], default=1)
        a = p.parse_args()
        worker(a.run_dir.resolve(), 'train', until_epoch=a.until_epoch)
    else:
        main()
