"""Fixed final LCQMC test, using the epoch chosen on dev. No training entry."""
from pathlib import Path
import argparse
import csv
import json
import math
import os
import platform
import time
import uuid

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

import torch
import training_support as s

ROOT = Path(__file__).resolve().parent
DEFAULT_RUN = Path('/root/autodl-tmp/macbert_large_500/runs/large_seed42_20261127_102047_autodl')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def verify_files(root, files):
    root = root.resolve()
    for name, digest in files.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or s.sha(path) != digest:
            raise ValueError(f'file fingerprint mismatch: {name}')


def preflight(root, run):
    contract = read_json(root / 'test_contract.json')
    verify_files(root, contract['package_files'])
    verify_files(run, contract['run_files'])
    status = read_json(run / 'status.json')
    if (status['training_epochs'], status['evaluation_epochs'], status['planned_epochs']) != (3, 3, 3):
        raise ValueError('expected completed three-epoch training and dev evaluation')
    history = status['history']
    if [r['epoch'] for r in history] != [1, 2, 3] or any(r['rows'] != 8802 for r in history):
        raise ValueError('incomplete original dev history')
    best = min(history, key=lambda r: (-r['accuracy'], r['epoch']))
    if (best['epoch'] != contract['selected_epoch'] or status['best'] !=
            dict(epoch=best['epoch'], accuracy=best['accuracy'])):
        raise ValueError('model selection differs from fixed dev selection')
    identity = read_json(run / 'identity_autodl.json')
    if identity['recipe'] != contract['training_recipe']:
        raise ValueError('training recipe differs')
    export = run / f'epoch_{best["epoch"]}'
    verify_files(export, read_json(export / 'EXPORT_VALID.json')['files'])
    model_dir = export / 'model'
    cfg = read_json(model_dir / 'config.json')
    if (cfg['num_hidden_layers'], cfg['hidden_size'], cfg['num_attention_heads']) != (24, 1024, 16):
        raise ValueError('selected export is not MacBERT-large')
    rows = s.read_rows(root / 'data/test.txt', 12500)
    print(f'TEST_PREFLIGHT_OK selected_epoch={best["epoch"]} test_rows={len(rows)} '
          'length=128 batch=8 float32 eager argmax; no predictions run yet', flush=True)
    return contract, identity, model_dir, rows


def load_export(model_dir):
    from transformers import BertForSequenceClassification, BertTokenizer
    tokenizer = BertTokenizer.from_pretrained(model_dir, local_files_only=True)
    model, loading = BertForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True, attn_implementation='eager', output_loading_info=True)
    if any(loading.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise ValueError(f'trained export must load without missing/unexpected parameters: {loading}')
    if model.config.num_labels != 2:
        raise ValueError('need two-class trained export')
    model.float().requires_grad_(False).eval()
    return model, tokenizer


def verify_predictions(folder, rows):
    """Recompute the saved metrics from CSV and check every row against the raw test."""
    with (folder / 'predictions.csv').open(encoding='utf-8-sig', newline='') as f:
        saved = list(csv.DictReader(f))
    if len(saved) != len(rows):
        raise ValueError('prediction row count mismatch')
    cm = [[0, 0], [0, 0]]
    for record, (line, a, b, label) in zip(saved, rows):
        if (int(record['source_line_1based']), record['text_a'], record['text_b'], int(record['label'])) != (line, a, b, label):
            raise ValueError('prediction order/text/label mismatch')
        pred = int(record['prediction'])
        if pred not in (0, 1):
            raise ValueError('invalid prediction')
        cm[label][pred] += 1
    report = read_json(folder / 'metrics.json')
    accuracy = (cm[0][0] + cm[1][1]) / len(rows)
    scores = []
    for k in (0, 1):
        denom = sum(cm[k]) + sum(row[k] for row in cm)
        scores.append(2 * cm[k][k] / denom if denom else 0.0)
    if (report['rows'] != len(rows) or report['confusion_matrix'] != cm
            or report['rule'] != 'argmax, ties class0'
            or not math.isclose(report['accuracy'], accuracy, rel_tol=0, abs_tol=1e-12)
            or not math.isclose(report['macro_f1'], sum(scores) / 2, rel_tol=0, abs_tol=1e-12)):
        raise ValueError('saved metrics disagree with prediction CSV')
    return report


def run_test(root, run):
    started = time.monotonic()
    contract, identity, model_dir, rows = preflight(root, run)
    final = root / 'result'
    if final.exists():
        marker = read_json(final / 'TEST_VALID.json')
        if marker['contract_sha256'] != s.sha(root / 'test_contract.json'):
            raise ValueError('existing test output belongs to a different contract')
        verify_files(final, marker['files'])
        verify_predictions(final, rows)
        print('TEST_ALREADY_COMPLETE; verified existing result; did not predict again', flush=True)
        print(json.dumps(read_json(final / 'metrics.json'), indent=2), flush=True)
        return
    import transformers
    versions = dict(python=platform.python_version(), torch=str(torch.__version__),
                    transformers=transformers.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('need one visible CUDA GPU; boot GPU mode and set CUDA_VISIBLE_DEVICES=0')
    if versions != identity['versions']:
        raise RuntimeError(f'evaluation environment differs; retain error and inspect before proceeding: {versions}')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, tokenizer = load_export(model_dir)
    model.to('cuda:0')
    pending = root / ('result_pending_' + uuid.uuid4().hex[:8])
    processed = 0
    def progress_hook(module, args, kwargs, outputs):
        nonlocal processed
        processed += kwargs['input_ids'].shape[0]
        if processed % 1600 == 0 or processed == len(rows):
            print(f'TEST_PROGRESS {processed}/{len(rows)}', flush=True)
    hook = model.register_forward_hook(progress_hook, with_kwargs=True)
    print('TRAINED_MODEL_LOADED no missing/unexpected keys; TEST_STARTED', flush=True)
    try:
        report = s.evaluate(model, tokenizer, rows, pending)
    finally:
        hook.remove()
    verify_predictions(pending, rows)
    # Ensure the input model, evidence and dataset have stayed unchanged.
    verify_files(root, contract['package_files'])
    verify_files(run, contract['run_files'])
    s.write_json(pending / 'evaluation.json', dict(
        status='FORMAL_TEST_COMPLETE', split='test', selected_epoch=contract['selected_epoch'],
        selection='dev_accuracy_then_earlier_epoch', model_dir=str(model_dir.resolve()),
        model_sha256=s.sha(model_dir / 'model.safetensors'),
        test_sha256=s.sha(root / 'data/test.txt'), test_rows=len(rows),
        length=128, batch_size=8, dtype='float32', attention='eager', tf32=False,
        decision='argmax, ties class0', model_parameters_updated=False,
        metrics_csv_recomputed=True, seconds=time.monotonic() - started, versions=versions,
        preparation_completed=True, training_epochs_completed=3, dev_epochs_completed=3,
        test_evaluation_completed=True, understanding_verified=False,
        scope='single seed LCQMC fine-tuning; paper comparison pending'))
    names = ('metrics.json', 'predictions.csv', 'evaluation.json')
    s.write_json(pending / 'TEST_VALID.json', dict(
        contract_sha256=s.sha(root / 'test_contract.json'),
        files={name: s.sha(pending / name) for name in names}))
    os.rename(pending, final)
    print('FORMAL_TEST_COMPLETE', flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print('RESULT_DIR:', final, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('preflight', 'run', 'verify-result'))
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    if args.action == 'preflight':
        preflight(ROOT, args.run_dir)
    elif args.action == 'verify-result':
        _, _, _, rows = preflight(ROOT, args.run_dir)
        marker = read_json(ROOT / 'result/TEST_VALID.json')
        if marker['contract_sha256'] != s.sha(ROOT / 'test_contract.json'):
            raise ValueError('result contract mismatch')
        verify_files(ROOT / 'result', marker['files'])
        print(json.dumps(verify_predictions(ROOT / 'result', rows), indent=2), flush=True)
        print('TEST_RESULT_VERIFIED', flush=True)
    else:
        import fcntl
        with (ROOT / 'evaluation.lock').open('a+') as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('another test process is running; attach to its tmux session')
            run_test(ROOT, args.run_dir)


if __name__ == '__main__':
    main()
