"""Evaluate the released inference model on the original LCQMC test; no training."""
from pathlib import Path
import argparse
import json
import time

import torch
import training_support as s
from evaluate_test import load_export, verify_files, verify_predictions

PROJECT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True, help='extracted model/ folder')
    parser.add_argument('--test-file', type=Path, required=True, help='original LCQMC test.txt')
    parser.add_argument('--output-dir', type=Path, required=True, help='new empty output folder')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    import transformers
    if transformers.__version__ != '5.22.1':
        parser.error('use transformers==5.22.1 for the recorded evaluation protocol')
    manifest = json.loads((PROJECT / 'report/model_manifest.json').read_text('utf-8'))
    if args.output_dir.exists():
        parser.error('output exists; choose a new folder to preserve previous predictions')
    verify_files(args.model_dir, manifest['model_files'])
    if s.sha(args.test_file) != manifest['test_sha256']:
        parser.error('not the exact original LCQMC test file used in the published evaluation')
    rows = s.read_rows(args.test_file, 12500)
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable; choose CPU or use a CUDA PyTorch environment')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, tokenizer = load_export(args.model_dir)
    model.to(args.device)
    processed = 0
    def show_progress(module, positional, kwargs, output):
        nonlocal processed
        processed += kwargs['input_ids'].shape[0]
        if processed % 1600 == 0 or processed == 12500:
            print(f'TEST_PROGRESS {processed}/12500', flush=True)
    hook = model.register_forward_hook(show_progress, with_kwargs=True)
    started = time.monotonic()
    try:
        report = s.evaluate(model, tokenizer, rows, args.output_dir)
    finally:
        hook.remove()
    verify_predictions(args.output_dir, rows)
    s.write_json(args.output_dir / 'reload_evaluation.json', dict(
        device=args.device, seconds=time.monotonic() - started,
        model_parameters_updated=False, original_published_test_metrics=manifest['test_metrics'],
        note='different hardware/software may cause numerical differences; no threshold/model selection changes'))
    print(json.dumps(report, indent=2), flush=True)
    print('RELEASE_MODEL_TEST_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
