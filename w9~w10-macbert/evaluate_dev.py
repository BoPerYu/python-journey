"""加载已训练检查点，对完整dev或当轮固定train子集进行预测诊断。"""
from pathlib import Path
import argparse
import csv
import json
import os
import sys
import time

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
sys.dont_write_bytecode = True
from prepare_macbert import sha
from time_macbert import write_report

ROOT = Path(__file__).resolve().parent
DEFAULT_RUN = ROOT / 'artifacts/w10/formal_20261125_single_01'


def read_original_dev(path):
    if path.name != 'dev.txt':
        raise ValueError('评估入口只接受原始dev.txt')
    rows = []
    with path.open(encoding='utf-8-sig') as handle:
        for number, line in enumerate(handle, 1):
            fields = line.rstrip('\r\n').split('\t')
            if len(fields) != 3 or fields[2] not in ('0', '1') or not all(fields[:2]):
                raise ValueError(f'dev第{number}行格式错误')
            rows.append({'pair_id': f'dev:{number:06d}', 'source_line_1based': number,
                         'text_a': fields[0], 'text_b': fields[1], 'label': int(fields[2])})
    if not rows:
        raise ValueError('dev为空')
    return rows


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--split', choices=('dev', 'train'), default='dev',
                        help='dev：完整原始开发集（默认）；train：该检查点实际用过的固定训练子集')
    parser.add_argument('--limit', type=int, help='只检查所选集合的前N条；省略时评估所选集合的全部样本')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    training = json.loads((args.training_run / 'training_log.json').read_text(encoding='utf-8'))
    if training['status'] != 'FORMAL_TRAIN_SAVED':
        parser.error('所选训练轮尚未完成并保存')
    cfg = json.loads((args.training_run / 'config_used.json').read_text(encoding='utf-8'))
    manifest_path = args.training_run / 'manifest_used.json'
    if sha(manifest_path) != training['manifest_sha256']:
        parser.error('训练轮样本清单指纹不符')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    source = Path(manifest['sources'][args.split]['path'])
    if sha(source) != manifest['sources'][args.split]['sha256']:
        parser.error(f'{args.split}源文件指纹变化')
    if args.split == 'dev':
        rows = read_original_dev(source)
    else:
        fields = ('pair_id', 'source_line_1based', 'text_a', 'text_b', 'label')
        rows = [{key: row[key] for key in fields} for row in manifest['train']]
        trained_ids = [pair_id for step in training['steps'] for pair_id in step['pair_ids']]
        selected_ids = [row['pair_id'] for row in rows]
        if (not rows or len(selected_ids) != training['actual_samples']
                or len(set(selected_ids)) != len(selected_ids)
                or sorted(selected_ids) != sorted(trained_ids)):
            parser.error('固定train子集与实际训练记录不一致')
    source_count = len(rows)
    if args.limit is not None:
        if not 1 <= args.limit <= source_count:
            parser.error('limit须在1至所选集合样本数之间')
        rows = rows[:args.limit]
    full = len(rows) == source_count
    checkpoint = args.training_run / 'checkpoint'
    for name, item in training['checkpoint_files'].items():
        if sha(checkpoint / name) != item['sha256']:
            parser.error(f'检查点文件指纹不符：{name}')
    if args.split == 'dev':
        output_name = 'eval_full_dev_01' if full else f'eval_smoke{len(rows)}_01'
    else:
        output_name = f'eval_train{source_count}_01' if full else f'eval_train_smoke{len(rows)}_01'
    output = args.output_dir or (args.training_run / output_name)
    output = output.resolve()
    if not output.is_relative_to((ROOT / 'artifacts').resolve()):
        parser.error('评估输出须放在本项目artifacts目录下')
    output.mkdir(parents=True, exist_ok=False)
    report = {'status': 'STARTED', 'training_run': str(args.training_run.resolve()),
              'trained_pairs': training['actual_samples'], 'training_updates': training['actual_updates'],
              'training_batch_size': cfg['batch_size'], 'training_epochs': cfg['epochs'],
              'split': args.split, 'source': str(source), 'source_sha256': sha(source),
              'selected_set_rows': source_count,
              'evaluated_rows': len(rows), 'full_original_dev': args.split == 'dev' and full,
              'full_training_subset': args.split == 'train' and full,
              'selection': ('all original dev rows in original order' if args.split == 'dev'
                            else 'exact trained subset from this run manifest') if full else 'prefix smoke check',
              'checkpoint': str(checkpoint.resolve()), 'checkpoint_loaded': False,
              'model_parameters_updated': False, 'test_opened': False,
              'scope': ('development diagnosis' if args.split == 'dev' else
                        'training subset fit diagnosis; not generalization performance'),
              'decision': 'argmax logits; ties select class0; no threshold tuning'}
    if args.split == 'dev':
        report['original_dev_rows'] = source_count
    write_report(output / 'eval_report.json', report)
    try:
        import torch
        import transformers
        from transformers import BertForSequenceClassification, BertTokenizer
        from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
        torch.set_num_threads(cfg['threads'])
        model = BertForSequenceClassification.from_pretrained(
            str(checkpoint), local_files_only=True, attn_implementation='eager')
        tokenizer = BertTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
        model.requires_grad_(False)
        model.eval()
        report['checkpoint_loaded'] = True
        report['versions'] = {'python': sys.version.split()[0], 'torch': torch.__version__,
                              'transformers': transformers.__version__}
        batch_size = cfg['eval_batch_size']
        predictions, labels, output_rows = [], [], []
        truncated_count = 0
        inference_started = time.perf_counter()
        with torch.inference_mode():
            for offset in range(0, len(rows), batch_size):
                group = rows[offset:offset + batch_size]
                left = [row['text_a'] for row in group]
                right = [row['text_b'] for row in group]
                lengths = tokenizer(left, right, truncation=False)['input_ids']
                truncated_count += sum(len(ids) > cfg['max_length'] for ids in lengths)
                inputs = tokenizer(left, right, padding=True, truncation='longest_first',
                                   max_length=cfg['max_length'], return_tensors='pt')
                logits = model(**inputs).logits
                if logits.shape != (len(group), 2) or not torch.isfinite(logits).all():
                    raise AssertionError('模型输出须为有限的[B,2]')
                predicted = logits.argmax(dim=1).tolist()
                for row, scores, prediction in zip(group, logits.tolist(), predicted):
                    output_rows.append({**row, 'logit_0': scores[0], 'logit_1': scores[1],
                                        'prediction': prediction})
                    labels.append(row['label'])
                    predictions.append(prediction)
                done = offset + len(group)
                if done % 400 == 0 or done == len(rows):
                    print(f'{args.split.upper()}_PROGRESS {done}/{len(rows)}', flush=True)
        report['inference_seconds'] = time.perf_counter() - inference_started
        report['truncated_pairs'] = truncated_count
        fields = ['pair_id', 'source_line_1based', 'text_a', 'text_b', 'label',
                  'logit_0', 'logit_1', 'prediction']
        predictions_path = output / f'{args.split}_predictions.csv'
        with predictions_path.open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(output_rows)
        report['accuracy'] = float(accuracy_score(labels, predictions))
        report['macro_f1'] = float(f1_score(labels, predictions, labels=[0, 1],
                                           average='macro', zero_division=0))
        report['confusion_matrix_true_rows_pred_columns_0_1'] = confusion_matrix(labels, predictions, labels=[0, 1]).tolist()
        for name, item in training['checkpoint_files'].items():
            if sha(checkpoint / name) != item['sha256']:
                raise AssertionError(f'评估期间检查点文件改变：{name}')
        report.update(status=f'{"FULL" if full else "SMOKE"}_{args.split.upper()}_EVAL_OK',
                      elapsed_seconds=time.perf_counter() - started,
                      checkpoint_files_unchanged=True,
                      predictions_sha256=sha(predictions_path))
        write_report(output / 'eval_report.json', report)
        print(f'{report["status"]} n={len(rows)} accuracy={report["accuracy"]:.6f} macro_f1={report["macro_f1"]:.6f}', flush=True)
        print(f'OUTPUT={output}', flush=True)
    except BaseException as error:
        report.update(status='FAILED', error_type=type(error).__name__, error=str(error))
        write_report(output / 'eval_report.json', report)
        raise


if __name__ == '__main__':
    main()
