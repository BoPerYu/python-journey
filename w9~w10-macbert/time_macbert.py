"""真实子集资源短测；复用本人W9单步；不是正式训练，不保留测时checkpoint。"""
from pathlib import Path
import argparse
import gc
import json
import random
import statistics
import sys
import tempfile
import time

from prepare_macbert import DEFAULT_OUTPUT, MODEL, sha, validate_manifest

OLD_CORE = Path(__file__).resolve().parent


def write_report(path, obj):
    def encode_extra(value):
        # 当前Transformers加载信息包含set，与W9记录器采用相同兼容规则。
        if isinstance(value, set):
            return sorted(value)
        raise TypeError(f'不支持写入日志的类型：{type(value).__name__}')
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False,
                               default=encode_extra) + '\n', encoding='utf-8')


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT.parent / 'timing_manual_01')
    args = parser.parse_args()
    # 独立目录，既不覆盖旧记录，也不接着一次测时的模型继续正式训练。
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = {'status': 'STARTED', 'scope': 'timing_only_not_formal_epoch',
              'student_step_sha256': sha(OLD_CORE / 'student_step.py'),
              'runner_sha256': sha(Path(__file__)), 'formal_training_completed': False,
              'formal_checkpoint_saved': False, 'test_opened': False, 'steps': []}
    try:
        setup = time.perf_counter()
        manifest_path = DEFAULT_OUTPUT / 'manifest_candidate.json'
        config_path = DEFAULT_OUTPUT / 'config_candidate.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        cfg = json.loads(config_path.read_text(encoding='utf-8'))
        validate_manifest(manifest)
        if sha(manifest_path) != cfg['manifest_sha256']:
            raise ValueError('配置与manifest指纹不符')
        report['data_validation_seconds'] = time.perf_counter() - setup
        report.update({'manifest_sha256': sha(manifest_path), 'candidate_config_sha256': sha(config_path),
                       'config': cfg})

        imported = time.perf_counter()
        import torch
        import transformers
        from transformers import BertConfig, BertForSequenceClassification, BertTokenizer
        sys.path.insert(0, str(OLD_CORE))
        from experiment import StepObserver, monitored_names, validate_batch
        from prepare_model import REPO, REVISION, FILES
        from student_step import train_one_step
        report['import_seconds'] = time.perf_counter() - imported
        torch.set_num_threads(cfg['threads'])
        torch.manual_seed(cfg['seed'])
        report['versions'] = {'python': sys.version.split()[0], 'torch': torch.__version__,
                              'transformers': transformers.__version__}
        report['cpu_threads'] = torch.get_num_threads()

        checked = time.perf_counter()
        provenance = json.loads((MODEL / 'download_manifest.json').read_text(encoding='utf-8'))
        if (provenance['repo'], provenance['revision']) != (REPO, REVISION) or set(provenance['files']) != set(FILES):
            raise ValueError('预训练来源不符')
        for name, item in provenance['files'].items():
            if sha(MODEL / name) != item['sha256']:
                raise ValueError(f'模型文件指纹变化：{name}')
        report['model_hash_check_seconds'] = time.perf_counter() - checked
        load_started = time.perf_counter()
        config = BertConfig.from_pretrained(str(MODEL), local_files_only=True)
        if (config.num_hidden_layers, config.hidden_size) != (12, 768):
            raise ValueError('不是本轮base规格')
        config.num_labels = 2
        model, loading = BertForSequenceClassification.from_pretrained(
            str(MODEL), config=config, local_files_only=True,
            attn_implementation='eager', output_loading_info=True)
        allowed = ('classifier.', 'bert.pooler.')
        if any(not k.startswith(allowed) for k in loading.get('missing_keys', [])) or loading.get('mismatched_keys') or loading.get('error_msgs'):
            raise ValueError(f'编码器主干加载不完整：{loading}')
        tokenizer = BertTokenizer.from_pretrained(str(MODEL), local_files_only=True)
        report['model_and_tokenizer_load_seconds'] = time.perf_counter() - load_started
        report['loading_info'] = loading
        print('TIMING_MODEL_READY', flush=True)

        token_started = time.perf_counter()
        train_rows = list(manifest['train'])
        random.Random(cfg['shuffle_seed_epoch1']).shuffle(train_rows)
        dev_rows = manifest['dev']

        def batches(rows, labels):
            result = []
            for offset in range(0, len(rows), 2):
                group = rows[offset:offset+2]
                batch = dict(tokenizer([r['text_a'] for r in group], [r['text_b'] for r in group],
                                       padding=True, truncation=True, max_length=cfg['max_length'], return_tensors='pt'))
                if labels:
                    batch['labels'] = torch.tensor([r['label'] for r in group], dtype=torch.long)
                    validate_batch(batch, len(group), config.vocab_size)
                result.append({'rows': group, 'batch': batch})
            return result

        train_batches = batches(train_rows, True)
        dev_batches = batches(dev_rows, False)
        report['full_subset_tokenization_seconds'] = time.perf_counter() - token_started
        longest_train = max(train_batches, key=lambda item: item['batch']['input_ids'].shape[1])
        longest_dev = max(dev_batches, key=lambda item: item['batch']['input_ids'].shape[1])
        plan = json.loads((DEFAULT_OUTPUT / 'timing_batches.json').read_text(encoding='utf-8'))
        if [x['pair_ids'] for x in plan['train']] != [[r['pair_id'] for r in item['rows']] for item in train_batches[:6]]:
            raise ValueError('短测批次与预先固定的顺序不符')
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
        for index, item in enumerate(train_batches[:6] + [longest_train]):
            observer = StepObserver(model, optimizer, monitored_names(model), len(item['rows']))
            try:
                outputs = train_one_step(model, item['batch'], optimizer, observer)
                record = observer.finish(outputs)
            finally:
                observer.close()
            record.update({'kind': 'warmup' if index == 0 else ('longest_input' if index == 6 else 'regular'),
                           'pair_ids': [r['pair_id'] for r in item['rows']],
                           'batch_shape': list(item['batch']['input_ids'].shape)})
            report['steps'].append(record)
            write_report(args.output_dir / 'timing_report.json', report)
            print(f'TIMING_STEP {index+1}/7 length={record["batch_shape"][1]} seconds={record["seconds"]:.3f}', flush=True)
        del outputs
        optimizer.zero_grad(set_to_none=True)
        del optimizer

        model.eval()
        watched = {n: dict(model.named_parameters())[n].detach().clone() for n in monitored_names(model)}
        eval_records = []
        reference = None
        with torch.no_grad():
            for index, item in enumerate(dev_batches[:6] + [longest_dev]):
                mark = time.perf_counter()
                logits = model(**item['batch']).logits
                elapsed = time.perf_counter() - mark
                if logits.shape != (len(item['rows']), 2) or not torch.isfinite(logits).all():
                    raise AssertionError('评估输出形状或数值不符')
                if index == 0:
                    reference = logits.detach().clone()
                eval_records.append({'seconds': elapsed, 'batch_shape': list(item['batch']['input_ids'].shape),
                                     'kind': 'warmup' if index == 0 else ('longest_input' if index == 6 else 'regular'),
                                     'pair_ids': [r['pair_id'] for r in item['rows']]})
        if any(not torch.equal(value, dict(model.named_parameters())[n]) for n, value in watched.items()):
            raise AssertionError('评估期间被抽查参数发生变化')
        report['eval_batches'] = eval_records
        report['eval_boundary_checks'] = {'mode': 'eval', 'gradient_enabled': False,
                                           'labels_passed_to_model': False, 'optimizer_present': False,
                                           'sampled_parameters_unchanged': list(watched)}
        del watched, logits

        # 仅测保存/重载资源；临时目录退出时清理，不冒充正式训练检查点。
        with tempfile.TemporaryDirectory(prefix='w10_macbert_timing_') as temp:
            checkpoint = Path(temp) / 'checkpoint'
            mark = time.perf_counter()
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
            report['temporary_save_seconds'] = time.perf_counter() - mark
            report['temporary_checkpoint_bytes'] = sum(p.stat().st_size for p in checkpoint.iterdir() if p.is_file())
            del model
            gc.collect()
            mark = time.perf_counter()
            reloaded = BertForSequenceClassification.from_pretrained(str(checkpoint), local_files_only=True, attn_implementation='eager')
            tokenizer_reloaded = BertTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
            report['reload_seconds'] = time.perf_counter() - mark
            reloaded.eval()
            first = dev_batches[0]
            again = dict(tokenizer_reloaded([r['text_a'] for r in first['rows']], [r['text_b'] for r in first['rows']],
                                            padding=True, truncation=True, max_length=128, return_tensors='pt'))
            if any(not torch.equal(again[k], first['batch'][k]) for k in again):
                raise AssertionError('重载tokenizer输入不一致')
            with torch.no_grad():
                restored = reloaded(**again).logits
            difference = (restored-reference).abs().max().item()
            if not torch.equal(restored.argmax(-1), reference.argmax(-1)) or not torch.allclose(restored, reference, atol=1e-6, rtol=1e-6):
                raise AssertionError('重载预测不一致')
            report['reload_check'] = {'pair_ids': [r['pair_id'] for r in first['rows']],
                                       'predictions_equal': True, 'logits_max_abs_difference': difference,
                                       'atol': 1e-6, 'rtol': 1e-6, 'tokenizer_inputs_equal': True}
            del reloaded
            gc.collect()
        report['temporary_checkpoint_deleted'] = True
        median_train = statistics.median(r['seconds'] for r in report['steps'][1:6])
        median_eval = statistics.median(r['seconds'] for r in eval_records[1:6])
        # 资源排期估算：使用稳定批次中位数与最长输入实测中的较大值，再留30%余量。
        train_cost = max(median_train, report['steps'][6]['seconds']) * cfg['train_steps']
        eval_cost = max(median_eval, eval_records[6]['seconds']) * cfg['dev_batches']
        fixed = sum(report[k] for k in ('data_validation_seconds', 'import_seconds', 'model_hash_check_seconds',
                                        'model_and_tokenizer_load_seconds', 'full_subset_tokenization_seconds',
                                        'temporary_save_seconds', 'reload_seconds'))
        estimate = 1.3 * (train_cost + eval_cost + fixed)
        report.update({'status': 'SHORT_TIMING_OK', 'training_updates_executed': 7,
                       'median_train_seconds_excluding_first': median_train,
                       'median_eval_seconds_excluding_first': median_eval,
                       'planning_estimate_seconds_candidate': estimate,
                       'estimate_scope': 'resource planning only; not a guaranteed bound or formal run measurement',
                       'recommendation': 'candidate_train256_dev200' if estimate <= 1800 else 'fallback_train128_dev100',
                       'process_elapsed_seconds': time.perf_counter()-started})
        write_report(args.output_dir / 'timing_report.json', report)
        print(f'SHORT_TIMING_OK train_median={median_train:.3f}s eval_median={median_eval:.3f}s planning={estimate/60:.2f}min recommendation={report["recommendation"]}', flush=True)
        print('TIMING_CHECKPOINT_DELETED; FORMAL_EPOCH_NOT_RUN; TEST_NOT_OPENED', flush=True)
    except Exception as exc:
        report.update({'status': 'FAILED', 'error_type': type(exc).__name__, 'error': str(exc),
                       'process_elapsed_seconds': time.perf_counter()-started})
        write_report(args.output_dir / 'timing_report.json', report)
        raise


if __name__ == '__main__':
    main()
