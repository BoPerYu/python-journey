"""固定有效batch64，对学生累积函数做large CPU短测；每档独立进程。"""
from pathlib import Path
import argparse
import json
import os
import random
import sys
import time

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
sys.dont_write_bytecode = True
from probe_large import MODEL, TRAIN, TRAIN_SHA256, REPO, REVISION, memory_snapshot, sha, verify_model
from lcqmc_data import iter_train_rows
from time_macbert import write_report

ROOT = Path(__file__).resolve().parent


def fixed_samples(source):
    if sha(source) != TRAIN_SHA256:
        raise ValueError('原始train指纹变化')
    selected = random.Random(42).sample(range(1, 238767), 128)
    requested = set(selected)
    found = {}
    count = 0
    for row in iter_train_rows(source):
        count += 1
        if row['source_line_1based'] in requested:
            found[row['source_line_1based']] = row
    if count != 238766 or len(found) != 128:
        raise ValueError('原始train数量或固定样本不符')
    return {'source': str(source.resolve()), 'source_sha256': TRAIN_SHA256,
            'source_rows': count, 'selection': 'Random(42).sample(source lines,128), retain sampled order',
            'samples': [found[i] for i in selected]}


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--micro-batch-size', type=int, choices=(2, 4), required=True)
    parser.add_argument('--run-root', type=Path, default=ROOT / 'artifacts/w10/accumulation_20261126_01')
    parser.add_argument('--model-dir', type=Path, default=MODEL)
    parser.add_argument('--train-file', type=Path, default=TRAIN)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    if not run_root.is_relative_to((ROOT / 'artifacts').resolve()):
        parser.error('输出必须在本项目artifacts中')
    output = run_root / f'micro{args.micro_batch_size}'
    output.mkdir(parents=True, exist_ok=False)
    report = {'status': 'STARTED', 'pid': os.getpid(), 'date': '2026-11-26',
              'scope': 'CPU microbatch timing with effective batch64; not paper accuracy experiment',
              'model_dir': str(args.model_dir.resolve()), 'model_repo': REPO, 'model_revision': REVISION,
              'micro_batch_size': args.micro_batch_size, 'effective_batch_size': 64,
              'accumulation_steps': 64 // args.micro_batch_size,
              'updates_planned': 2, 'timing_warmup_updates': 1, 'timed_updates': 1,
              'max_length': 128, 'padding': 'max_length', 'threads': 4,
              'dtype': 'float32', 'seed': 42, 'optimizer': 'torch.optim.AdamW, foreach=False',
              'learning_rate': 2e-5, 'weight_decay': 0.0, 'scheduler': None,
              'recipe_limit': 'fixed optimizer for resource comparison; original paper optimizer not fully aligned',
              'dev_opened': False, 'test_opened': False, 'checkpoint_saved': False,
              'student_step_sha256': sha(ROOT / 'student_step.py'),
              'source_hashes': {name: sha(ROOT / name) for name in
                  ('benchmark_accumulation.py', 'accumulation_checks.py', 'lcqmc_data.py', 'probe_large.py')},
              'updates': []}
    write_report(output / 'timing_report.json', report)
    try:
        report['memory_before_import'] = memory_snapshot()
        if report['memory_before_import']['physical_available_bytes'] < 10 * 1024**3:
            raise RuntimeError('启动前空闲物理内存不足10GiB')
        print(f'RUN_PID={os.getpid()} MICRO_BATCH={args.micro_batch_size} EFFECTIVE_BATCH=64', flush=True)
        samples = fixed_samples(args.train_file)
        manifest_path = run_root / 'fixed_train128.json'
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding='utf-8')) != samples:
                raise ValueError('两档固定样本清单不一致')
        else:
            write_report(manifest_path, samples)
        report['sample_manifest_sha256'] = sha(manifest_path)
        report['model_files'] = verify_model(args.model_dir)
        print('IMPORTING_LIBRARIES', flush=True)
        mark = time.perf_counter()
        import torch
        import transformers
        from transformers import BertConfig, BertForSequenceClassification, BertTokenizer
        from student_step import train_one_update
        from accumulation_checks import UpdateObserver, check_student_update
        from experiment import monitored_names, validate_batch
        report['import_seconds'] = time.perf_counter() - mark
        torch.set_num_threads(4)
        report['core_check'] = check_student_update(train_one_update)
        write_report(output / 'core_check.json', report['core_check'])
        print('ACCUMULATION_CORE_OK cases=6', flush=True)
        torch.manual_seed(42)
        config = BertConfig.from_pretrained(str(args.model_dir), local_files_only=True)
        config.num_labels = 2
        config.id2label = {0: '不匹配', 1: '匹配'}
        config.label2id = {'不匹配': 0, '匹配': 1}
        mark = time.perf_counter()
        model, loading = BertForSequenceClassification.from_pretrained(
            str(args.model_dir), config=config, local_files_only=True, dtype=torch.float32,
            attn_implementation='eager', output_loading_info=True)
        if set(loading.get('missing_keys', [])) != {'classifier.weight', 'classifier.bias'}:
            raise ValueError(f'非预期的新初始化参数：{loading}')
        if loading.get('mismatched_keys') or loading.get('error_msgs'):
            raise ValueError(f'加载错误：{loading}')
        architecture = {'layers': len(model.bert.encoder.layer),
                        'hidden': model.bert.embeddings.word_embeddings.embedding_dim,
                        'heads': model.config.num_attention_heads, 'classifier_in': model.classifier.in_features}
        if tuple(architecture.values()) != (24, 1024, 16, 1024):
            raise AssertionError('实际模型不是large')
        tokenizer = BertTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
        report.update(model_load_seconds=time.perf_counter() - mark, architecture=architecture,
                      loading_info=loading, versions={'python': sys.version.split()[0],
                      'torch': torch.__version__, 'transformers': transformers.__version__},
                      memory_after_load=memory_snapshot())
        if report['memory_after_load']['physical_available_bytes'] < 6 * 1024**3:
            raise RuntimeError('加载后空闲物理内存不足6GiB')
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.0, foreach=False)
        print(f'LARGE_READY micro={args.micro_batch_size} shape=[{args.micro_batch_size},128]', flush=True)
        for index in range(2):
            rows = samples['samples'][index * 64:(index + 1) * 64]
            micro_batches = []
            mark = time.perf_counter()
            for offset in range(0, 64, args.micro_batch_size):
                group = rows[offset:offset + args.micro_batch_size]
                batch = dict(tokenizer([r['text_a'] for r in group], [r['text_b'] for r in group],
                                       padding='max_length', max_length=128,
                                       truncation='longest_first', return_tensors='pt'))
                batch['labels'] = torch.tensor([r['label'] for r in group], dtype=torch.long)
                validate_batch(batch, args.micro_batch_size, config.vocab_size)
                micro_batches.append(batch)
            tokenization_seconds = time.perf_counter() - mark

            def progress(done, total):
                if done % 16 == 0:
                    snapshot = memory_snapshot()
                    print(f'ACCUM_PROGRESS micro={args.micro_batch_size} update={index+1}/2 '
                          f'pairs={done}/{total} rss_GiB={snapshot["process_rss_bytes"]/1024**3:.2f}', flush=True)
                    if snapshot['physical_available_bytes'] < 2 * 1024**3:
                        raise RuntimeError('空闲物理内存低于2GiB，停止短测')

            observer = UpdateObserver(model, optimizer, args.micro_batch_size, 64, monitored_names(model), progress)
            try:
                mark = time.perf_counter()
                result = train_one_update(model, micro_batches, optimizer)
                elapsed = time.perf_counter() - mark
                checked = observer.finish(result)
            finally:
                observer.close()
            report['updates'].append({'update_1based': index + 1,
                'role': 'timing warmup' if index == 0 else 'timed', 'seconds': elapsed,
                'tokenization_seconds': tokenization_seconds, 'observation': checked,
                'pair_ids': [r['pair_id'] for r in rows], 'memory': memory_snapshot()})
            write_report(output / 'timing_report.json', report)
            print(f'UPDATE_OK micro={args.micro_batch_size} update={index+1}/2 '
                  f'seconds={elapsed:.3f} forwards={checked["forward_count"]} '
                  f'backwards={checked["backward_count"]} steps={checked["optimizer_step_count"]}', flush=True)
        if sha(ROOT / 'student_step.py') != report['student_step_sha256']:
            raise RuntimeError('实验期间学生代码发生变化')
        timed = report['updates'][1]
        report.update(status='ACCUMULATION_TIMING_OK', actual_samples=128, actual_updates=2,
                      timed_update_seconds=timed['seconds'], timed_pairs_per_second=64 / timed['seconds'],
                      total_training_seconds=sum(x['seconds'] for x in report['updates']),
                      memory_final=memory_snapshot(), student_core_unchanged=True,
                      process_seconds=time.perf_counter() - started,
                      timing_limit='One timed64 group after one warmup64 group; not repeated benchmark. '
                                   'Includes lightweight observer/progress checks, excludes tokenization/load/save.')
        write_report(output / 'timing_report.json', report)
        print(f'ACCUMULATION_TIMING_OK micro={args.micro_batch_size} effective=64 '
              f'timed_seconds={timed["seconds"]:.3f} pairs_per_second={64/timed["seconds"]:.4f}', flush=True)
        print('OUTPUT=' + str(output), flush=True)
    except BaseException as error:
        report.update(status='FAILED', error_type=type(error).__name__, error=str(error),
                      process_seconds=time.perf_counter() - started)
        write_report(output / 'timing_report.json', report)
        raise


if __name__ == '__main__':
    main()
