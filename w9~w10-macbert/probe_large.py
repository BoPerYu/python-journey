"""加载本机large，复用本人单步函数做原始train短测；不保存训练后权重。"""
from pathlib import Path
import argparse
import ctypes
from ctypes import wintypes
import hashlib
import itertools
import json
import math
import os
import statistics
import sys
import time

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
sys.dont_write_bytecode = True
from lcqmc_data import iter_train_rows
from time_macbert import write_report

ROOT = Path(__file__).resolve().parent
MODEL = Path('D:/Code/chinese-macbert-large')
TRAIN = Path('D:/Desktop/校/计算机/datasets/LCQMC/train.txt')
REPO = 'hfl/chinese-macbert-large'
REVISION = '1cf2677c782975600ce58e2961656b1b29eddbae'
WEIGHT_SHA256 = '4737fa54397e1090c49e2de6e6329e21f044c9e2476275adb9522de6b1c22e9a'
TRAIN_SHA256 = '8d9d196cb8b86e53a6ccb9d2c0682844d973eebe089590b2c46388a03d63f639'
BLOBS = {
    'config.json': 'f3a1bfca4a4c92e8464fa02fd7501bc1f6211833',
    'vocab.txt': 'ca4f9781030019ab9b253c6dcb8c7878b6dc87a5',
    'tokenizer.json': 'eba64ab600f7bb029b38ac391b35651e3b55f185',
    'tokenizer_config.json': '66051e65c65b3ec5e0b437496d1e545c5d8934b4',
    'special_tokens_map.json': 'e7b0375001f109a6b8873d756ad4f7bbb15fbaa5',
    'added_tokens.json': '9e26dfeeb6e641a33dae4961196235bdb965b21b',
}


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def memory_snapshot():
    """Windows物理内存及本进程工作集/私有提交量，单位均为字节。"""
    class Status(ctypes.Structure):
        _fields_ = [('length', wintypes.DWORD), ('load', wintypes.DWORD)] + [
            (name, ctypes.c_ulonglong) for name in ('total', 'available', 'page_total',
             'page_available', 'virtual_total', 'virtual_available', 'extended')]
    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ('peak_rss', 'rss', 'peak_paged',
             'paged', 'peak_nonpaged', 'nonpaged', 'pagefile', 'peak_pagefile', 'private')]
    status = Status()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    current = ctypes.windll.kernel32.GetCurrentProcess
    current.restype = wintypes.HANDLE
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not get_memory(current(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError()
    return {'physical_total_bytes': status.total, 'physical_available_bytes': status.available,
            'process_rss_bytes': counters.rss, 'process_peak_rss_bytes': counters.peak_rss,
            'process_private_bytes': counters.private, 'process_peak_commit_bytes': counters.peak_pagefile}


def verify_model(directory):
    verified = {}
    for name, expected in BLOBS.items():
        data = (directory / name).read_bytes()
        actual = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
        if actual != expected:
            raise ValueError(f'模型资源与固定HF版本不同：{name}')
        verified[name] = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
    weight = directory / 'pytorch_model.bin'
    if weight.stat().st_size != 1306488754 or sha(weight) != WEIGHT_SHA256:
        raise ValueError('large权重大小或SHA256与官方固定版本不一致')
    verified[weight.name] = {'bytes': weight.stat().st_size, 'sha256': WEIGHT_SHA256}
    cfg = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
    if (cfg['num_hidden_layers'], cfg['hidden_size'], cfg['num_attention_heads']) != (24, 1024, 16):
        raise ValueError('要求large规格24层/1024维/16头')
    return verified


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=MODEL)
    parser.add_argument('--train-file', type=Path, default=TRAIN)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'artifacts/w10/large_probe_20261125_01')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--updates', type=int, default=4)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 2 or not 2 <= args.updates <= 8 or not 1 <= args.threads <= 8:
        parser.error('资源短测只接受batch1或2、2至8次更新、1至8线程')
    output = args.output_dir.resolve()
    if not output.is_relative_to((ROOT / 'artifacts').resolve()):
        parser.error('输出必须位于本项目artifacts内')
    output.mkdir(parents=True, exist_ok=False)
    report = {'status': 'STARTED', 'scope': 'large CPU resource probe; not paper recipe or full training',
              'model_dir': str(args.model_dir.resolve()), 'model_repo': REPO, 'model_revision': REVISION,
              'batch_size': args.batch_size, 'effective_batch_size': args.batch_size,
              'gradient_accumulation_steps': 1, 'target_paper_effective_batch_size': 64,
              'max_length': 128, 'padding': 'max_length', 'threads': args.threads,
              'warmup_updates_for_timing': 1, 'lr_warmup': False,
              'optimizer': 'torch.optim.AdamW; foreach=False', 'learning_rate': 2e-5,
              'weight_decay': 0.0, 'scheduler': None,
              'optimizer_scope': 'reuse existing zero-decay mechanism observer; not final paper optimizer',
              'checkpoint_saved': False, 'formal_training_completed': False,
              'dev_opened': False, 'test_opened': False, 'manual_sample_review_by_user': False,
              'student_step_sha256': sha(ROOT / 'student_step.py'), 'steps': []}
    write_report(output / 'probe_report.json', report)
    try:
        print('VERIFY_LOCAL_LARGE_AND_TRAIN', flush=True)
        report['model_files'] = verify_model(args.model_dir)
        if sha(args.train_file) != TRAIN_SHA256:
            raise ValueError('原始train源指纹变化')
        all_rows = iter_train_rows(args.train_file)
        rows = []
        train_count = 0
        for row in all_rows:
            train_count += 1
            if len(rows) < args.batch_size * args.updates:
                rows.append(row)
        if train_count != 238766 or len(rows) != args.batch_size * args.updates:
            raise ValueError('训练源行数或短测样本数量不符')
        report.update(train_source=str(args.train_file.resolve()), train_source_sha256=TRAIN_SHA256,
                      original_train_rows=train_count, selection='source prefix for fixed-L resource probe',
                      samples=rows, memory_before_import=memory_snapshot())
        if report['memory_before_import']['physical_available_bytes'] < 10 * 1024**3:
            raise RuntimeError('启动large全参数CPU短测前需要至少10GiB空闲物理内存')
        write_report(output / 'probe_report.json', report)
        print('SAMPLE_PREVIEW ' + json.dumps(rows[:2], ensure_ascii=False), flush=True)
        print('IMPORTING_TORCH_AND_TRANSFORMERS', flush=True)
        mark = time.perf_counter()
        import torch
        import transformers
        from transformers import BertConfig, BertForSequenceClassification, BertTokenizer
        from experiment import StepObserver, monitored_names, validate_batch
        from student_step import train_one_step
        report['import_seconds'] = time.perf_counter() - mark
        report['versions'] = {'python': sys.version.split()[0], 'torch': torch.__version__,
                              'transformers': transformers.__version__}
        torch.set_num_threads(args.threads)
        torch.manual_seed(42)
        config = BertConfig.from_pretrained(str(args.model_dir), local_files_only=True)
        config.num_labels = 2
        config.id2label = {0: '不匹配', 1: '匹配'}
        config.label2id = {'不匹配': 0, '匹配': 1}
        mark = time.perf_counter()
        print('LOADING_LOCAL_LARGE', flush=True)
        model, loading = BertForSequenceClassification.from_pretrained(
            str(args.model_dir), config=config, local_files_only=True, dtype=torch.float32,
            attn_implementation='eager', output_loading_info=True)
        if (any(not name.startswith(('classifier.', 'bert.pooler.')) for name in loading['missing_keys'])
                or loading.get('mismatched_keys') or loading.get('error_msgs')):
            raise ValueError(f'预训练主干加载不完整：{loading}')
        tokenizer = BertTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
        architecture = {'encoder_layers': len(model.bert.encoder.layer),
                        'embedding_dim': model.bert.embeddings.word_embeddings.embedding_dim,
                        'classifier_in': model.classifier.in_features, 'classifier_out': model.classifier.out_features,
                        'attention_heads': model.config.num_attention_heads,
                        'parameter_count': sum(p.numel() for p in model.parameters())}
        if (architecture['encoder_layers'], architecture['embedding_dim'], architecture['classifier_in'],
                architecture['classifier_out'], architecture['attention_heads']) != (24, 1024, 1024, 2, 16):
            raise AssertionError('实际加载的模块不是large二分类模型')
        report.update(model_load_seconds=time.perf_counter() - mark, actual_architecture=architecture,
                      loading_info=loading, memory_after_load=memory_snapshot())
        batches = []
        for offset in range(0, len(rows), args.batch_size):
            group = rows[offset:offset + args.batch_size]
            batch = dict(tokenizer([r['text_a'] for r in group], [r['text_b'] for r in group],
                                   padding='max_length', truncation='longest_first',
                                   max_length=128, return_tensors='pt'))
            batch['labels'] = torch.tensor([r['label'] for r in group], dtype=torch.long)
            validate_batch(batch, len(group), config.vocab_size)
            batches.append(batch)
        report['input_shapes'] = {name: list(value.shape) for name, value in batches[0].items()}
        report['first_batch_token_ids'] = batches[0]['input_ids'].tolist()
        if memory_snapshot()['physical_available_bytes'] < 6 * 1024**3:
            raise RuntimeError('加载后空闲内存不足6GiB，不启动large反向和Adam状态分配')
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.0, foreach=False)
        print('LARGE_READY ' + json.dumps(architecture), flush=True)
        write_report(output / 'probe_report.json', report)
        for index, batch in enumerate(batches):
            observer = StepObserver(model, optimizer, monitored_names(model), args.batch_size)
            try:
                mark = time.perf_counter()
                outputs = train_one_step(model, batch, optimizer, observer)
                observation = observer.finish(outputs)
                elapsed = time.perf_counter() - mark
            finally:
                observer.close()
            entry = {'update_1based': index + 1, 'pairs': args.batch_size, 'seconds': elapsed,
                     'logits_shape': list(outputs.logits.shape), 'loss': outputs.loss.item(),
                     'observation': observation, 'memory': memory_snapshot()}
            report['steps'].append(entry)
            write_report(output / 'probe_report.json', report)
            print(f'LARGE_UPDATE_OK {index+1}/{len(batches)} seconds={elapsed:.3f} '
                  f'peak_rss_GiB={entry["memory"]["process_peak_rss_bytes"]/1024**3:.2f}', flush=True)
            if entry['memory']['physical_available_bytes'] < 2 * 1024**3:
                raise RuntimeError('系统空闲物理内存低于2GiB，停止后续短测')
            del outputs, observation, observer
        steady = report['steps'][1:]
        pairs_per_second = sum(s['pairs'] for s in steady) / sum(s['seconds'] for s in steady)
        report.update(status='LARGE_PROBE_OK', actual_updates=len(batches), actual_pairs=len(rows),
                      steady_pairs_per_second=pairs_per_second,
                      steady_median_update_seconds=statistics.median(s['seconds'] for s in steady),
                      train_pairs_three_epochs=train_count * 3,
                      naive_three_epoch_hours_at_measured_batch2=train_count * 3 / pairs_per_second / 3600,
                      projection_limit='Includes observer and update-per-microbatch overhead; excludes eval/save. '
                                       'Effective batch64 accumulation and final optimizer have not been measured; '
                                       'this is not a formal recipe runtime guarantee.',
                      memory_final=memory_snapshot(), process_seconds=time.perf_counter() - started,
                      student_core_unchanged=sha(ROOT / 'student_step.py') == report['student_step_sha256'])
        if not report['student_core_unchanged']:
            raise AssertionError('短测期间学生函数文件发生变化')
        write_report(output / 'probe_report.json', report)
        print(f'LARGE_PROBE_OK updates={len(batches)} pairs={len(rows)} '
              f'pairs_per_second={pairs_per_second:.4f} '
              f'naive_3epoch_hours={report["naive_three_epoch_hours_at_measured_batch2"]:.1f}', flush=True)
        print('OUTPUT=' + str(output), flush=True)
    except BaseException as error:
        report.update(status='FAILED', error_type=type(error).__name__, error=str(error),
                      process_seconds=time.perf_counter() - started)
        write_report(output / 'probe_report.json', report)
        raise


if __name__ == '__main__':
    main()
