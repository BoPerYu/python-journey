"""Colab GPU批次比较：由上传包配置选择micro4/8，保持同一128条及有效batch64。"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import sys
import time


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False,
                              default=lambda x: sorted(x) if isinstance(x, set) else str(x)) + '\n',
                    encoding='utf-8')
    temp.replace(path)


def validate_bundle(root):
    manifest = json.loads((root / 'bundle_manifest.json').read_text(encoding='utf-8'))
    for relative, item in manifest['files'].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError('包内路径越界')
        if sha(path) != item['sha256'] or path.stat().st_size != item['bytes']:
            raise ValueError(f'上传包文件指纹变化：{relative}')
    if 'data/test.txt' in manifest['files']:
        raise ValueError('迁移包不能包含原始test')
    samples = json.loads((root / 'fixed_train128.json').read_text(encoding='utf-8'))
    baseline = json.loads((root / 'cpu_baseline.json').read_text(encoding='utf-8'))
    if (sha(root / 'student_step.py') != baseline['student_step_sha256']
            or sha(root / 'fixed_train128.json') != baseline['sample_manifest_sha256']):
        raise ValueError('核心或样本与CPU比较基准不一致')
    if len(samples['samples']) != 128 or len({r['pair_id'] for r in samples['samples']}) != 128:
        raise ValueError('固定样本数或ID不符')
    if sha(root / 'data/train.txt') != samples['source_sha256']:
        raise ValueError('原始train指纹不符')
    cfg = json.loads((root / 'run_config.json').read_text(encoding='utf-8'))
    micro = cfg['micro_batch_size']
    if micro not in (2, 4, 8) or cfg['effective_batch_size'] != 64 or cfg['accumulation_steps'] != 64 // micro:
        raise ValueError('上传包的小批次或累积配置错误')
    if (cfg['sample_count'], cfg['updates'], cfg['warmup_updates'], cfg['timed_updates'],
            cfg['max_length'], cfg['dtype']) != (128, 2, 1, 1, 128, 'float32'):
        raise ValueError('本次需保持与原micro2相同的128条、预热1次/计时1次、FP32/128口径')
    reference = json.loads((root / 'gpu_micro2_reference.json').read_text(encoding='utf-8'))
    if (reference['status'] != 'GPU_PROBE_OK'
            or reference['student_step_sha256'] != baseline['student_step_sha256']
            or reference['sample_manifest_sha256'] != baseline['sample_manifest_sha256']):
        raise ValueError('GPU micro2参照与源码/样本不匹配')
    return manifest, samples, cfg


def split_micro_rows(rows, micro_batch_size):
    """只分组，不做模型计算；一组输入必须是完整64条。"""
    if len(rows) != 64 or micro_batch_size not in (2, 4, 8):
        raise ValueError('要求完整64条及受支持的小批次')
    return [rows[i:i+micro_batch_size] for i in range(0, 64, micro_batch_size)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle-root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--output-dir', type=Path, default=Path('/content/macbert_gpu_probe'))
    parser.add_argument('--persistent-dir', type=Path)
    parser.add_argument('--model-dir', type=Path, default=Path('/content/models/chinese-macbert-large'))
    args = parser.parse_args()
    root = args.bundle_root.resolve()
    manifest, samples, cfg = validate_bundle(root)
    micro = cfg['micro_batch_size']
    accumulation = cfg['accumulation_steps']
    if args.validate_only:
        for index in range(2):
            groups = split_micro_rows(samples['samples'][index*64:(index+1)*64], micro)
            assert len(groups) == accumulation and all(len(group) == micro for group in groups)
        print(f'PACKAGE_VALIDATION_OK micro={micro} accumulation={accumulation} '
              f'files={len(manifest["files"])} train_samples=128 test_included=False')
        return
    if args.persistent_dir is None:
        parser.error('请指定已挂载Google Drive中的--persistent-dir')
    drive_root = Path('/content/drive/MyDrive')
    if not drive_root.is_dir() or not args.persistent_dir.resolve().is_relative_to(drive_root.resolve()):
        parser.error('请先在Colab挂载Drive，结果目录必须位于MyDrive内')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    args.persistent_dir.mkdir(parents=True, exist_ok=False)
    report = {'status': 'STARTED', 'scope': 'GPU microbatch comparison; not full training or paper accuracy',
              'micro_batch_size': micro, 'effective_batch_size': 64, 'accumulation_steps': accumulation,
              'max_length': 128, 'padding': 'max_length', 'dtype': 'float32', 'seed': 42,
              'learning_rate': 2e-5, 'weight_decay': 0.0, 'scheduler': None,
              'optimizer': 'torch.optim.AdamW, foreach=False; same probe recipe as CPU',
              'sample_manifest_sha256': sha(root / 'fixed_train128.json'),
              'student_step_sha256': sha(root / 'student_step.py'),
              'checkpoint_saved': False, 'full_training_started': False,
              'full_training_entry_ready': False, 'test_opened': False, 'dev_evaluated': False,
              'persistent_dir': str(args.persistent_dir), 'updates': []}

    def save():
        write_json(args.output_dir / 'gpu_report.json', report)
        write_json(args.persistent_dir / 'gpu_report.json', report)

    started = time.perf_counter()
    save()
    try:
        sys.path.insert(0, str(root))
        os.environ.pop('HF_HUB_OFFLINE', None)
        os.environ.pop('TRANSFORMERS_OFFLINE', None)
        import torch
        import transformers
        from transformers import BertConfig, BertForSequenceClassification, BertTokenizer
        from huggingface_hub import snapshot_download
        from student_step import train_one_update
        from accumulation_checks import UpdateObserver, check_student_update
        if not torch.cuda.is_available():
            raise RuntimeError('NO_CUDA：请先选择GPU运行时；不会自动退回CPU长跑')
        major, minor = map(int, torch.__version__.split('+')[0].split('.')[:2])
        if (major, minor) < (2, 6):
            raise RuntimeError('请使用预装PyTorch>=2.6的较新Colab运行时，不在此替换CUDA版PyTorch')
        device = torch.device('cuda:0')
        torch.set_num_threads(4)
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        # FP32基线，不在迁移时同时引入AMP/TF32等新变量。
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        properties = torch.cuda.get_device_properties(device)
        report.update(gpu_name=properties.name, gpu_total_bytes=properties.total_memory,
                      versions={'python': sys.version.split()[0], 'torch': torch.__version__,
                                'transformers': transformers.__version__, 'cuda': torch.version.cuda},
                      core_check=check_student_update(train_one_update))
        print('CORE_CHECK_OK GPU=' + properties.name, flush=True)
        print(f'VARIANT micro={micro} accumulation={accumulation} effective=64', flush=True)
        for relative in ('student_step.py', 'accumulation_checks.py', 'colab_probe.py',
                         'bundle_manifest.json', 'fixed_train128.json', 'model_spec.json', 'cpu_baseline.json',
                         'run_config.json', 'gpu_micro2_reference.json'):
            target = args.persistent_dir / 'provenance' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / relative, target)
        save()
        spec = json.loads((root / 'model_spec.json').read_text(encoding='utf-8'))
        print('DOWNLOADING_PINNED_LARGE ' + spec['revision'], flush=True)
        snapshot_download(repo_id=spec['repo'], revision=spec['revision'],
                          allow_patterns=list(spec['files']), local_dir=str(args.model_dir))
        for name, item in spec['files'].items():
            if sha(args.model_dir / name) != item['sha256']:
                raise ValueError('云端模型文件与本地固定版本不一致：' + name)
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        config = BertConfig.from_pretrained(str(args.model_dir), local_files_only=True)
        config.num_labels = 2
        config.id2label = {0: '不匹配', 1: '匹配'}
        config.label2id = {'不匹配': 0, '匹配': 1}
        model, loading = BertForSequenceClassification.from_pretrained(
            str(args.model_dir), config=config, local_files_only=True, dtype=torch.float32,
            attn_implementation='eager', output_loading_info=True)
        if (set(loading.get('missing_keys', [])) != {'classifier.weight', 'classifier.bias'}
                or loading.get('mismatched_keys') or loading.get('error_msgs')):
            raise ValueError(f'非预期的预训练加载状态：{loading}')
        model.to(device)
        if (len(model.bert.encoder.layer), model.config.hidden_size, model.config.num_attention_heads) != (24, 1024, 16):
            raise ValueError('实际模型不是large')
        if any(p.device.type != 'cuda' or p.dtype != torch.float32 for p in model.parameters()):
            raise ValueError('模型参数并未全部放在CUDA/FP32')
        tokenizer = BertTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.0, foreach=False)
        names = ['classifier.weight', 'bert.encoder.layer.0.attention.self.query.weight',
                 'bert.encoder.layer.23.attention.self.query.weight']
        report.update(model_repo=spec['repo'], model_revision=spec['revision'], model_device=str(device),
                      model_layers=24, hidden_size=1024, attention_heads=16, loading_info=loading)
        for index in range(2):
            rows = samples['samples'][index*64:(index+1)*64]
            batches = []
            for group in split_micro_rows(rows, micro):
                batch = dict(tokenizer([r['text_a'] for r in group], [r['text_b'] for r in group],
                                       padding='max_length', truncation='longest_first',
                                       max_length=128, return_tensors='pt'))
                batch['labels'] = torch.tensor([r['label'] for r in group], dtype=torch.long)
                batch = {name: value.to(device) for name, value in batch.items()}
                if any(value.device.type != 'cuda' or value.dtype != torch.long for value in batch.values()):
                    raise AssertionError('输入或标签没有正确放到GPU')
                batches.append(batch)
            outputs_on_cuda = []

            def check_output(module, inputs, output):
                if output.logits.device.type != 'cuda' or output.loss.device.type != 'cuda':
                    raise AssertionError('实际输出未在GPU')
                outputs_on_cuda.append(True)

            output_hook = model.register_forward_hook(check_output)
            observer = UpdateObserver(model, optimizer, micro, 64, names)
            try:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                mark = time.perf_counter()
                loss = train_one_update(model, batches, optimizer)
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - mark
                observation = observer.finish(loss)
            finally:
                observer.close()
                output_hook.remove()
            if len(outputs_on_cuda) != accumulation:
                raise AssertionError('GPU输出检查次数不符')
            report['updates'].append({'update': index+1, 'role': 'warmup' if index == 0 else 'timed',
                'samples': 64, 'seconds': elapsed, 'observation': observation,
                'input_devices': {name: str(value.device) for name, value in batches[0].items()},
                'input_shapes': {name: list(value.shape) for name, value in batches[0].items()},
                'micro_batches_in_update': len(batches), 'all_micro_outputs_on_cuda': True,
                'pair_ids': [row['pair_id'] for row in rows],
                'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                'peak_reserved_bytes': torch.cuda.max_memory_reserved(device)})
            save()
            print(f'GPU_UPDATE_OK micro={micro} {index+1}/2 seconds={elapsed:.3f} '
                  f'peak_allocated_GiB={report["updates"][-1]["peak_allocated_bytes"]/1024**3:.2f}', flush=True)
            del batches
        if sha(root / 'student_step.py') != report['student_step_sha256']:
            raise RuntimeError('运行中学生源文件发生变化')
        seconds = report['updates'][1]['seconds']
        reference = json.loads((root / 'gpu_micro2_reference.json').read_text(encoding='utf-8'))
        setup_matches = (report['gpu_name'] == reference['gpu_name']
                         and report['versions'] == reference['versions'])
        report.update(status='GPU_PROBE_OK', actual_samples=128, actual_updates=2,
                      timed64_seconds=seconds, pairs_per_second=64/seconds,
                      gpu_micro2_reference_seconds=reference['timed64_seconds'],
                      gpu_micro2_reference_name=reference['gpu_name'],
                      gpu_micro2_reference_versions=reference['versions'],
                      same_GPU_model_and_versions_as_reference=setup_matches,
                      observed_ratio_vs_previous_gpu_micro2=reference['timed64_seconds']/seconds,
                      reference_limit='Same model name and software does not prove same physical GPU/clock. '
                                      'If setup differs, do not attribute speed ratio to microbatch size alone.',
                      rough_train_only_hours_3epochs=238766*3/(64/seconds)/3600,
                      estimate_limit='Single timed64 group; excludes dev evaluation, checkpointing, '
                                     'download, runtime interruption and restarts; not a quota guarantee.',
                      student_core_unchanged=True, process_seconds=time.perf_counter()-started)
        save()
        print(f'GPU_PROBE_OK micro={micro} gpu={report["gpu_name"]} timed64_seconds={seconds:.3f} '
              f'pairs_per_second={64/seconds:.3f} reference_setup_match={setup_matches}', flush=True)
        print('DRIVE_REPORT=' + str(args.persistent_dir / 'gpu_report.json'), flush=True)
    except BaseException as error:
        report.update(status='FAILED', error_type=type(error).__name__, error=str(error))
        try:
            save()
        except Exception as persistence_error:
            report['persistence_error'] = str(persistence_error)
            write_json(args.output_dir / 'gpu_report.json', report)
        raise


if __name__ == '__main__':
    main()
