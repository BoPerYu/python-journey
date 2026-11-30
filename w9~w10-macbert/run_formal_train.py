"""W10D2外围：验证锁定配置，调用本人epoch，记录并保存；不代写训练循环。"""
from pathlib import Path
import argparse
import ast
import inspect
import json
import math
import os
import random
import subprocess
import sys
import time

os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
sys.dont_write_bytecode = True
SUPPORT = Path(__file__).resolve().parent
OLD = SUPPORT
OUTPUT_ROOT = SUPPORT / 'artifacts/w10'
DEFAULT_OUTPUT = OUTPUT_ROOT
sys.path.insert(0, str(SUPPORT))
from prepare_macbert import DEFAULT_OUTPUT as PREP, sha, validate_manifest, configuration
from time_macbert import write_report

LOCKED_CONFIG_SHA256 = 'a750b6f7bec8bbd63e19e693ae277aaf724b028e3be90701276e549d2dcb5a80'


def student_pending(function):
    import textwrap
    body = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0].body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    return len(body) == 1 and isinstance(body[0], ast.Raise)


def read_locked():
    path = PREP / 'config_locked.json'
    if sha(path) != LOCKED_CONFIG_SHA256:
        raise ValueError('锁定配置指纹变化；先核查，不按开发分数改配置')
    cfg = json.loads(path.read_text(encoding='utf-8'))
    manifest_path = Path(cfg['manifest'])
    if sha(manifest_path) != cfg['manifest_sha256']:
        raise ValueError('固定manifest指纹不符')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    validate_manifest(manifest)
    expected = configuration(manifest, manifest_path)
    for key, value in expected.items():
        if key != 'status' and cfg.get(key) != value:
            raise ValueError(f'锁定配置字段不符：{key}')
    if cfg['status'] != 'LOCKED_BEFORE_FORMAL_TRAINING':
        raise ValueError('配置尚未锁定')
    evidence = cfg['resource_evidence']
    if sha(Path(evidence['report'])) != evidence['sha256']:
        raise ValueError('锁定依据的短测报告变化')
    return cfg, manifest


def execution_configuration(cfg, train_count, batch_size):
    """按显式运行参数选择批大小，保留固定配置来源及改动记录。"""
    if batch_size is None or batch_size == cfg['batch_size']:
        return cfg
    if batch_size not in (1, 2):
        raise ValueError('本轮支持每批1对或2对')
    executed = cfg.copy()
    executed['batch_size'] = batch_size
    executed['train_steps'] = (train_count + batch_size - 1) // batch_size
    executed['execution_override'] = {
        'reason': 'User chose one pair per update before the formal run',
        'locked_source_config_sha256': LOCKED_CONFIG_SHA256,
        'locked_batch_size': cfg['batch_size'],
        'executed_batch_size': batch_size,
        'locked_train_steps': cfg['train_steps'],
        'executed_train_steps': executed['train_steps'],
        'resource_timing_scope': 'Original short timing measured batch2; record actual batch1 elapsed time in this run.'}
    return executed


def require_new_output(path):
    path = Path(path).resolve()
    if not path.is_relative_to(OUTPUT_ROOT.resolve()) or path == OUTPUT_ROOT.resolve():
        raise ValueError('运行产物必须位于本项目artifacts/w10的独立子目录')
    path.mkdir(parents=True, exist_ok=False)
    return path


def check_records(records, audit):
    if not isinstance(records, list) or len(records) != len(audit):
        raise AssertionError('每个真实batch必须返回一条记录')
    for record, actual in zip(records, audit):
        if record['batch_size'] != actual['batch_size'] or record['loss'] != actual['loss']:
            raise AssertionError('记录中的B/loss须来自本批真实输出')
        if not isinstance(record['loss'], (int, float)) or not math.isfinite(record['loss']):
            raise AssertionError('loss须为有限Python数值')
        observation = record['observation']
        if observation['stages'] != actual['stages']:
            raise AssertionError('observation须来自本批实际检查器')
        if tuple(observation[k] for k in ('forward_count', 'backward_count', 'optimizer_step_count')) != (1, 1, 1):
            raise AssertionError('每批必须前向、反向、更新各一次')


def train(output, cfg, manifest, train_one_epoch):
    started = time.perf_counter()
    report = {'status': 'STARTED', 'scope': cfg['scope'], 'config': cfg,
              'config_sha256': sha(PREP / 'config_locked.json'),
              'config_hash_scope': 'locked source configuration; executed values and overrides are in config',
              'manifest_sha256': sha(Path(cfg['manifest'])),
              'student_epoch_sha256': sha(SUPPORT / 'student_epoch.py'),
              'student_step_sha256': sha(OLD / 'student_step.py'),
              'runner_sha256': sha(Path(__file__)),
              'formal_epoch_completed': False, 'formal_checkpoint_saved': False,
              'full_dev_evaluation_completed': False, 'test_opened': False,
              'optimizer_state_saved': False, 'steps': []}
    last_observer = None
    try:
        mark = time.perf_counter()
        import torch
        import transformers
        from transformers import BertConfig, BertForSequenceClassification, BertTokenizer
        sys.path.insert(0, str(OLD))
        from experiment import StepObserver, monitored_names, validate_batch
        from prepare_model import REPO, REVISION, FILES
        from student_step import train_one_step
        report['import_seconds'] = time.perf_counter() - mark
        report['versions'] = {'python': sys.version.split()[0], 'torch': torch.__version__,
                              'transformers': transformers.__version__}
        torch.set_num_threads(cfg['threads'])
        torch.manual_seed(cfg['seed'])
        random.seed(cfg['seed'])
        model_dir = Path(cfg['model_dir'])
        provenance = json.loads((model_dir / 'download_manifest.json').read_text(encoding='utf-8'))
        if (provenance['repo'], provenance['revision']) != (REPO, REVISION) or set(provenance['files']) != set(FILES):
            raise ValueError('原预训练权重来源不符')
        for name, item in provenance['files'].items():
            if sha(model_dir / name) != item['sha256']:
                raise ValueError(f'原预训练模型文件指纹改变：{name}')
        mark = time.perf_counter()
        config = BertConfig.from_pretrained(str(model_dir), local_files_only=True)
        if (config.num_hidden_layers, config.hidden_size) != (12, 768):
            raise ValueError('不是MacBERT-base规格')
        config.num_labels = 2
        config.id2label = {0: '不匹配', 1: '匹配'}
        config.label2id = {'不匹配': 0, '匹配': 1}
        model, loading = BertForSequenceClassification.from_pretrained(
            str(model_dir), config=config, local_files_only=True,
            output_loading_info=True, attn_implementation='eager')
        if any(not key.startswith(('classifier.', 'bert.pooler.')) for key in loading.get('missing_keys', [])) or loading.get('mismatched_keys') or loading.get('error_msgs'):
            raise ValueError(f'预训练编码器加载不完整：{loading}')
        tokenizer = BertTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        report['model_and_tokenizer_load_seconds'] = time.perf_counter() - mark
        report['loading_info'] = loading
        report['model_provenance'] = provenance
        # 只准备train张量，dev标签不进入训练；epoch必须由本人实现。
        rows = list(manifest['train'])
        random.Random(cfg['shuffle_seed_epoch1']).shuffle(rows)
        batches, row_groups = [], []
        mark = time.perf_counter()
        for offset in range(0, len(rows), cfg['batch_size']):
            group = rows[offset:offset + cfg['batch_size']]
            batch = dict(tokenizer([r['text_a'] for r in group], [r['text_b'] for r in group],
                                   padding=True, truncation='longest_first',
                                   max_length=cfg['max_length'], return_tensors='pt'))
            batch['labels'] = torch.tensor([r['label'] for r in group], dtype=torch.long)
            validate_batch(batch, len(group), config.vocab_size)
            batches.append(batch)
            row_groups.append(group)
        originals = [{key: value.clone() for key, value in batch.items()} for batch in batches]
        report['train_tokenization_seconds'] = time.perf_counter() - mark
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
        calls, observer_count = [], 0

        def make_observer(batch_size):
            nonlocal last_observer, observer_count
            if last_observer is not None and last_observer.handles:
                raise AssertionError('上一批须先finish，释放检查器回调')
            last_observer = StepObserver(model, optimizer, monitored_names(model), batch_size)
            observer_count += 1
            return last_observer

        def traced_step(given_model, batch, given_optimizer, observe):
            index = len(calls)
            if given_model is not model or given_optimizer is not optimizer:
                raise AssertionError('整轮须共用传入的模型和优化器')
            if index >= len(batches) or batch is not batches[index]:
                raise AssertionError('train批次须按固定顺序恰好各执行一次')
            if observe is not last_observer or observer_count != index + 1:
                raise AssertionError('每批须创建自己的新observer')
            outputs = train_one_step(given_model, batch, given_optimizer, observe)
            if len(observe.stages) != 3:
                raise AssertionError('本批三个观测阶段未完成')
            actual = {'step_1based': index + 1, 'batch_size': len(row_groups[index]),
                      'pair_ids': [r['pair_id'] for r in row_groups[index]],
                      'batch_shape': list(batch['input_ids'].shape),
                      'loss': outputs.loss.item(), 'stages': observe.stages}
            calls.append(id(batch))
            report['steps'].append(actual)
            write_report(output / 'training_log.json', report)
            if (index + 1) % 16 == 0 or index == 0 or index + 1 == len(batches):
                print(f'TRAIN_PROGRESS {index+1}/{len(batches)} loss={actual["loss"]:.6f}', flush=True)
            return outputs

        mark = time.perf_counter()
        records = train_one_epoch(model, batches, optimizer, make_observer, traced_step)
        report['epoch_seconds_including_observer_and_log_io'] = time.perf_counter() - mark
        if calls != [id(batch) for batch in batches] or len(calls) != cfg['train_steps']:
            raise AssertionError('训练未覆盖全部固定批次')
        if last_observer is None or last_observer.handles:
            raise AssertionError('最后一批须finish，释放检查器回调')
        check_records(records, report['steps'])
        if any(not torch.equal(batch[key], saved[key]) for batch, saved in zip(batches, originals) for key in batch):
            raise AssertionError('本人循环修改了输入batch')
        if sha(SUPPORT / 'student_epoch.py') != report['student_epoch_sha256'] or sha(OLD / 'student_step.py') != report['student_step_sha256']:
            raise AssertionError('运行途中学生源码变化；本次结果不可混用')
        report.update({'formal_epoch_completed': True, 'actual_samples': sum(r['batch_size'] for r in records),
                       'actual_updates': len(records), 'epoch_records': records,
                       'mean_training_loss_sample_weighted': sum(r['loss'] * r['batch_size'] for r in records) / len(rows)})
        mark = time.perf_counter()
        checkpoint = output / 'checkpoint'
        model.save_pretrained(checkpoint)
        tokenizer.save_pretrained(checkpoint)
        report['save_seconds'] = time.perf_counter() - mark
        report['checkpoint_files'] = {p.name: {'sha256': sha(p), 'bytes': p.stat().st_size}
                                       for p in sorted(checkpoint.iterdir()) if p.is_file()}
        if 'model.safetensors' not in report['checkpoint_files']:
            raise AssertionError('未找到训练后的权重文件')
        write_report(output / 'config_used.json', cfg)
        write_report(output / 'manifest_used.json', manifest)
        report.update({'status': 'FORMAL_TRAIN_SAVED', 'formal_checkpoint_saved': True,
                       'checkpoint': str(checkpoint), 'process_seconds': time.perf_counter() - started})
        write_report(output / 'training_log.json', report)
        print(f'FORMAL_TRAIN_SAVED samples={len(rows)} updates={len(records)}', flush=True)
        print(f'CHECKPOINT={checkpoint}', flush=True)
        print('FULL_DEV_EVAL_PENDING; RELOAD_PARITY_PENDING; TEST_NOT_OPENED', flush=True)
    except BaseException as exc:
        report.update({'status': 'FAILED', 'error_type': type(exc).__name__, 'error': str(exc),
                       'process_seconds': time.perf_counter() - started})
        write_report(output / 'training_log.json', report)
        raise
    finally:
        if last_observer is not None:
            last_observer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=('check', 'train'))
    parser.add_argument('--batch-size', type=int, choices=(1, 2), default=None,
                        help='显式选择每次更新的句对数，并记录与固定来源配置的差异')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT / 'formal_20261124_01')
    args = parser.parse_args()
    from student_epoch import train_one_epoch
    if student_pending(train_one_epoch):
        print('STUDENT_TODO: 先本人填写本项目student_epoch.py；未加载模型、未创建正式运行目录。')
        return 2
    cfg, manifest = read_locked()
    cfg = execution_configuration(cfg, len(manifest['train']), args.batch_size)
    checked = subprocess.run([sys.executable, '-X', 'utf8', str(SUPPORT / 'check_epoch.py'),
                              '--batch-size', str(cfg['batch_size'])], check=False)
    if checked.returncode:
        print('EPOCH_CHECK_FAILED: 先由本人定位首个失败，再进行正式训练。')
        return checked.returncode
    if args.stage == 'check':
        print(f'FORMAL_READY train={len(manifest["train"])} dev={len(manifest["dev"])} '
              f'batch={cfg["batch_size"]} updates={cfg["train_steps"]}; NO_FORMAL_TRAINING')
        return 0
    output = require_new_output(args.output_dir)
    train(output, cfg, manifest, train_one_epoch)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
