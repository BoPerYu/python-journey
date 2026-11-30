"""W10D1 外围：固定 LCQMC 子集、校验来源、查看真实 token 输入；不训练模型。"""
from pathlib import Path
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import random
import sys

WORKSPACE = Path('D:/Desktop/校/计算机')
ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / 'artifacts/w10/preparation'
DATA = WORKSPACE / 'datasets/LCQMC'
MODEL = ROOT.parent / 'models/chinese-macbert-base'
OLD_DEV500 = ROOT.parent / 'w8-d1/artifacts/sample_manifest.json'


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def save_new_or_same(path, obj):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != json.loads(json.dumps(obj, allow_nan=False)):
            raise ValueError(f'已有产物不同，拒绝覆盖：{path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def canonical(row):
    return tuple(sorted((row['text_a'], row['text_b'])))


def read_source(path, split):
    path = Path(path)
    if split not in ('train', 'dev') or path.name != f'{split}.txt':
        raise ValueError('只接受对应的 train.txt 或 dev.txt，禁止 test')
    groups = defaultdict(list)
    labels = Counter()
    with path.open(encoding='utf-8-sig') as handle:
        for line_number, line in enumerate(handle, 1):
            fields = line.rstrip('\r\n').split('\t')
            if len(fields) != 3 or fields[2] not in ('0', '1') or not all(x.strip() for x in fields[:2]):
                raise ValueError(f'{split} 第 {line_number} 行格式错误')
            row = {'pair_id': f'{split}:{line_number:06d}', 'split': split,
                   'source_line_1based': line_number, 'text_a': fields[0],
                   'text_b': fields[1], 'label': int(fields[2])}
            groups[canonical(row)].append(row)
            labels[row['label']] += 1
    if not groups:
        raise ValueError(f'{split} 为空')
    conflicts = {key for key, rows in groups.items() if len({r['label'] for r in rows}) > 1}
    clean = [rows[0] for key, rows in groups.items() if key not in conflicts]
    audit = {'rows': sum(labels.values()), 'labels': dict(labels), 'canonical_pairs': len(groups),
             'duplicate_extra_rows': sum(len(rows) - 1 for rows in groups.values()),
             'conflicting_pair_groups_excluded': len(conflicts)}
    return clean, set(groups), audit


def choose(rows, n, seed):
    ordered = sorted(rows, key=lambda row: row['source_line_1based'])
    random.Random(seed).shuffle(ordered)
    if len(ordered) < n:
        raise ValueError(f'合格样本不足 {n}')
    return ordered[:n]


def build_manifest(data_dir=DATA, train_n=256, dev_n=200, seed=42):
    data_dir = Path(data_dir)
    train, train_keys, train_audit = read_source(data_dir / 'train.txt', 'train')
    dev, dev_keys, dev_audit = read_source(data_dir / 'dev.txt', 'dev')
    # 对整个原始 dev 排除 train 重叠，而不只对本次 dev200 排除。
    train = [row for row in train if canonical(row) not in dev_keys]
    samples = {'train': choose(train, train_n, seed), 'dev': choose(dev, dev_n, seed)}
    return {'schema': 'w10_lcqmc_v1', 'seed': seed, 'id_convention': 'pair_id suffix equals 1-based source_line_1based',
            'scope': 'MacBERT development subset; not independent test or paper reproduction',
            'sources': {split: {'path': str((data_dir / f'{split}.txt').resolve()),
                                'sha256': sha(data_dir / f'{split}.txt')} for split in ('train', 'dev')},
            'policy': {'canonical': 'exact text pair, either order; no Unicode/whitespace normalization',
                       'deduplication': 'keep first source row; exclude all within-split label-conflict groups',
                       'cross_split': 'exclude from train every pair present anywhere in original dev',
                       'sampling': 'independent Random(42) shuffle of each source-line-sorted eligible pool; take prefix',
                       'label_sampling': 'no artificial class balancing', 'test_opened': False},
            'audit': {'train': train_audit, 'dev': dev_audit,
                      'raw_train_dev_overlap_pairs': len(train_keys & dev_keys),
                      'eligible_train_after_dev_exclusion': len(train)},
            'counts': {split: {'n': len(rows), 'labels': dict(Counter(r['label'] for r in rows))}
                       for split, rows in samples.items()}, **samples}


def validate_manifest(manifest):
    if manifest['schema'] != 'w10_lcqmc_v1' or set(manifest['sources']) != {'train', 'dev'}:
        raise ValueError('manifest schema 或划分错误')
    keys = {}
    for split in ('train', 'dev'):
        source = manifest['sources'][split]
        path = Path(source['path'])
        clean, raw_keys, _ = read_source(path, split)
        if sha(path) != source['sha256']:
            raise ValueError(f'{split} 源文件指纹不符')
        by_line = {r['source_line_1based']: r for r in clean}
        rows = manifest[split]
        if not rows or any(by_line.get(r['source_line_1based']) != r for r in rows):
            raise ValueError(f'{split} 行号、内容或标签不符')
        keys[split] = {canonical(r) for r in rows}
        if len(keys[split]) != len(rows) or len({r['pair_id'] for r in rows}) != len(rows):
            raise ValueError(f'{split} 出现重复或反序重复')
        if manifest['counts'][split] != {'n': len(rows), 'labels': dict(Counter(str(r['label']) for r in rows))}:
            # 内存对象可能使用整数键，JSON 重载后的键为字符串。
            normalized = json.loads(json.dumps(manifest['counts'][split]))
            if normalized != {'n': len(rows), 'labels': dict(Counter(str(r['label']) for r in rows))}:
                raise ValueError(f'{split} 计数不符')
        if split == 'dev' and keys['train'] & raw_keys:
            raise ValueError('train 与原始 dev 存在句对重叠')
    if keys['train'] & keys['dev']:
        raise ValueError('train/dev 样本重叠')
    expected = build_manifest(Path(manifest['sources']['train']['path']).parent,
                              len(manifest['train']), len(manifest['dev']), manifest['seed'])
    if json.loads(json.dumps(expected)) != json.loads(json.dumps(manifest)):
        raise ValueError('固定抽样顺序或审计字段不符')


def configuration(manifest, manifest_path):
    return {'status': 'CANDIDATE_PENDING_REAL_LENGTH_TIMING', 'manifest': str(manifest_path.resolve()),
            'manifest_sha256': sha(manifest_path), 'model_dir': str(MODEL),
            'model_repo': 'hfl/chinese-macbert-base',
            'model_revision': 'a986e004d2a7f2a1c2f5a3edef4e20604a974ed1',
            'seed': 42, 'device': 'cpu', 'threads': 4, 'batch_size': 2, 'eval_batch_size': 2,
            'max_length': 128, 'padding': 'longest_in_each_batch', 'truncation': 'longest_first',
            'learning_rate': 2e-5, 'optimizer': 'AdamW', 'weight_decay': 0.0, 'epochs': 1,
            'scheduler': None, 'gradient_accumulation_steps': 1, 'shuffle_seed_epoch1': 42,
            'drop_last': False, 'label_to_meaning': {'0': '不匹配', '1': '匹配'},
            'decision': 'argmax logits, ties select class 0; no threshold tuning',
            'checkpoint_selection': 'final epoch only; no dev-based checkpoint choice',
            'train_steps': (len(manifest['train']) + 1) // 2,
            'dev_batches': (len(manifest['dev']) + 1) // 2,
            'metrics': ['accuracy', 'macro_f1_zero_division_0', 'confusion_matrix_true_rows_pred_columns_0_1'],
            'timing': {'training_steps': 6, 'warmup_steps': 1, 'eval_batches': 6,
                       'sample_order': 'first six batches of epoch1 order; also report full length distribution',
                       'measure_separately': ['imports', 'model_load', 'tokenization', 'train_steps', 'eval_forward', 'save', 'reload']},
            'scope': manifest['scope']}


def prepare(output):
    for name, sizes in [('candidate', (256, 200)), ('fallback', (128, 100))]:
        manifest = build_manifest(train_n=sizes[0], dev_n=sizes[1])
        path = output / f'manifest_{name}.json'
        save_new_or_same(path, manifest)
        validate_manifest(manifest)
        save_new_or_same(output / f'config_{name}.json', configuration(manifest, path))
        print(f'MANIFEST_OK {name} train={sizes[0]} dev={sizes[1]} labels={manifest["counts"]}', flush=True)
    old = json.loads(OLD_DEV500.read_text(encoding='utf-8'))
    if old['data_hashes'] != {f'{s}.txt': manifest['sources'][s]['sha256'] for s in ('train', 'dev')}:
        raise ValueError('旧 dev500 数据源指纹不符')
    old_keys = {tuple(sorted((r['s1'], r['s2']))) for r in old['sample']}
    primary = json.loads((output / 'manifest_candidate.json').read_text(encoding='utf-8'))
    overlap = [r['pair_id'] for r in primary['dev'] if canonical(r) in old_keys]
    save_new_or_same(output / 'old_dev500_overlap.json',
                     {'old_manifest': str(OLD_DEV500), 'old_manifest_sha256': sha(OLD_DEV500),
                      'old_dev500_n': len(old['sample']), 'candidate_dev_n': len(primary['dev']),
                      'canonical_overlap_n': len(overlap), 'candidate_overlap_ids': overlap,
                      'interpretation': 'All W10 dev scores are developmental; old Qwen dev500 stays diagnostic.'})
    print(f'DEV500_OVERLAP {len(overlap)}; TEST_NOT_OPENED')


def inspect_tokens(output):
    # 导入和本地 tokenizer 加载不属于训练步耗时。这里不加载模型权重。
    from transformers import BertTokenizer
    import torch
    manifest_path = output / 'manifest_candidate.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    validate_manifest(manifest)
    provenance = json.loads((MODEL / 'download_manifest.json').read_text(encoding='utf-8'))
    for name, item in provenance['files'].items():
        if sha(MODEL / name) != item['sha256']:
            raise ValueError(f'模型文件指纹变化：{name}')
    if provenance['revision'] != 'a986e004d2a7f2a1c2f5a3edef4e20604a974ed1':
        raise ValueError('模型 revision 不符')
    tokenizer = BertTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    length_report = {}
    all_lengths = {}
    for split in ('train', 'dev'):
        lengths = [len(tokenizer(r['text_a'], r['text_b'], truncation=False)['input_ids']) for r in manifest[split]]
        all_lengths[split] = lengths
        ordered = sorted(lengths)
        length_report[split] = {'n': len(lengths), 'min': min(lengths), 'max': max(lengths),
                                'median': ordered[len(ordered)//2], 'p95_nearest_rank': ordered[(95*len(ordered)+99)//100-1],
                                'over64': sum(x > 64 for x in lengths), 'over128': sum(x > 128 for x in lengths)}
    epoch_rows = list(manifest['train'])
    random.Random(42).shuffle(epoch_rows)
    rows = epoch_rows[:2]
    encoded = dict(tokenizer([r['text_a'] for r in rows], [r['text_b'] for r in rows],
                             padding=True, truncation=True, max_length=128, return_tensors='pt'))
    encoded['labels'] = torch.tensor([r['label'] for r in rows], dtype=torch.long)
    if any(t.dtype != torch.long or t.device.type != 'cpu' for t in encoded.values()):
        raise AssertionError('batch 类型或设备不符')
    save_new_or_same(output / 'token_audit.json', {'manifest_sha256': sha(manifest_path),
                     'model_provenance_sha256': sha(MODEL / 'download_manifest.json'),
                     'model_files_verified': list(provenance['files']), 'lengths': length_report,
                     'per_sample_lengths': {s: dict(zip([r['pair_id'] for r in manifest[s]], all_lengths[s])) for s in all_lengths},
                     'training_executed': False, 'model_weights_loaded': False,
                     'torch': torch.__version__, 'python': sys.version.split()[0]})
    save_new_or_same(output / 'first_batch.json', {'rows': rows, 'batch': {k: v.tolist() for k,v in encoded.items()},
                     'shapes': {k: list(v.shape) for k,v in encoded.items()},
                     'untruncated_lengths': [len(tokenizer(r['text_a'], r['text_b'])['input_ids']) for r in rows],
                     'tokens': [tokenizer.convert_ids_to_tokens(v) for v in encoded['input_ids'].tolist()],
                     'expected_model_output_only': {'logits_shape': [len(rows), 2], 'loss_shape': []},
                     'model_forward_executed': False})
    timing_batches = []
    for step in range(6):
        group = epoch_rows[step*2:(step+1)*2]
        lengths = [len(tokenizer(r['text_a'], r['text_b'])['input_ids']) for r in group]
        timing_batches.append({'step_1based': step+1, 'warmup': step == 0,
                               'pair_ids': [r['pair_id'] for r in group],
                               'untruncated_lengths': lengths, 'padded_length': min(128, max(lengths))})
    save_new_or_same(output / 'timing_batches.json', {'train': timing_batches,
                     'eval': [r['pair_id'] for r in manifest['dev'][:12]], 'training_executed': False})
    print(f'TOKEN_AUDIT_OK {length_report}; FIRST_BATCH={[*encoded["input_ids"].shape]}; NO_TRAINING')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=['prepare', 'verify', 'inspect'])
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare(args.output_dir)
    elif args.stage == 'inspect':
        inspect_tokens(args.output_dir)
    else:
        for name in ('candidate', 'fallback'):
            path = args.output_dir / f'manifest_{name}.json'
            manifest = json.loads(path.read_text(encoding='utf-8'))
            validate_manifest(manifest)
            config = json.loads((args.output_dir / f'config_{name}.json').read_text(encoding='utf-8'))
            if config != configuration(manifest, path):
                raise ValueError('配置与固定约定不符')
        print('VERIFY_OK candidate+fallback; TEST_NOT_OPENED')


if __name__ == '__main__':
    main()
