"""准备Qwen下一轮候选清单，不编码、不训练，不改W9小试通产物。"""
from pathlib import Path
import argparse
from collections import Counter
import hashlib
import json
import random
import sys

sys.dont_write_bytecode = True
OLD = Path(__file__).resolve().parent
sys.path.insert(0, str(OLD))
from pipeline import DATA, PILOT, canonical, serialize, sha, verify_records
from pipeline import require_same_existing as save_new_or_same
from sample_pairs import load_split, group_by_canonical
DEFAULT_OUTPUT = OLD / 'artifacts/w10/candidate'


def prepare(output):
    hashes = {f'{split}.txt': sha(DATA / f'{split}.txt') for split in ('train', 'dev')}
    pilot = json.loads(PILOT.read_text(encoding='utf-8'))
    if pilot['data_hashes'] != hashes or len(pilot['sample']) != 500:
        raise ValueError('原固定dev500来源变化或条数不符')
    smoke_path = OLD / 'data/smoke_manifest.json'
    smoke = json.loads(smoke_path.read_text(encoding='utf-8'))
    groups = group_by_canonical(load_split(DATA / 'train.txt', 'train'))
    clean = [min(rows, key=lambda r: r.line_number) for rows in groups.values()
             if len({r.label for r in rows}) == 1]
    clean.sort(key=lambda r: r.pair_id)
    threshold = sorted(random.Random(42).sample(clean, 22000)[20000:], key=lambda r: r.pair_id)
    pool_sha = hashlib.sha256('\n'.join(r.pair_id for r in threshold).encode()).hexdigest()
    if pool_sha != smoke['threshold_pool_ids_sha256']:
        raise ValueError('原threshold2000池指纹不符')
    full_dev = load_split(DATA / 'dev.txt', 'dev')
    dev_keys = {tuple(sorted((r.s1, r.s2))) for r in full_dev}
    eligible = [serialize(r) for r in threshold if tuple(sorted((r.s1, r.s2))) not in dev_keys]
    by_id = {r['pair_id']: r for r in eligible}
    # 保留原20条以承接已完成核心；扩展行在看成绩前固定，不按dev表现挑选。
    prefix = smoke['train']
    if len(prefix) != 20 or any(by_id.get(r['pair_id']) != r for r in prefix):
        raise ValueError('原train20有样本不符合全dev排除规则，须先说明差异再制定新方案')
    used = {r['pair_id'] for r in prefix}
    remaining = [r for r in eligible if r['pair_id'] not in used]
    train = prefix + random.Random(42).sample(remaining, 180)
    dev = [{**row, 'pair_id': f"dev:{int(row['line_number']):06d}"} for row in pilot['sample']]
    verify_records(train, dev)
    if {canonical(r) for r in train} & dev_keys:
        raise ValueError('训练样本与原始完整dev重叠')
    cache_path = OLD / 'artifacts/cache.json'
    cache = json.loads(cache_path.read_text(encoding='utf-8'))
    if sha(OLD / 'artifacts/embeddings.npy') != cache['embeddings_sha256']:
        raise ValueError('旧向量文件与缓存元数据指纹不符')
    texts = list(dict.fromkeys(t for row in train + dev for t in (row['s1'], row['s2'])))
    old_texts = set(cache['identity']['texts'])
    manifest = {'schema': 'qwen_head_delivery_candidate_v1',
                'status': 'CANDIDATE_PREPARED_NOT_ENCODED_OR_TRAINED',
                'scope': 'train200 head experiment; used fixed dev500 diagnostic only; no test',
                'seed': 42, 'source_hashes': hashes,
                'fixed_dev500_manifest': str(PILOT), 'fixed_dev500_sha256': sha(PILOT),
                'smoke_manifest_sha256': sha(smoke_path), 'threshold_pool_ids_sha256': pool_sha,
                'selection': 'retain original train20; exclude entire original dev from threshold2000; Random(42).sample remaining 180; dev exactly old fixed500 order',
                'counts': {'train': len(train), 'dev_diagnostic': len(dev),
                           'train_labels': {str(k): v for k, v in Counter(r['label'] for r in train).items()},
                           'dev_labels': {str(k): v for k, v in Counter(r['label'] for r in dev).items()},
                           'eligible_threshold_pool': len(eligible), 'unique_texts': len(texts),
                           'potential_cached_texts': sum(t in old_texts for t in texts),
                           'texts_needing_encode_if_contract_unchanged': sum(t not in old_texts for t in texts)},
                'train': train, 'dev_diagnostic': dev, 'test_opened': False}
    target = output / 'manifest_train200_dev500_candidate.json'
    save_new_or_same(target, manifest)
    save_new_or_same(output / 'candidate_config.json', {
        'status': 'PROPOSAL_REQUIRES_ENCODING_TIME_CHECK', 'manifest': str(target),
        'manifest_sha256': sha(target), 'frozen_qwen': True,
        'encoding_contract_to_reverify_before_cache_reuse': cache['identity']['encoding'],
        'pair_features': ['absolute_difference', 'elementwise_product'],
        'head': {'type': 'sklearn.LogisticRegression', 'C': 1.0, 'solver': 'lbfgs',
                 'max_iter': 1000, 'random_state': 42, 'class_weight': None, 'tol': 0.0001},
        'train_only_fit': True, 'decision': 'classifier.predict; no dev threshold tuning',
        'old_cache_metadata_sha256': sha(cache_path),
        'old_embeddings_sha256': cache['embeddings_sha256'],
        'reuse_condition': 'same text and verified model files, tokenization, pooling, normalization, dtype and versions; record reused and new row IDs',
        'resource_policy': 'short timing on candidate text lengths before full encode; no unbounded run; no train2000 in this round',
        'metrics': ['accuracy', 'macro_f1', 'confusion_matrix_labels_0_1'],
        'existing_w9_pipeline_accepts_candidate_manifest': False,
        'note': 'W9 CLI enforces20/20; candidate needs a separate peripheral runner before use',
        'test_opened': False})
    print('QWEN_CANDIDATE_READY ' + json.dumps(manifest['counts'], ensure_ascii=False), flush=True)
    print('NO_MODEL_LOADED; NO_ENCODING; NO_HEAD_FIT; TEST_NOT_OPENED', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    allowed = (OLD / 'artifacts').resolve()
    target = args.output_dir.resolve()
    if not target.is_relative_to(allowed) or target == allowed:
        parser.error('候选产物须放在本项目artifacts的子目录')
    prepare(target)
