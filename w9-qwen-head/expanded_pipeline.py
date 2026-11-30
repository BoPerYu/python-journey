"""Independent fixed train200/dev500 peripheral runner; student_head stays unchanged.

CPU float32 only. A future CUDA port must create a different contract/cache.
No original test access, dev tuning, or old vector mixing.
"""
from pathlib import Path
import argparse
from collections import Counter
import contextlib
import csv
from datetime import datetime, timezone
from importlib.metadata import version
import io
import json
import os
import platform
import tempfile
import time
import warnings

import numpy as np
import pipeline as old

ROOT = Path(__file__).resolve().parent
CANDIDATE = ROOT / 'artifacts/w10/candidate'
PACKAGES = ('torch', 'numpy', 'sentence-transformers', 'transformers', 'tokenizers',
            'scikit-learn', 'joblib', 'safetensors', 'huggingface-hub')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, obj):
    """Exclusive creation: a run never silently overwrites evidence."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def environment():
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'packages': {p: version(p) for p in PACKAGES}}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_manifest(obj):
    require(obj['status'] == 'CANDIDATE_PREPARED_NOT_ENCODED_OR_TRAINED', 'candidate status changed')
    require(not obj['test_opened'], 'test must remain unopened')
    for key, n, labels in [('train', 200, {0: 79, 1: 121}),
                           ('dev_diagnostic', 500, {0: 278, 1: 222})]:
        rows = obj[key]
        require(len(rows) == n, f'{key} count mismatch')
        require(dict(Counter(r['label'] for r in rows)) == labels, 'label counts mismatch')
        require(len({r['pair_id'] for r in rows}) == n, 'duplicate pair id')
        require(len({old.canonical(r) for r in rows}) == n, 'duplicate canonical pair')
    require(not ({old.canonical(r) for r in obj['train']} &
                 {old.canonical(r) for r in obj['dev_diagnostic']}), 'split overlap')
    require(len(old.text_layout(obj)[0]) == 1392, 'unique text count mismatch')


def candidate():
    path = CANDIDATE / 'manifest_train200_dev500_candidate.json'
    config = read(CANDIDATE / 'candidate_config.json')
    require(old.sha(path) == config['manifest_sha256'], 'manifest hash mismatch')
    obj = read(path)
    validate_manifest(obj)
    return obj, config, path


def audit(out, model_dir):
    from prepare_qwen_candidate import prepare
    obj, config, path = candidate()
    # Reconstruct selection against train + entire dev, never test; temporary outputs only.
    with tempfile.TemporaryDirectory(prefix='qwen_candidate_audit_') as tmp:
        with contextlib.redirect_stdout(io.StringIO()):
            prepare(Path(tmp))
        require(read(Path(tmp) / path.name) == obj, 'selection reconstruction mismatch')
    contract = old.encoding_contract(model_dir)
    require(contract == config['encoding_contract_to_reverify_before_cache_reuse'], 'model/contract drift')
    meta_path, vec_path = ROOT / 'artifacts/cache.json', ROOT / 'artifacts/embeddings.npy'
    meta = read(meta_path)
    require(old.sha(meta_path) == config['old_cache_metadata_sha256'], 'old metadata changed')
    require(old.sha(vec_path) == config['old_embeddings_sha256'] == meta['embeddings_sha256'], 'old vectors changed')
    old.check_embeddings(np.load(vec_path, allow_pickle=False), 80)
    require(old.sha(ROOT / 'student_head.py') == read(ROOT / 'artifacts/head_report.json')['student_source_sha256'],
            'student core changed since smoke report')
    texts, _ = old.text_layout(obj)
    report = {'status': 'EXPANDED_PREPARATION_VERIFIED', 'timestamp_utc': datetime.now(timezone.utc).isoformat(),
              'manifest_sha256': old.sha(path), 'config_sha256': old.sha(CANDIDATE / 'candidate_config.json'),
              'counts': obj['counts'], 'selection': obj['selection'], 'selection_reconstructed': True,
              'model_contract': contract, 'environment': environment(), 'old_cache_versions': meta['versions'],
              'old_cache_sha256': old.sha(vec_path), 'old_metadata_sha256': old.sha(meta_path),
              'potential_text_overlap': sum(t in set(meta['identity']['texts']) for t in texts),
              'reuse_decision': 'REENCODE_ALL_1392: historical transformers/tokenizers versions not recorded',
              'student_source_sha256': old.sha(ROOT / 'student_head.py'),
              'actual_encoding': False, 'actual_fit': False, 'diagnostic_evaluation': False,
              'student_understanding': 'NOT_ASSESSED', 'test_opened': False,
              'teacher_other_training_requirements': 'UNKNOWN',
              'weekly_shared_hours_limit': 20, 'weekend_daily_hours_limit': 3, 'hours_already_used': None}
    save(out / 'audit.json', report)
    print('AUDIT_OK model_files=11 selection_reconstructed=True reuse_old_rows=0', flush=True)


def load_model(model_dir, texts):
    print('IMPORT torch / sentence_transformers (offline)', flush=True)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    from sentence_transformers import SentenceTransformer
    print('LOAD local CPU float32 model', flush=True)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    start = time.perf_counter()
    model = SentenceTransformer(str(model_dir), device='cpu', local_files_only=True,
                                model_kwargs={'dtype': torch.float32})
    model.max_seq_length = 512
    model.default_prompt_name = None
    model.requires_grad_(False)
    model.eval()
    load_seconds = time.perf_counter() - start
    print(f'MODEL_LOADED seconds={load_seconds:.3f}', flush=True)
    require({str(p.dtype) for p in model.parameters()} == {'torch.float32'}, 'parameter dtype mismatch')
    require({p.device.type for p in model.parameters()} == {'cpu'}, 'device mismatch')
    require(model.get_embedding_dimension() == 1024, 'dimension mismatch')
    pooling = model[1].get_config_dict()
    require(pooling.get('pooling_mode') == 'lasttoken', 'pooling mismatch')
    require(type(model[2]).__name__ == 'Normalize', 'Normalize module missing')
    lengths = [len(x) for x in model.tokenizer(texts, truncation=False)['input_ids']]
    require(max(lengths) <= 512, 'long text requires explicit truncation decision')
    # Fingerprint actual ST tokenization, not just tokenizer files.
    tokens = model.preprocess(texts)
    import hashlib
    digest = hashlib.sha256()
    for key in sorted(tokens):
        digest.update(key.encode())
        value = tokens[key]
        if isinstance(value, torch.Tensor):
            digest.update(str(tuple(value.shape)).encode())
            digest.update(value.cpu().numpy().tobytes())
        else:
            digest.update(json.dumps(value, sort_keys=True, ensure_ascii=False).encode())
    runtime = {'pooling': pooling, 'modules': [type(m).__name__ for m in model],
               'tokenizer_class': type(model.tokenizer).__name__,
               'padding_side': model.tokenizer.padding_side, 'truncation_side': model.tokenizer.truncation_side,
               'special_tokens_map': model.tokenizer.special_tokens_map,
               'default_prompt_name': model.default_prompt_name, 'applied_prompt': None,
               'max_seq_length': model.max_seq_length, 'parameter_dtype': 'float32',
               'output_dtype': 'float32', 'actual_tokenization_sha256': digest.hexdigest(),
               'length_percentiles': np.percentile(lengths, [0, 50, 90, 95, 100]).tolist(),
               'truncated_texts': 0, 'torch_threads': torch.get_num_threads(),
               'device': 'cpu', 'seed': 42, 'batch_size': 2, 'outer_chunk_size': 32,
               'batch_order': 'manifest text order in chunks of 32; ST sorts within each chunk',
               'attention_implementation': model[0].auto_model.config._attn_implementation,
               'torch_build_config': torch.__config__.show(),
               'normalization': 'ST Normalize module then explicit numpy float32 L2',
               'model_config_dtype_is_not_runtime_dtype': True}
    return model, lengths, runtime, load_seconds


def encode_rows(model, texts):
    import torch
    with torch.inference_mode():
        vectors = model.encode(texts, batch_size=2, normalize_embeddings=False,
                               convert_to_numpy=True, show_progress_bar=False,
                               prompt_name=None, prompt=None)
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    require(np.all(norms > 0), 'zero norm')
    vectors = np.asarray(vectors / norms, dtype=np.float32)
    old.check_embeddings(vectors, len(texts))
    return vectors


def verify_audit(out, config, path, model_dir):
    report = read(out / 'audit.json')
    require(report['manifest_sha256'] == old.sha(path), 'audit manifest drift')
    require(report['config_sha256'] == old.sha(CANDIDATE / 'candidate_config.json'), 'config drift')
    require(report['model_contract'] == old.encoding_contract(model_dir) ==
            config['encoding_contract_to_reverify_before_cache_reuse'], 'model drift')
    require(report['student_source_sha256'] == old.sha(ROOT / 'student_head.py'), 'core drift')
    return report


def encoding_stage(out, model_dir, full, budget):
    obj, config, path = candidate()
    audit_report = verify_audit(out, config, path, model_dir)
    require(environment() == audit_report['environment'], 'environment changed since audit')
    target = out / ('cache.json' if full else 'probe.json')
    require(not target.exists() and not (out / 'embeddings.npy').exists(), 'use fresh output/run; no overwrite')
    texts, _ = old.text_layout(obj)
    model, lengths, runtime, load_seconds = load_model(model_dir, texts)
    print('TOKENIZATION_OK; fingerprint frozen parameters', flush=True)
    before = old.fingerprint_parameters(model)
    # 32 length-stratified texts, including shortest and longest; no label-based choice.
    order = np.argsort(lengths, kind='stable')
    ids = [int(order[i]) for i in np.linspace(0, len(order)-1, 32, dtype=int)]
    start = time.perf_counter()
    print('ENCODE_PROBE 32 texts', flush=True)
    encode_rows(model, [texts[i] for i in ids])
    probe_seconds = time.perf_counter() - start
    estimate = probe_seconds * len(texts) / len(ids)
    report = {'status': 'ENCODING_TIME_PROBE_ONLY', 'environment': environment(),
              'encoding_contract': audit_report['model_contract'], 'runtime': runtime,
              'manifest_sha256': old.sha(path), 'probe_text_ids': ids, 'probe_seconds': probe_seconds,
              'load_seconds': load_seconds, 'estimated_full_encode_seconds': estimate,
              'estimate_caveat': 'length-stratified pilot; actual batches and CPU load may differ',
              'all_requires_grad_false': all(not p.requires_grad for p in model.parameters()),
              'all_grad_none': all(p.grad is None for p in model.parameters()),
              'frozen_weights_before': before, 'frozen_weights_after': old.fingerprint_parameters(model),
              'actual_fit': False, 'test_opened': False}
    require(report['frozen_weights_before'] == report['frozen_weights_after'], 'weights changed')
    if not full:
        save(target, report)
        print(f'PROBE_OK seconds={probe_seconds:.3f} estimate_full={estimate:.1f}s max_tokens={max(lengths)}', flush=True)
        return
    previous = read(out / 'probe.json')
    require(previous['environment'] == environment() and previous['runtime'] == runtime and
            previous['encoding_contract'] == audit_report['model_contract'] and
            previous['manifest_sha256'] == old.sha(path), 'probe/encode contract drift')
    require(max(estimate, previous['estimated_full_encode_seconds']) * 1.5 <= budget,
            'estimate exceeds budget with 1.5x allowance; stop before full encoding')
    start = time.perf_counter()
    chunks = []
    # Progress persists on failure; incomplete cache is never accepted by fit.
    with (out / 'encoding_progress.jsonl').open('x', encoding='utf-8') as log:
        for offset in range(0, len(texts), 32):
            require(time.perf_counter() - start < budget, 'encoding time budget exhausted')
            chunks.append(encode_rows(model, texts[offset:offset+32]))
            event = {'completed': min(offset+32, len(texts)), 'elapsed_seconds': time.perf_counter()-start}
            log.write(json.dumps(event) + '\n')
            log.flush()
            print(f"ENCODE {event['completed']}/{len(texts)} elapsed={event['elapsed_seconds']:.1f}s", flush=True)
    seconds = time.perf_counter() - start
    vectors = np.concatenate(chunks)
    old.check_embeddings(vectors, len(texts))
    after = old.fingerprint_parameters(model)
    require(before == after and all(not p.requires_grad and p.grad is None for p in model.parameters()), 'freeze failure')
    with (out / 'embeddings.npy').open('xb') as handle:
        np.save(handle, vectors, allow_pickle=False)
    report.update(status='EXPANDED_CACHE_READY', identity={'manifest_sha256': old.sha(path), 'texts': texts,
                  'encoding': audit_report['model_contract']}, encode_seconds=seconds, shape=list(vectors.shape),
                  embeddings_sha256=old.sha(out / 'embeddings.npy'), frozen_weights_after=after,
                  reused_old_row_ids=[], new_row_ids=list(range(len(texts))), row_id_base=0,
                  probe_report_sha256=old.sha(out / 'probe.json'), runner_sha256=old.sha(Path(__file__)))
    save(target, report)
    print(f'CACHE_READY shape={vectors.shape} encode_seconds={seconds:.3f}', flush=True)


def load_cache(out, obj, path):
    meta = read(out / 'cache.json')
    texts, index = old.text_layout(obj)
    require(meta['status'] == 'EXPANDED_CACHE_READY', 'cache incomplete')
    require(meta['identity']['manifest_sha256'] == old.sha(path) and meta['identity']['texts'] == texts, 'cache row identity mismatch')
    require(old.sha(out / 'embeddings.npy') == meta['embeddings_sha256'], 'cache hash mismatch')
    require(meta['frozen_weights_before'] == meta['frozen_weights_after'] and
            meta['all_requires_grad_false'] and meta['all_grad_none'], 'freeze evidence mismatch')
    vectors = np.load(out / 'embeddings.npy', allow_pickle=False)
    old.check_embeddings(vectors, len(texts))
    return meta, vectors, index


def fit(out):
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
    from sklearn.exceptions import ConvergenceWarning
    from student_head import make_pair_features, fit_head
    obj, config, path = candidate()
    audit_report = read(out / 'audit.json')
    require(old.sha(ROOT / 'student_head.py') == audit_report['student_source_sha256'], 'core drift')
    require(old.sha(CANDIDATE / 'candidate_config.json') == audit_report['config_sha256'], 'config drift')
    require(not any((out / n).exists() for n in ['head.joblib', 'head_report.json', 'dev500_predictions.csv']), 'fit output exists')
    meta, vectors, index = load_cache(out, obj, path)
    require(meta['identity']['encoding'] == audit_report['model_contract'] and
            meta['environment'] == audit_report['environment'], 'cache/audit contract mismatch')
    arrays = []
    for split in ['train', 'dev_diagnostic']:
        rows = obj[split]
        left = np.stack([vectors[index[r['s1']]] for r in rows])
        right = np.stack([vectors[index[r['s2']]] for r in rows])
        arrays.append((old.validate_features(make_pair_features, left, right),
                       np.array([r['label'] for r in rows], dtype=np.int64)))
    train, labels = arrays[0]
    dev, dev_labels = arrays[1]
    classifier = LogisticRegression(**{k: v for k, v in config['head'].items() if k != 'type'})
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        require(fit_head(classifier, train.copy(), labels.copy()) is classifier, 'fit must return same object')
    seconds = time.perf_counter() - start
    require(classifier.classes_.tolist() == [0, 1] and classifier.n_features_in_ == 2048, 'head mismatch')
    predictions, probabilities = classifier.predict(dev), classifier.predict_proba(dev)[:, 1]
    require(np.isfinite(classifier.coef_).all() and np.any(classifier.coef_ != 0), 'invalid fitted coefficients')
    require(old.sha(out / 'embeddings.npy') == meta['embeddings_sha256'], 'cache changed during fit')
    joblib.dump(classifier, out / 'head.joblib')
    require(np.allclose(joblib.load(out / 'head.joblib').predict_proba(dev)[:, 1], probabilities,
                        rtol=0, atol=1e-12), 'reload mismatch')
    with (out / 'dev500_predictions.csv').open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['pair_id', 'label', 'prediction', 'positive_probability'])
        writer.writeheader()
        for row, pred, prob in zip(obj['dev_diagnostic'], predictions, probabilities):
            writer.writerow(dict(pair_id=row['pair_id'], label=row['label'], prediction=int(pred), positive_probability=float(prob)))
    report = {'status': 'EXPANDED_HEAD_FIT_AND_DIAGNOSTIC_COMPLETE', 'train_pairs': 200, 'dev_diagnostic_pairs': 500,
              'train_feature_shape': list(train.shape), 'dev_feature_shape': list(dev.shape),
              'fit_seconds': seconds, 'head': classifier.get_params(), 'n_iter': classifier.n_iter_.tolist(),
              'accuracy': float(accuracy_score(dev_labels, predictions)),
              'macro_f1': float(f1_score(dev_labels, predictions, average='macro', zero_division=0)),
              'confusion_matrix_labels_0_1': confusion_matrix(dev_labels, predictions, labels=[0, 1]).tolist(),
              'cache_unchanged': True, 'reload_prediction_equal': True, 'train_only_fit': True,
              'decision': config['decision'], 'manifest_sha256': old.sha(path),
              'cache_metadata_sha256': old.sha(out / 'cache.json'), 'cache_sha256': meta['embeddings_sha256'],
              'student_source_sha256': old.sha(ROOT / 'student_head.py'), 'runner_sha256': old.sha(Path(__file__)),
              'head_sha256': old.sha(out / 'head.joblib'), 'predictions_sha256': old.sha(out / 'dev500_predictions.csv'),
              'encoding_environment': meta['environment'], 'fit_environment': environment(),
              'environment_difference': meta['environment'] != environment(),
              'diagnostic_only_seen_dev500': True, 'student_interpretation': 'PENDING',
              'student_understanding': 'NOT_ASSESSED', 'teacher_other_training_requirements': 'UNKNOWN',
              'test_opened': False}
    save(out / 'head_report.json', report)
    print(f'HEAD_OK train={train.shape} dev={dev.shape} fit_seconds={seconds:.3f}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=['audit', 'probe', 'encode', 'inspect', 'fit'])
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, default=old.MODEL)
    parser.add_argument('--max-encode-seconds', type=float, default=900)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    # Keep all outputs in an isolated expanded namespace; candidate/old cache cannot be targets.
    allowed = (ROOT / 'artifacts/w10/expanded').resolve()
    require(out.is_relative_to(allowed) and out != allowed, 'output must be artifacts/w10/expanded/<unique-run>')
    require(args.max_encode_seconds > 0, 'budget must be positive')
    out.mkdir(parents=True, exist_ok=True)
    import faulthandler
    with (out / f'{args.stage}_startup_trace_{time.time_ns()}.log').open('x', encoding='utf-8') as trace:
        faulthandler.dump_traceback_later(60, repeat=True, file=trace)
        try:
            run_stage(args, out)
        finally:
            faulthandler.cancel_dump_traceback_later()


def run_stage(args, out):
    if args.stage == 'audit':
        audit(out, args.model_dir)
    elif args.stage in ('probe', 'encode'):
        encoding_stage(out, args.model_dir, args.stage == 'encode', args.max_encode_seconds)
    elif args.stage == 'fit':
        fit(out)
    else:
        obj, _, path = candidate()
        _, vectors, _ = load_cache(out, obj, path)
        print(f'CACHE_INSPECT_OK shape={vectors.shape} dtype={vectors.dtype}')


if __name__ == '__main__':
    main()
