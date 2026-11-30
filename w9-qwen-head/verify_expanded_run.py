"""Read-only independent artifact recount; writes only a new verification report."""
import argparse
import csv
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

import expanded_pipeline as runner
from student_head import make_pair_features


def verify(out):
    obj, config, path = runner.candidate()
    meta, vectors, index = runner.load_cache(out, obj, path)
    report = runner.read(out / 'head_report.json')
    audit = runner.read(out / 'audit.json')
    checks = {}
    checks['cache_metadata_hash'] = runner.old.sha(out / 'cache.json') == report['cache_metadata_sha256']
    checks['manifest_hash'] = runner.old.sha(path) == report['manifest_sha256']
    checks['head_hash'] = runner.old.sha(out / 'head.joblib') == report['head_sha256']
    checks['predictions_hash'] = runner.old.sha(out / 'dev500_predictions.csv') == report['predictions_sha256']
    checks['student_unchanged'] = runner.old.sha(runner.ROOT / 'student_head.py') == audit['student_source_sha256'] == report['student_source_sha256']
    checks['old_vectors_unchanged'] = runner.old.sha(runner.ROOT / 'artifacts/embeddings.npy') == audit['old_cache_sha256']
    checks['old_metadata_unchanged'] = runner.old.sha(runner.ROOT / 'artifacts/cache.json') == audit['old_metadata_sha256']
    checks['all_rows_new'] = meta['reused_old_row_ids'] == [] and meta['new_row_ids'] == list(range(1392))
    checks['cpu_float32'] = meta['runtime']['device'] == 'cpu' and meta['runtime']['parameter_dtype'] == 'float32' and vectors.dtype == np.float32
    rows = obj['dev_diagnostic']
    left = np.stack([vectors[index[r['s1']]] for r in rows])
    right = np.stack([vectors[index[r['s2']]] for r in rows])
    head = joblib.load(out / 'head.joblib')
    for name, value in config['head'].items():
        if name != 'type':
            checks['head_param_' + name] = head.get_params()[name] == value
    probabilities = head.predict_proba(make_pair_features(left, right))[:, 1]
    predictions = head.predict(make_pair_features(left, right))
    checks['swapped_predictions'] = np.allclose(head.predict_proba(make_pair_features(right, left))[:, 1], probabilities, rtol=0, atol=1e-12)
    with (out / 'dev500_predictions.csv').open(encoding='utf-8', newline='') as handle:
        saved = list(csv.DictReader(handle))
    checks['row_count'] = len(saved) == 500
    checks['row_ids_labels'] = [(r['pair_id'], int(r['label'])) for r in saved] == [(r['pair_id'], r['label']) for r in rows]
    checks['saved_predictions'] = np.array_equal([int(r['prediction']) for r in saved], predictions)
    checks['saved_probabilities'] = np.allclose([float(r['positive_probability']) for r in saved], probabilities, rtol=0, atol=1e-12)
    labels = np.array([r['label'] for r in rows])
    checks['accuracy_recount'] = accuracy_score(labels, predictions) == report['accuracy']
    checks['macro_f1_recount'] = f1_score(labels, predictions, average='macro', zero_division=0) == report['macro_f1']
    checks['confusion_recount'] = confusion_matrix(labels, predictions, labels=[0, 1]).tolist() == report['confusion_matrix_labels_0_1']
    checks = {key: bool(value) for key, value in checks.items()}
    result = {'status': 'INDEPENDENT_ARTIFACT_REVIEW_OK' if all(checks.values()) else 'FAILED',
              'checks': checks, 'passed': sum(checks.values()), 'total': len(checks),
              'preparation': 'VERIFIED', 'real_encoding': 'COMPLETE', 'real_head_fit': 'COMPLETE',
              'seen_dev500_diagnostic': 'RECOUNTED', 'student_interpretation': 'PENDING',
              'student_understanding': 'NOT_ASSESSED', 'test_opened': False,
              'head_report_sha256': runner.old.sha(out / 'head_report.json'),
              'verifier_sha256': runner.old.sha(Path(__file__))}
    runner.save(out / 'verification.json', result)
    runner.require(all(checks.values()), 'independent artifact review failed; see verification.json')
    print(f"REVIEW_OK {result['passed']}/{result['total']}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    verify(parser.parse_args().output_dir.resolve())
