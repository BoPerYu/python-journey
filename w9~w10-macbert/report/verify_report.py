"""Verify the public report without model weights or third-party packages."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parent


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify(root=ROOT):
    manifest = read(root / 'evidence_manifest.json')
    for name, digest in manifest['files'].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or sha(path) != digest:
            raise ValueError(f'public report file fingerprint mismatch: {name}')
    with (root / 'test/predictions_by_line.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 12500:
        raise ValueError('test prediction row count differs')
    cm = [[0, 0], [0, 0]]
    for number, row in enumerate(rows, 1):
        label, prediction = int(row['label']), int(row['prediction'])
        if int(row['source_line_1based']) != number or label not in (0, 1) or prediction not in (0, 1):
            raise ValueError('test row order or class invalid')
        cm[label][prediction] += 1
    accuracy = (cm[0][0] + cm[1][1]) / len(rows)
    f1s = []
    for k in (0, 1):
        denominator = sum(cm[k]) + sum(row[k] for row in cm)
        f1s.append(2 * cm[k][k] / denominator if denominator else 0.0)
    metrics = read(root / 'test/metrics.json')
    if (cm != metrics['confusion_matrix'] or metrics['rows'] != 12500
            or not math.isclose(accuracy, metrics['accuracy'], rel_tol=0, abs_tol=1e-12)
            or not math.isclose(sum(f1s) / 2, metrics['macro_f1'], rel_tol=0, abs_tol=1e-12)):
        raise ValueError('test metrics do not match public predictions')
    status = read(root / 'training/status.json')
    if status['training_epochs'] != 3 or status['evaluation_epochs'] != 3:
        raise ValueError('training/dev not complete')
    for epoch, row in enumerate(status['history'], 1):
        if read(root / f'dev/epoch_{epoch}.json') != {k: v for k, v in row.items() if k != 'epoch'}:
            raise ValueError('dev export differs from training history')
    if status['best']['epoch'] != read(root / 'model_manifest.json')['selected_epoch']:
        raise ValueError('released model selection differs')
    return dict(status='REPORT_VERIFIED', hashed_files=len(manifest['files']),
                prediction_rows=len(rows), accuracy=accuracy, macro_f1=sum(f1s) / 2,
                formal_test_rerun=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-archive', type=Path, help='optional downloaded release ZIP')
    args = parser.parse_args()
    report = verify()
    if args.model_archive:
        expected = (ROOT / 'MODEL_SHA256SUMS.txt').read_text('ascii').split()[0]
        if sha(args.model_archive) != expected:
            raise ValueError('downloaded model archive SHA256 mismatch')
        report['model_archive_sha256_verified'] = True
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
