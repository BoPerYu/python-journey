"""Create public result evidence and a selected-model release, without training."""
from pathlib import Path
import csv
import hashlib
import json
import shutil
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'artifacts/w10/autodl_results_20261129_01/large_seed42_20261127_102047_autodl'
TEST = ROOT / 'artifacts/w10/result'
REPORT = ROOT / 'report'
RELEASE = ROOT / 'artifacts/releases/macbert-large-lcqmc-seed42-20261130'
TAG = 'macbert-large-lcqmc-seed42-20261130'
URL = f'https://github.com/BoPerYu/python-journey/releases/tag/{TAG}'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text('utf-8'))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')


def copy(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)
    assert sha(source) == sha(dest)


def prepare():
    if REPORT.exists() or RELEASE.exists():
        raise ValueError('preserve previous delivery; do not overwrite')
    status = read(RUN / 'status.json')
    best = min(status['history'], key=lambda x: (-x['accuracy'], x['epoch']))
    assert best['epoch'] == status['best']['epoch'] == 3
    marker = read(RUN / 'epoch_3/EXPORT_VALID.json')
    for name, digest in marker['files'].items():
        assert sha(RUN / 'epoch_3' / name) == digest
    for name, digest in read(TEST / 'TEST_VALID.json')['files'].items():
        assert sha(TEST / name) == digest
    for epoch in (1, 2, 3):
        copy(RUN / f'epoch_{epoch}/metrics.json', REPORT / f'dev/epoch_{epoch}.json')
    for name in ('metrics.json', 'evaluation.json', 'TEST_VALID.json'):
        copy(TEST / name, REPORT / 'test' / name)
    # Keep row-level evidence without duplicating the dataset texts in the public repo.
    with (TEST / 'predictions.csv').open(encoding='utf-8-sig', newline='') as f:
        predictions = list(csv.DictReader(f))
    with (REPORT / 'test/predictions_by_line.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['source_line_1based', 'label', 'prediction'])
        writer.writeheader()
        writer.writerows({k: row[k] for k in writer.fieldnames} for row in predictions)
    for name in ('status.json', 'identity_autodl.json', 'resume_acceptance.json',
                 'import.json', 'latest.json', 'updates.jsonl'):
        copy(RUN / name, REPORT / 'training' / name)
    latest = read(RUN / 'latest.json')['directory']
    copy(RUN / latest / 'VALID.json', REPORT / 'training/checkpoint_VALID.json')
    for name in ('student_step.py', 'bundle_manifest.json', 'historical_recipe.md', 'model_spec.json'):
        source = RUN / 'provenance_autodl' / name
        if source.is_file():
            copy(source, REPORT / 'training/provenance' / name)
    identity = read(RUN / 'identity_autodl.json')
    write(REPORT / 'recipe.json', identity['recipe'])
    write(REPORT / 'summary.json', dict(
        scope='public MacBERT-large pretrained weights; LCQMC single-seed fine-tuning',
        training_epochs=3, dev_epochs=3, selected_epoch=3,
        selection='dev_accuracy_then_earlier_epoch', dev=best, test=read(TEST / 'metrics.json'),
        test_evaluation_seconds=read(TEST / 'evaluation.json')['seconds'],
        preparation_completed=True, real_training_completed=True, dev_evaluation_completed=True,
        test_evaluation_completed=True, understanding_verified=False, paper_comparison_completed=False,
        release_url=URL, source_path_mapping={
            'w9-macbert': 'w9~w10-macbert', 'w9-qwen-head': 'w9~w10-qwen-head'},
        original_reports_rewritten=False, retraining_performed_for_rename=False))
    RELEASE.mkdir(parents=True)
    staging = RELEASE / 'package'
    staging.mkdir()
    for name, digest in marker['files'].items():
        if name.startswith('model/'):
            copy(RUN / 'epoch_3' / name, staging / name)
    # Upstream pretrained model is Apache-2.0; retain its license and attribution.
    with urllib.request.urlopen('https://raw.githubusercontent.com/ymcui/MacBERT/master/LICENSE', timeout=30) as response:
        license_bytes = response.read()
    (staging / 'LICENSE').write_bytes(license_bytes)
    (staging / 'README_MODEL.md').write_text('''# MacBERT-large LCQMC fine-tuned model

Derived from https://huggingface.co/hfl/chinese-macbert-large at
1cf2677c782975600ce58e2961656b1b29eddbae; upstream project:
https://github.com/ymcui/MacBERT (Apache-2.0, license included).

Modification: LCQMC classification fine-tuning, seed42, 3 epochs, PyTorch FP32.
The backbone and a two-class classification head were trained. This is the
epoch3 model chosen by dev accuracy, not an original-author benchmark model.
Dev Accuracy: 0.9051351965462395. Test Accuracy: 0.8696.
Single-seed result; comparison against the paper remains pending.

Unzip this archive and load the model/ subdirectory with
BertForSequenceClassification and BertTokenizer (Transformers 5.22.1).
No optimizer, scheduler or training RNG is included: this is an inference
export, not a full resumable training checkpoint.

Code, report and evaluation instructions:
https://github.com/BoPerYu/python-journey/tree/main/w9~w10-macbert/report
''', encoding='utf-8', newline='\n')
    manifest = dict(model_files={name.removeprefix('model/'): digest for name, digest in marker['files'].items() if name.startswith('model/')},
                    selected_epoch=3, architecture=dict(layers=24, hidden_size=1024, attention_heads=16),
                    test_sha256=read(TEST / 'evaluation.json')['test_sha256'],
                    test_rows=12500, dev_accuracy=status['best']['accuracy'],
                    test_metrics=read(TEST / 'metrics.json'),
                    pretrained_repo='hfl/chinese-macbert-large',
                    pretrained_revision='1cf2677c782975600ce58e2961656b1b29eddbae')
    write(staging / 'MODEL_MANIFEST.json', manifest)
    copy(staging / 'MODEL_MANIFEST.json', REPORT / 'model_manifest.json')
    copy(staging / 'LICENSE', REPORT / 'UPSTREAM_LICENSE')
    archive = RELEASE / 'macbert-large-lcqmc-seed42-epoch3.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_STORED) as z:
        for p in sorted(staging.rglob('*')):
            if p.is_file():
                z.write(p, p.relative_to(staging).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    digest = sha(archive)
    (RELEASE / 'SHA256SUMS.txt').write_text(f'{digest}  {archive.name}\n', encoding='ascii', newline='\n')
    copy(RELEASE / 'SHA256SUMS.txt', REPORT / 'MODEL_SHA256SUMS.txt')
    write(RELEASE / 'asset.json', dict(name=archive.name, bytes=archive.stat().st_size, sha256=digest, tag=TAG))
    provenance = {}
    for p in sorted(REPORT.rglob('*')):
        if p.is_file():
            provenance[p.relative_to(REPORT).as_posix()] = sha(p)
    write(REPORT / 'evidence_manifest.json', dict(files=provenance,
        note='raw report copies preserve original bytes/paths; predictions_by_line.csv is a derived projection; original full CSV hash is retained in test/TEST_VALID.json'))
    print(json.dumps(dict(report=str(REPORT), archive=str(archive), bytes=archive.stat().st_size, sha256=digest), indent=2))


if __name__ == '__main__':
    prepare()
