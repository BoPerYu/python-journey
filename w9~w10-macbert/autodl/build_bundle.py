"""Offline build: include the verified large PyTorch weights, data, scripts and operator guide."""
from pathlib import Path
import argparse
import ast
import json
import shutil
import zipfile

import training_support as s

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'autodl'
SOURCE_VERSIONS = [
    'formal_large_candidate_20261127_01',
    'formal_large_save200_20261128_01',
    'formal_large_save200_20261128_02',
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT/'artifacts/w10/autodl_large_500_20261128_02')
    p.add_argument('--model-dir', type=Path, default=Path('D:/Code/chinese-macbert-large'))
    p.add_argument('--data-dir', type=Path, default=Path('D:/Desktop/校/计算机/datasets/LCQMC'))
    a = p.parse_args()
    out = a.output.resolve()
    if not out.is_relative_to((ROOT/'artifacts').resolve()):
        raise ValueError('output belongs in project artifacts')
    if shutil.disk_usage(out.parent if out.parent.exists() else ROOT).free < 4*1024**3:
        raise RuntimeError('need >=4 GiB local free space to stage bundle and archive')
    if out.exists():
        allowed_preparation = {'colab_reconstructed', 'actual_colab_checkpoint_verification.json',
                               'colab_resume.zip', 'colab_resume.json'}
        if any(path.name not in allowed_preparation for path in out.iterdir()):
            raise ValueError('output already contains a build; use a new output directory')
    else:
        out.mkdir(parents=True, exist_ok=False)
    bundle = out/'bundle'
    bundle.mkdir()
    names = ['runner.py', 'training_support.py', 'core_checks.py', 'requirements.txt',
             'setup.sh', 'train_background.sh', 'prepare_colab_transfer.py', 'USER_GUIDE.md']
    for name in names:
        source = SOURCE/name
        if name.endswith('.py'):
            ast.parse(source.read_text('utf-8'))
        shutil.copyfile(source, bundle/name)
    shutil.copyfile(ROOT/'student_step.py', bundle/'student_step.py')
    reference = ROOT/'fixtures/formal_large_candidate_20261127_01'
    spec = json.loads((reference/'model_spec.json').read_text('utf-8'))
    s.write_json(bundle/'model_spec.json', spec)
    model = bundle/'model'
    model.mkdir()
    for name, item in spec['files'].items():
        source = a.model_dir/name
        if s.sha(source) != item['sha256']:
            raise ValueError(f'local pretrained resource changed: {name}')
        shutil.copyfile(source, model/name)
    data = bundle/'data'
    data.mkdir()
    for split, count in [('train', 238766), ('dev', 8802)]:
        source = a.data_dir/f'{split}.txt'
        if s.sha(source) != s.DATA_HASH[split]:
            raise ValueError('original dataset hash changed')
        s.read_rows(source, count)
        shutil.copyfile(source, data/source.name)
    known = {}
    for label in SOURCE_VERSIONS:
        old = ROOT/'fixtures'/label/'bundle_manifest.json'
        record = json.loads(old.read_text('utf-8'))
        if dict(record['recipe'], save_every=500) != s.RECIPE:
            raise ValueError(f'{label}: model training recipe changed')
        for name in ['student_step.py', 'model_spec.json', 'data/train.txt', 'data/dev.txt']:
            if s.sha(bundle/name) != record['files'][name]['sha256']:
                raise ValueError(f'{label}: protected model/data/student source changed: {name}')
        known[s.sha(old)] = dict(label=label, recipe=record['recipe'], files=record['files'])
    s.write_json(bundle/'source_manifests.json', known)
    shutil.copyfile(ROOT/'colab/MacBERT_large_正式运行方案_2026-11-26.md', bundle/'historical_recipe.md')
    files = {path.relative_to(bundle).as_posix(): dict(sha256=s.sha(path), bytes=path.stat().st_size)
             for path in sorted(bundle.rglob('*')) if path.is_file()}
    manifest = dict(platform='autodl', recipe=s.RECIPE, files=files,
                    scope='large LCQMC downstream fine-tuning; resume, not pretraining reproduction',
                    student_core_edited=False, test_included=False)
    s.write_json(bundle/'bundle_manifest.json', manifest)
    archive = out/'macbert_large_autodl_500.zip'
    # Avoid spending CPU time compressing already large binary weights.
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for path in sorted(bundle.rglob('*')):
            if path.is_file():
                z.write(path, path.relative_to(bundle).as_posix())
    for name in ['USER_GUIDE.md', 'prepare_colab_transfer.py']:
        shutil.copyfile(bundle/name, out/name)
    report = dict(status='AUTODL_PACKAGE_BUILT_GPU_NOT_RUN', archive=str(archive),
        archive_bytes=archive.stat().st_size, archive_sha256=s.sha(archive),
        included_large_pytorch_weights=True, model_files_verified=len(spec['files']),
        checkpoint_every_updates=500, student_core_sha256=s.sha(bundle/'student_step.py'),
        supported_colab_manifests=list(known), colab_checkpoint_included=False,
        large_gpu_resume_verified=False, real_training_completed=False, formal_dev_evaluated=False,
        understanding_verified=False)
    s.write_json(out/'build_report.json', report)
    (out/'SHA256SUMS.txt').write_text(report['archive_sha256']+'  '+archive.name+'\n', 'utf-8', newline='\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
