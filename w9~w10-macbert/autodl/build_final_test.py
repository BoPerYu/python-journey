"""Build a small final-test add-on, without copying any model weights."""
from pathlib import Path
import argparse
import ast
import json
import shutil
import zipfile

import training_support as s

SOURCE = Path(__file__).resolve().parent
PROJECT = SOURCE.parent
RESULTS = PROJECT / 'artifacts/w10/autodl_results_20261129_01/large_seed42_20261127_102047_autodl'
DATA = Path('D:/Desktop/校/计算机/datasets/LCQMC/test.txt')
TEST_SHA = '8969f9c16050f40df9da6f591443a47bc14c17a504a354ee4cc4ab5b9aa303d9'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=PROJECT / 'artifacts/w10/autodl_final_test_20261130_01')
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to((PROJECT / 'artifacts').resolve()):
        raise ValueError('output belongs in project artifacts')
    if output.exists():
        raise ValueError('preserve previous build; choose an unused output directory')
    if s.sha(DATA) != TEST_SHA:
        raise ValueError('original test hash differs')
    s.read_rows(DATA, 12500)
    status = json.loads((RESULTS / 'status.json').read_text('utf-8'))
    best = min(status['history'], key=lambda r: (-r['accuracy'], r['epoch']))
    if best['epoch'] != 3 or status['best'] != dict(epoch=3, accuracy=best['accuracy']):
        raise ValueError('expected recorded dev-selected epoch3')
    export = RESULTS / 'epoch_3'
    marker = json.loads((export / 'EXPORT_VALID.json').read_text('utf-8'))
    run_files = {}
    for name, digest in marker['files'].items():
        if s.sha(export / name) != digest:
            raise ValueError(f'downloaded epoch export corrupted: {name}')
        run_files[f'epoch_3/{name}'] = digest
    for name in ('status.json', 'identity_autodl.json', 'epoch_3/EXPORT_VALID.json'):
        run_files[name] = s.sha(RESULTS / name)
    output.mkdir(parents=True)
    bundle = output / 'bundle'
    bundle.mkdir()
    for name in ('evaluate_test.py', 'training_support.py', 'test_background.sh', 'FINAL_TEST_GUIDE.md'):
        text = (SOURCE / name).read_text('utf-8')
        if name.endswith('.py'):
            ast.parse(text)
        (bundle / name).write_text(text, encoding='utf-8', newline='\n')
    (bundle / 'data').mkdir()
    shutil.copyfile(DATA, bundle / 'data/test.txt')
    files = {p.relative_to(bundle).as_posix(): s.sha(p) for p in bundle.rglob('*') if p.is_file()}
    identity = json.loads((RESULTS / 'identity_autodl.json').read_text('utf-8'))
    s.write_json(bundle / 'test_contract.json', dict(
        selected_epoch=3, selection='dev_accuracy_then_earlier_epoch',
        dev_accuracy=best['accuracy'], test_rows=12500, test_sha256=TEST_SHA,
        test_evaluation_run_during_build=False, package_files=files,
        run_files=run_files, training_recipe=identity['recipe']))
    archive = output / 'macbert_large_final_test.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(bundle.rglob('*')):
            if path.is_file():
                z.write(path, path.relative_to(bundle).as_posix())
    checksum = f'{s.sha(archive)}  {archive.name}\n'
    for name in ('SHA256SUMS.txt', 'FINAL_TEST_SHA256SUMS.txt'):
        (output / name).write_text(checksum, encoding='ascii', newline='\n')
    shutil.copyfile(SOURCE / 'FINAL_TEST_GUIDE.md', output / 'FINAL_TEST_GUIDE.md')
    s.write_json(output / 'build_report.json', dict(
        archive=str(archive), bytes=archive.stat().st_size, zip_sha256=s.sha(archive),
        selected_epoch=3, verified_selected_export=True, test_rows=12500,
        formal_test_run=False, model_weights_included=False, student_core_modified=False))
    print(json.dumps(dict(output=str(output), bytes=archive.stat().st_size), indent=2))


if __name__ == '__main__':
    main()
