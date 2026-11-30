"""生成micro4/8上传包及通用笔记本；保留原micro2包和学生核心。"""
from pathlib import Path
import ast
import hashlib
import json
import shutil
import textwrap
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/w10/colab_microbatch_20261126_01'
BASE = ROOT / 'artifacts/w10/colab_migration_20261126_01'
REFERENCE = ROOT / 'colab/20261126_170611_3c525f/gpu_report.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    reference = json.loads(REFERENCE.read_text(encoding='utf-8'))
    if sha(ROOT/'student_step.py') != reference['student_step_sha256']:
        raise ValueError('核心已不同于GPU micro2基准，不能静默混用')
    if sha(BASE/'bundle/fixed_train128.json') != reference['sample_manifest_sha256']:
        raise ValueError('固定样本已不同于GPU micro2基准')
    packages = []
    allowed = {}
    old = json.loads((BASE/'build_report.json').read_text(encoding='utf-8'))
    allowed[old['archive_sha256']] = {'micro': 2, 'accumulation': 32, 'label': 'micro2_original'}
    for micro in (4, 8):
        bundle = OUT/f'micro{micro}_bundle'
        bundle.mkdir()
        for relative in ('student_step.py', 'accumulation_checks.py', 'fixed_train128.json',
                         'cpu_baseline.json', 'model_spec.json', 'data/train.txt', 'data/dev.txt'):
            target = bundle/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(BASE/'bundle'/relative, target)
        shutil.copyfile(ROOT/'colab/colab_batch_probe.py', bundle/'colab_probe.py')
        shutil.copyfile(REFERENCE, bundle/'gpu_micro2_reference.json')
        cfg = {'variant': f'micro{micro}', 'micro_batch_size': micro, 'effective_batch_size': 64,
               'accumulation_steps': 64//micro, 'sample_count': 128, 'updates': 2,
               'warmup_updates': 1, 'timed_updates': 1, 'max_length': 128, 'dtype': 'float32',
               'comparison_scope': 'same128 and same observer as the already run micro2 probe'}
        write_json(bundle/'run_config.json', cfg)
        (bundle/'README.md').write_text(
            f'# MacBERT-large GPU micro{micro}\n\n'
            f'每小批次{micro}对，每{64//micro}个小批次累计更新一次，有效batch64。\n'
            '同128条train、1次预热更新和1次计时更新、FP32、长度128。\n'
            '用配套通用笔记本上传此ZIP，不修改学生核心，不启动全量或保存训练后模型。\n',
            encoding='utf-8')
        entries = {p.relative_to(bundle).as_posix(): {'bytes': p.stat().st_size, 'sha256': sha(p)}
                   for p in sorted(bundle.rglob('*')) if p.is_file()}
        write_json(bundle/'bundle_manifest.json', {'date': '2026-11-26', 'variant': cfg['variant'],
                   'files': entries, 'test_included': False, 'model_weights_included': False})
        archive = OUT/f'macbert_gpu_micro{micro}_20261126.zip'
        with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(bundle.rglob('*')):
                if p.is_file():z.write(p, p.relative_to(bundle).as_posix())
        digest = sha(archive)
        allowed[digest] = {'micro': micro, 'accumulation': 64//micro, 'label': f'micro{micro}'}
        packages.append({'micro_batch_size': micro, 'accumulation_steps': 64//micro,
                         'archive': str(archive), 'archive_sha256': digest,
                         'archive_bytes': archive.stat().st_size, 'bundle': str(bundle)})
        print('PACKAGE_BUILT', micro, archive.stat().st_size, flush=True)
    cells = []

    def cell(kind, source):
        source = textwrap.dedent(source).strip()+'\n'
        if kind == 'code':ast.parse(source)
        item = {'cell_type': kind, 'id': hashlib.sha256((str(len(cells))+source).encode()).hexdigest()[:12],
                'metadata': {}, 'source': source.splitlines(keepends=True)}
        if kind == 'code':item.update(execution_count=None, outputs=[])
        cells.append(item)

    cell('markdown', '''
        # MacBERT-large GPU小批次通用对照
        本笔记本支持micro4包、micro8包，也兼容原micro2包；用不同ZIP选择档位。
        每次仍为128条：第一组64预热，第二组64计时。有效batch均64、FP32、长度128。
        先选择GPU，在同一份笔记本中依次跑4和8。核心不变，不启动全量或保存临时模型。
    ''')
    cell('code', '''
        import sys, subprocess
        assert sys.version_info >= (3, 11), '需要Python>=3.11'
        import torch
        assert torch.cuda.is_available(), '请先选择GPU运行时'
        print('PyTorch:', torch.__version__, 'GPU:', torch.cuda.get_device_name(0))
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==5.22.1'])
    ''')
    cell('markdown', '''
        ## 第2格：上传本次想测的一个ZIP
        先选macbert_gpu_micro4_20261126.zip。测完后，重新运行本格换成micro8的ZIP，
        再运行第3、第4格即可；同一运行时无需重新运行第1格。
        文件指纹自动识别档位，并解压到各自目录，避免4和8的源码混用。
    ''')
    upload = '''
        from google.colab import files, drive
        from pathlib import Path
        import hashlib, io, zipfile, json
        allowed_packages = ALLOWED_PACKAGES
        uploaded = files.upload()
        assert len(uploaded) == 1, '一次只选择一个ZIP'
        payload = next(iter(uploaded.values()))
        package_sha = hashlib.sha256(payload).hexdigest()
        assert package_sha in allowed_packages, 'ZIP不是本笔记本允许的配套版本'
        case_info = allowed_packages[package_sha]
        bundle_root = Path('/content/macbert_gpu_batch_packages')/(case_info['label']+'_'+package_sha[:12])
        bundle_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(payload)) as z:
            for member in z.infolist():
                target = (bundle_root/member.filename).resolve()
                assert target.is_relative_to(bundle_root.resolve()), '包内路径越界'
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    data = z.read(member)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target.exists():
                        assert target.read_bytes() == data, '解压目录存在不同内容'
                    else:
                        target.write_bytes(data)
        if (bundle_root/'run_config.json').exists():
            config = json.loads((bundle_root/'run_config.json').read_text(encoding='utf-8'))
            assert config['micro_batch_size'] == case_info['micro']
            assert config['accumulation_steps'] == case_info['accumulation']
        print('SELECTED:', case_info, 'EFFECTIVE_BATCH=64')
        drive.mount('/content/drive')
        drive_root = Path('/content/drive/MyDrive/macbert_w10')
        stored_zip = drive_root/'bundles'/(case_info['label']+'_'+package_sha[:12]+'.zip')
        stored_zip.parent.mkdir(parents=True, exist_ok=True)
        if stored_zip.exists():
            assert hashlib.sha256(stored_zip.read_bytes()).hexdigest() == package_sha
        else:
            stored_zip.write_bytes(payload)
        print('BUNDLE_SAVED:', stored_zip)
    '''.replace('ALLOWED_PACKAGES', repr(allowed))
    cell('code', upload)
    cell('markdown', '''
        ## 第3格：运行当前档位
        确认上一格SELECTED的micro值正确。每次重新加载原始large权重，不接着上一档训练。
        同一运行时复用HF模型缓存；报告目录含micro标签，不覆盖旧报告。
    ''')
    cell('code', '''
        import datetime, uuid
        from zoneinfo import ZoneInfo
        stamp = datetime.datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
        stamp += '_micro'+str(case_info['micro'])+'_'+uuid.uuid4().hex[:6]
        local_run = Path('/content/macbert_runs')/stamp
        drive_run = drive_root/'gpu_probes'/stamp
        command = [sys.executable, str(bundle_root/'colab_probe.py'),
                   '--bundle-root', str(bundle_root), '--output-dir', str(local_run),
                   '--persistent-dir', str(drive_run)]
        subprocess.check_call(command)
    ''')
    cell('markdown', '''
        ## 第4格：查看并返回结果
        出现GPU_PROBE_OK后运行本格。完成4档后，回到第2格上传8档ZIP，再顺序运行第3和第4格。
        尽量保持同一GPU；若GPU型号或软件版本与原T4基线不同，不能把速度变化都归因于批次。
    ''')
    cell('code', '''
        report = json.loads((drive_run/'gpu_report.json').read_text(encoding='utf-8'))
        assert report['status'] == 'GPU_PROBE_OK'
        assert report['micro_batch_size'] == case_info['micro']
        keys = ['micro_batch_size', 'accumulation_steps', 'effective_batch_size', 'gpu_name',
                'versions', 'model_device', 'timed64_seconds', 'pairs_per_second',
                'rough_train_only_hours_3epochs', 'persistent_dir']
        print(json.dumps({k: report[k] for k in keys}, ensure_ascii=False, indent=2))
        print('本进程最大张量显存峰值GiB:', max(x['peak_allocated_bytes'] for x in report['updates'])/1024**3)
        print('本进程最大缓存预留峰值GiB:', max(x['peak_reserved_bytes'] for x in report['updates'])/1024**3)
        if 'same_GPU_model_and_versions_as_reference' in report:
            print('与原micro2基线同GPU型号及软件版本:', report['same_GPU_model_and_versions_as_reference'])
            if not report['same_GPU_model_and_versions_as_reference']:
                print('注意：环境不同，不能将与旧基线的速度差都归因于小批次。可用原2包在本笔记本复测。')
        print('结果文件:', drive_run/'gpu_report.json')
    ''')
    notebook = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': {
        'accelerator': 'GPU', 'colab': {'provenance': []},
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3'},
        'language_info': {'name': 'python'}}, 'cells': cells}
    nb_path = ROOT/'colab/MacBERT_large_GPU_批次对照.ipynb'
    write_json(nb_path, notebook)
    write_json(OUT/'build_report.json', {'status': 'GPU_VARIANTS_BUILT_NOT_RUN', 'packages': packages,
               'notebook': str(nb_path), 'accepted_archives': allowed,
               'student_step_sha256': sha(ROOT/'student_step.py'),
               'reference_report_sha256': sha(REFERENCE), 'same128_as_previous_micro2': True,
               'warmup_updates': 1, 'timed_updates': 1, 'GPU_runs_performed': False})
    print('UNIVERSAL_NOTEBOOK_READY', nb_path)


if __name__ == '__main__':
    main()
