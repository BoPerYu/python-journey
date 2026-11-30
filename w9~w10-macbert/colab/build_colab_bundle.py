"""构建本地Colab上传包和笔记本；不连接用户Colab/Drive，不运行GPU训练。"""
from pathlib import Path
import ast
import hashlib
import json
import shutil
import textwrap
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/w10/colab_migration_20261126_01'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    bundle = OUT / 'bundle'
    bundle.mkdir()
    comparison = ROOT / 'artifacts/w10/accumulation_20261126_01'
    baseline = json.loads((comparison/'comparison.json').read_text(encoding='utf-8'))
    if sha(ROOT/'student_step.py') != baseline['student_step_sha256']:
        raise ValueError('学生核心已不同于CPU基准，不能静默打包成同一实验')
    sources = {
        'student_step.py': ROOT/'student_step.py',
        'accumulation_checks.py': ROOT/'accumulation_checks.py',
        'colab_probe.py': ROOT/'colab/colab_probe.py',
        'README.md': ROOT/'colab/README.md',
        'fixed_train128.json': comparison/'fixed_train128.json',
        'cpu_baseline.json': comparison/'comparison.json',
        'data/train.txt': Path('D:/Desktop/校/计算机/datasets/LCQMC/train.txt'),
        'data/dev.txt': Path('D:/Desktop/校/计算机/datasets/LCQMC/dev.txt'),
    }
    for relative, source in sources.items():
        target = bundle / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    previous = json.loads((ROOT/'artifacts/w10/large_probe_20261125_01/probe_report.json').read_text(encoding='utf-8'))
    write_json(bundle/'model_spec.json', {'repo': previous['model_repo'],
               'revision': previous['model_revision'], 'files': previous['model_files']})
    files = {p.relative_to(bundle).as_posix(): {'bytes': p.stat().st_size, 'sha256': sha(p)}
             for p in sorted(bundle.rglob('*')) if p.is_file()}
    write_json(bundle/'bundle_manifest.json', {'date': '2026-11-26', 'files': files,
               'test_included': False, 'model_weights_included': False,
               'purpose': 'same128 GPU migration probe; full training not started'})
    archive = OUT/'macbert_colab_migration_20261126.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(bundle.rglob('*')):
            if p.is_file(): z.write(p, p.relative_to(bundle).as_posix())
    digest = sha(archive)
    cells = []

    def cell(kind, source):
        source = textwrap.dedent(source).strip()+'\n'
        if kind == 'code': ast.parse(source)
        item = {'cell_type': kind, 'id': hashlib.sha256((str(len(cells))+source).encode()).hexdigest()[:12],
                'metadata': {}, 'source': source.splitlines(keepends=True)}
        if kind == 'code': item.update(execution_count=None, outputs=[])
        cells.append(item)

    cell('markdown', '''
        # MacBERT-large：将本地128条短测迁到Colab GPU
        先把运行时硬件加速器选为GPU，再按顺序执行。此笔记本不会自动启动全量训练。
        保留你的train_one_update，microbatch2、每64条更新一次、FP32、长度128。
        需上传配套ZIP；不需要上传本地模型。每次结果写入自己的Google Drive。
    ''')
    cell('code', '''
        import sys, subprocess
        assert sys.version_info >= (3, 11), '需要Python>=3.11的Colab运行时'
        import torch
        assert torch.cuda.is_available(), '请先选择GPU运行时；当前不执行CPU替代训练'
        print('PyTorch:', torch.__version__, 'GPU:', torch.cuda.get_device_name(0))
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==5.22.1'])
    ''')
    cell('markdown', '''
        ## 上传配套ZIP并挂载Drive
        选择macbert_colab_migration_20261126.zip。按Google提示授权挂载自己的Drive。
        上传包保留到Drive，代码/数据解压到运行时本地/content，避免直接从Drive反复读取数据。
    ''')
    upload = '''
        from google.colab import files, drive
        from pathlib import Path
        import hashlib, io, zipfile
        uploaded = files.upload()
        assert len(uploaded) == 1, '本单元只上传配套ZIP一个文件'
        payload = next(iter(uploaded.values()))
        expected_sha256 = 'ARCHIVE_SHA'
        assert hashlib.sha256(payload).hexdigest() == expected_sha256, 'ZIP指纹不符，请使用配套版本'
        bundle_root = Path('/content/macbert_w10')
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
                        assert target.read_bytes() == data, '现有解压目录包含不同版本，请改用新目录'
                    else:
                        target.write_bytes(data)
        drive.mount('/content/drive')
        drive_root = Path('/content/drive/MyDrive/macbert_w10')
        drive_root.mkdir(parents=True, exist_ok=True)
        stored_zip = drive_root/'bundles'/('macbert_20261126_'+expected_sha256[:12]+'.zip')
        stored_zip.parent.mkdir(parents=True, exist_ok=True)
        if stored_zip.exists():
            assert hashlib.sha256(stored_zip.read_bytes()).hexdigest() == expected_sha256
        else:
            stored_zip.write_bytes(payload)
        print('BUNDLE_SAVED:', stored_zip)
    '''.replace('ARCHIVE_SHA', digest)
    cell('code', upload)
    cell('markdown', '''
        ## 验证GPU短训练
        自动核对源码、数据和模型指纹，先做微型数值检查，再完成两次真实更新。
        第一组64条预热、第二组64条计时。模型、输入、标签和输出都必须在CUDA上。
        GPU型号和耗时以实际结果为准；运行时回收后/content会丢失，报告保存在Drive。
    ''')
    cell('code', '''
        import datetime, uuid
        from zoneinfo import ZoneInfo
        stamp = datetime.datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]
        local_run = Path('/content/macbert_runs')/stamp
        drive_run = drive_root/'gpu_probes'/stamp
        command = [sys.executable, str(bundle_root/'colab_probe.py'),
                   '--bundle-root', str(bundle_root), '--output-dir', str(local_run),
                   '--persistent-dir', str(drive_run)]
        subprocess.check_call(command)
    ''')
    cell('code', '''
        import json
        report = json.loads((drive_run/'gpu_report.json').read_text(encoding='utf-8'))
        assert report['status'] == 'GPU_PROBE_OK'
        keys = ['gpu_name', 'versions', 'model_device', 'timed64_seconds', 'pairs_per_second',
                'cpu_to_gpu_speedup', 'rough_train_only_hours_3epochs', 'persistent_dir']
        print(json.dumps({k: report[k] for k in keys}, ensure_ascii=False, indent=2))
        print('计时组显存峰值GiB:', report['updates'][1]['peak_allocated_bytes']/1024**3)
        print('请把上述结果带回原对话。全量训练仍需正式配方和断点恢复入口；此笔记本不自动启动。')
    ''')
    cell('markdown', '''
        ## 全量之前的最后准备
        依据实测速度判断单种子3轮训练能否承受，并预留开发集评估和保存时间。
        正式入口还需验证保存/恢复模型、优化器、调度器、数据进度和随机状态。
        Colab免费GPU可用性和额度动态变化，粗略工期不是可用时长保证。
        固定micro2时最后46条仍可分成23个等大小小批次，外层应按实际数量记录。
        官方说明：https://research.google.com/colaboratory/faq.html
    ''')
    notebook = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': {
        'accelerator': 'GPU', 'colab': {'provenance': []},
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3'},
        'language_info': {'name': 'python'}}, 'cells': cells}
    notebook_path = ROOT/'colab/MacBERT_large_GPU_短测.ipynb'
    write_json(notebook_path, notebook)
    write_json(OUT/'build_report.json', {'status': 'BUNDLE_BUILT_GPU_NOT_RUN',
        'archive': str(archive), 'archive_bytes': archive.stat().st_size, 'archive_sha256': digest,
        'notebook': str(notebook_path), 'files': list(files), 'student_core_preserved': sha(bundle/'student_step.py')==sha(ROOT/'student_step.py'),
        'test_included': False, 'gpu_executed': False})
    print('BUNDLE_BUILT', archive, archive.stat().st_size)
    print('NOTEBOOK_READY', notebook_path)


if __name__ == '__main__':
    main()
