"""Build a fingerprinted candidate; readiness reflects the actual student core check."""
from pathlib import Path
import argparse
import ast
import hashlib
import json
import shutil
import sys
import uuid
import zipfile

from formal_large import (RECIPE, LEGACY_500_MANIFEST_SHA256, PREVIOUS_200_MANIFEST_SHA256,
                          sha, write_json, validate_bundle)
from formal_checks import check_core

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'artifacts/w10'/('formal_large_bundle_'+uuid.uuid4().hex[:8]))
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to((ROOT/'artifacts').resolve()):
        parser.error('output must be inside project artifacts')
    out.mkdir(parents=True, exist_ok=False)
    bundle = out/'bundle'
    bundle.mkdir()
    sources = {'student_step.py': ROOT/'student_step.py',
               'formal_large.py': ROOT/'colab/formal_large.py',
               'formal_checks.py': ROOT/'colab/formal_checks.py',
               'formal_startup.py': ROOT/'colab/formal_startup.py',
               'data/train.txt': Path('D:/Desktop/校/计算机/datasets/LCQMC/train.txt'),
               'data/dev.txt': Path('D:/Desktop/校/计算机/datasets/LCQMC/dev.txt'),
               'recipe_notes.md': ROOT/'colab/MacBERT_large_正式运行方案_2026-11-26.md',
               'RUN_GUIDE.md': ROOT/'colab/FORMAL_LARGE_GUIDE.md'}
    for name, path in sources.items():
        target = bundle/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    probe = json.loads((ROOT/'artifacts/w10/large_probe_20261125_01/probe_report.json').read_text(encoding='utf-8'))
    spec = dict(repo=probe['model_repo'], revision=probe['model_revision'], files=probe['model_files'])
    # Refresh actual local resources; this hashes the large weights without loading the model.
    for name, info in spec['files'].items():
        local = Path('D:/Code/chinese-macbert-large')/name
        if sha(local) != info['sha256']:
            raise ValueError(f'local model fingerprint differs: {name}')
    write_json(bundle/'model_spec.json', spec)
    legacy_manifest = ROOT/'artifacts/w10/formal_large_candidate_20261127_01/bundle/bundle_manifest.json'
    if sha(legacy_manifest) != LEGACY_500_MANIFEST_SHA256:
        raise ValueError('pinned legacy manifest changed; cannot authorize save-policy migration')
    legacy = json.loads(legacy_manifest.read_text(encoding='utf-8'))
    if legacy['recipe'] != dict(RECIPE, save_every=500):
        raise ValueError('training recipe differs beyond checkpoint interval')
    current_files = {p.relative_to(bundle).as_posix(): sha(p) for p in bundle.rglob('*') if p.is_file()}
    if current_files.keys() != legacy['files'].keys():
        raise ValueError('package file inventory changed; review migration scope')
    for name, digest in current_files.items():
        if name not in {'formal_large.py', 'RUN_GUIDE.md'} and digest != legacy['files'][name]['sha256']:
            raise ValueError(f'migration changes a protected source/data/model file: {name}')
    previous_manifest = ROOT/'artifacts/w10/formal_large_save200_20261128_01/bundle/bundle_manifest.json'
    if sha(previous_manifest) != PREVIOUS_200_MANIFEST_SHA256:
        raise ValueError('pinned previous save200 manifest changed')
    previous = json.loads(previous_manifest.read_text(encoding='utf-8'))
    if previous['recipe'] != RECIPE or current_files.keys() != previous['files'].keys():
        raise ValueError('previous save200 training recipe/inventory differs')
    for name, digest in current_files.items():
        if name not in {'formal_large.py', 'RUN_GUIDE.md'} and digest != previous['files'][name]['sha256']:
            raise ValueError(f'previous save200 protected file differs: {name}')
    sys.path.insert(0, str(ROOT))
    from student_step import train_one_update
    try:
        core = check_core(train_one_update)
        ready = True
    except AssertionError as exc:
        core = dict(status='BLOCKED_MISSING_CLIP', detail=str(exc))
        ready = False
    manifest = dict(recipe=RECIPE, core_check=core, core_ready=ready,
                    purpose='formal large candidate; GPU restore must pass before long training',
                    files={p.relative_to(bundle).as_posix(): dict(sha256=sha(p), bytes=p.stat().st_size)
                           for p in sorted(bundle.rglob('*')) if p.is_file()})
    write_json(bundle/'bundle_manifest.json', manifest)
    validate_bundle(bundle)
    archive = out/'macbert_large_formal_candidate.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(bundle.rglob('*')):
            if p.is_file():
                z.write(p, p.relative_to(bundle).as_posix())
    digest = sha(archive)
    cells = []
    def cell(kind, source):
        if kind == 'code':
            ast.parse(source)
        item = dict(cell_type=kind, id=uuid.uuid4().hex[:12], metadata={}, source=source.splitlines(keepends=True))
        if kind == 'code':
            item.update(execution_count=None, outputs=[])
        cells.append(item)
    cell('markdown', '# MacBERT-large：每200次更新保存完整断点\n当前核心状态：'+core['status']+'。保存点为全局200、400、600等及轮末；日志仍每10步打印。\n已有11/27版本断点：前3个代码格填原RUN_NAME，跳过第4、5格，执行第6格恢复epoch1。只迁移保存间隔，保留模型、Adam、学习率和数据进度；环境变化仍拒绝。已有GPU_RESUME_OK可经身份校验沿用。\n全新run才先做两步→退出→新进程恢复第三步；总调度仍固定3轮。旧recipe_notes.md是11/26历史方案，其中500步保存已被本次200步要求覆盖；其他训练配方保持。\n')
    cell('code', "import sys, subprocess\nimport torch\nassert torch.cuda.is_available(), '请先选GPU运行时'\nsubprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==5.22.1'])\nprint(torch.__version__, torch.cuda.get_device_name(0))\n")
    cell('code', f"from google.colab import files, drive\nfrom pathlib import Path\nimport sys, subprocess, hashlib, io, zipfile, json\nuploaded = files.upload()\nassert len(uploaded) == 1\npayload = next(iter(uploaded.values()))\nassert hashlib.sha256(payload).hexdigest() == '{digest}'\nbundle = Path('/content/macbert_formal_{digest[:12]}')\nbundle.mkdir(exist_ok=True)\nwith zipfile.ZipFile(io.BytesIO(payload)) as z:\n    for entry in z.infolist():\n        target = (bundle/entry.filename).resolve()\n        assert target.is_relative_to(bundle.resolve())\n        if not entry.is_dir():\n            target.parent.mkdir(parents=True, exist_ok=True)\n            data = z.read(entry)\n            if target.exists():\n                assert target.read_bytes() == data\n            else:\n                target.write_bytes(data)\ndrive.mount('/content/drive')\nsubprocess.check_call([sys.executable, str(bundle/'formal_large.py'), '--validate-only', '--bundle-root', str(bundle)])\nsubprocess.check_call([sys.executable, str(bundle/'formal_large.py'), '--check-core', '--bundle-root', str(bundle)])\n")
    cell('markdown', '检查Google账号实际Drive剩余额度至少12GiB；挂载文件系统显示的空间可能不等于账号配额。下一格必须手动填写实际可用GiB。已有run恢复时保持原RUN_NAME，勿重跑初始两步格。\n')
    cell('code', "from huggingface_hub import snapshot_download\nfrom pathlib import Path\nimport sys, json, math\nDRIVE_ACCOUNT_FREE_GIB = 13  # 沿用你提供的数值；运行前按Google账号存储页面重新核实\nRUN_NAME = 'large_seed42_20261127_102047'\nrun = Path('/content/drive/MyDrive/macbert_large_formal')/RUN_NAME\nassert run.is_dir(), '这是原run的接续配置，请核实Drive已挂载和RUN_NAME，不要自动新建目录'\nrequired_gib = 5 if run.exists() else 12\nassert isinstance(DRIVE_ACCOUNT_FREE_GIB, (int, float)) and math.isfinite(DRIVE_ACCOUNT_FREE_GIB) and DRIVE_ACCOUNT_FREE_GIB >= required_gib\n# 不使用shutil.disk_usage判定Google账号配额；将手工核实值传给训练脚本\nmodel_dir = Path('/content/models/chinese-macbert-large')\nspec = json.loads((bundle/'model_spec.json').read_text())\nsnapshot_download(repo_id=spec['repo'], revision=spec['revision'], allow_patterns=list(spec['files']), local_dir=model_dir)\ncommand = [sys.executable, str(bundle/'formal_large.py'), '--bundle-root', str(bundle), '--run-dir', str(run), '--model-dir', str(model_dir), '--drive-free-gib', str(DRIVE_ACCOUNT_FREE_GIB)]\nprint('原RUN_NAME:', RUN_NAME)\nsys.path.insert(0, str(bundle))\nfrom formal_startup import launch_logged\ndef launch(extra):\n    return launch_logged(command, run, extra)\n")
    cell('markdown', '首次新run：下面两格各启动一个独立进程。两步保存及恢复第三步是真实主实验的开头，不会丢弃或重新预热。运行时被回收时，用原run和同一版本包恢复。\n')
    cell('code', "from formal_startup import initial_flags\nflags = initial_flags(run)\nif flags is not None:\n    launch(flags)\n")
    cell('code', "launch(['--resume', '--stop-after-updates', '3'])\nproof = json.loads((run/'gpu_resume_acceptance.json').read_text())\nassert proof['status'] == 'GPU_RESUME_OK'\nprint(proof)\n")
    cell('markdown', '恢复验收通过后继续epoch1及完整dev8802。GPU耗时不等于本人学习投入，不必持续盯守。\n')
    cell('code', "launch(['--resume', '--stop-after-epoch', '1'])\nprint((run/'status.json').read_text())\n")
    cell('markdown', '后续接续：同一run、同一ZIP、相同记录环境。epoch1完成后，在下一格把TARGET_EPOCH改为2，再改为3；保持总11193步调度，不重启预热。此格默认不执行。若实际OOM或环境变化，带回失败日志和latest.json，按方案另做显式迁移，禁止静默换配方。\n')
    cell('code', "TARGET_EPOCH = None\nif TARGET_EPOCH is not None:\n    assert TARGET_EPOCH in (2, 3)\n    launch(['--resume', '--stop-after-epoch', str(TARGET_EPOCH)])\n")
    notebook = dict(nbformat=4, nbformat_minor=5, metadata=dict(accelerator='GPU',
        kernelspec=dict(name='python3', display_name='Python 3'), language_info=dict(name='python')), cells=cells)
    notebook_path = out/'MacBERT_large_正式训练.ipynb'
    write_json(notebook_path, notebook)
    report = dict(status='CANDIDATE_BUILT', core_ready=ready, core_check=core,
                  zip=str(archive), zip_sha256=digest, zip_bytes=archive.stat().st_size,
                  notebook=str(notebook_path), student_core_sha256=sha(ROOT/'student_step.py'),
                  checkpoint_every_updates=200, legacy_500_manifest_sha256=LEGACY_500_MANIFEST_SHA256,
                  previous_200_manifest_sha256=PREVIOUS_200_MANIFEST_SHA256,
                  run_name='large_seed42_20261127_102047', drive_quota_source='user verified account page; prefilled 13 GiB',
                  model_files_verified=len(spec['files']), package_validation='PASS',
                  real_large_training=False, gpu_resume_verified=False, formal_dev_evaluated=False,
                  student_understanding_verified=False, test_included=False)
    write_json(out/'build_report.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
