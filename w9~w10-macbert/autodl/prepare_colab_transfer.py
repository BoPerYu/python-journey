"""Windows/local stdlib-only helper: verify and zip the current committed Colab checkpoint."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import zipfile


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    source, output = a.source_run.resolve(), a.output.resolve()
    if output.is_relative_to(source) or output.exists() or output.with_suffix('.tmp.zip').exists():
        raise ValueError('use a new output path outside the original source run')
    pointer = json.loads((source/'latest.json').read_text('utf-8'))
    name = pointer['directory']
    if Path(name).name != name:
        raise ValueError('invalid checkpoint path')
    folder = source/name
    if sha(folder/'VALID.json') != pointer['marker_sha256']:
        raise ValueError('marker hash mismatch')
    marker = json.loads((folder/'VALID.json').read_text('utf-8'))
    if set(marker['files']) != {'state.pt'} or sha(folder/'state.pt') != marker['files']['state.pt']:
        raise ValueError('checkpoint state checksum mismatch')
    allowed = [source/'latest.json', folder/'VALID.json', folder/'state.pt']
    for item in ['identity.json', 'gpu_resume_acceptance.json', 'status.json', 'provenance', 'policy_migrations']:
        path = source/item
        if path.is_file():
            allowed.append(path)
        elif path.is_dir():
            allowed.extend(p for p in path.rglob('*') if p.is_file())
    for export in source.glob('epoch_*'):
        if export.is_dir():
            allowed.extend(p for p in export.rglob('*') if p.is_file())
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.tmp.zip')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for path in sorted(set(allowed)):
            z.write(path, source.name+'/'+path.relative_to(source).as_posix())
    os.replace(temporary, output)
    report = dict(zip=str(output), zip_sha256=sha(output), bytes=output.stat().st_size,
                  source=str(source), checkpoint=name, progress=marker.get('progress'),
                  source_untouched=True, state_sha256=marker['files']['state.pt'])
    output.with_suffix('.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', 'utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
