"""Read-only, stdlib-only completion watcher; may be streamed to SSH stdin."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

DEFAULT_RUN = '/root/autodl-tmp/macbert_large_500/runs/large_seed42_20261127_102047_autodl'
SENTINEL = 'EPOCH1_COMPLETE_VERIFIED'


def completion_state(run):
    run = Path(run)
    status = run/'status.json'
    export = run/'epoch_1/EXPORT_VALID.json'
    if not status.is_file():
        return False, 'waiting for training, dev evaluation and final checkpoint'
    try:
        data = json.loads(status.read_text(encoding='utf-8'))
        if data.get('training_epochs', 0) < 1 or data.get('evaluation_epochs', 0) < 1:
            return False, 'epoch 1 training/evaluation not yet complete'
        if not export.is_file():
            return False, 'epoch 1 exported model not yet committed'
        pointer = json.loads((run/'latest.json').read_text(encoding='utf-8'))
        name = pointer['directory']
        if Path(name).name != name:
            return False, 'invalid checkpoint directory'
        folder = (run/name).resolve()
        if not folder.is_relative_to(run.resolve()):
            return False, 'checkpoint directory escapes run'
        marker_bytes = (folder/'VALID.json').read_bytes()
        if hashlib.sha256(marker_bytes).hexdigest() != pointer['marker_sha256']:
            return False, 'checkpoint marker not verified'
        marker = json.loads(marker_bytes)
        progress = marker['progress']
        if progress['epoch'] < 1 or progress['global_step'] < 3731:
            return False, 'waiting for post-evaluation resume checkpoint'
        if not (folder/'state.pt').is_file():
            return False, 'resume state file missing'
        # Avoid rereading 3.9 GiB while training. The runner verifies state before publishing this marker.
        json.loads(export.read_text(encoding='utf-8'))
        return True, f'epoch1 + dev + model export + resume checkpoint complete; saved_step={progress["global_step"]}'
    except (OSError, ValueError, KeyError, TypeError):
        return False, 'completion records not yet readable or consistent'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=Path(DEFAULT_RUN))
    parser.add_argument('--poll-seconds', type=float, default=30)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if not args.run_dir.is_dir():
        parser.error('run directory does not exist; check SSH instance and run path')
    if not 5 <= args.poll_seconds <= 300:
        parser.error('poll-seconds must be between 5 and 300')
    while True:
        complete, reason = completion_state(args.run_dir)
        print(('COMPLETE: ' if complete else 'WAITING: ') + reason, flush=True)
        if complete:
            print(SENTINEL, flush=True)
            return
        if args.once:
            sys.exit(3)
        time.sleep(args.poll_seconds)


if __name__ == '__main__':
    main()
