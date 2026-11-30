"""Run-directory lifecycle and streamed subprocess diagnostics; no model computation."""
from pathlib import Path
import json
import subprocess
import sys
import uuid


def run_state(run):
    run = Path(run)
    if not run.exists():
        return 'NEW'
    if not run.is_dir():
        raise ValueError('run path is not a directory')
    if (run/'latest.json').exists():
        from formal_large import latest_folder
        latest_folder(run)  # A corrupt pointer must never become permission to restart.
        return 'CHECKPOINT'
    if any(run.glob('checkpoint_*')) or any(run.glob('epoch_*')):
        raise ValueError('checkpoint/export artifacts exist without latest.json; preserve and inspect')
    allowed = {'RUN_INIT.json', 'identity.json', 'loading.json', 'provenance', 'configuration', 'retry_origin.json'}
    if not (run/'identity.json').is_file() and not (run/'RUN_INIT.json').is_file():
        raise ValueError('unrecognized existing directory; preserve and inspect')
    if any(p.name not in allowed for p in run.iterdir()):
        raise ValueError('existing run contains additional evidence; preserve and inspect before restarting')
    return 'INCOMPLETE_INITIALIZATION'


def prepare_new_run(run, retry_incomplete=False):
    """Never delete a failed attempt. Retry without a checkpoint starts again from step zero."""
    run = Path(run).resolve()
    state = run_state(run)
    if state == 'CHECKPOINT':
        raise ValueError('valid checkpoint exists; use --resume, never restart this run')
    archived = None
    if state == 'INCOMPLETE_INITIALIZATION':
        if not retry_incomplete:
            raise ValueError('initialization exists without checkpoint; use --retry-incomplete to archive and restart')
        archived = run.with_name(run.name + '_failed_init_' + uuid.uuid4().hex[:8])
        if archived.parent.resolve() != run.parent.resolve() or archived.exists():
            raise ValueError('invalid archive destination')
        run.rename(archived)
    run.mkdir(parents=True, exist_ok=False)
    (run/'RUN_INIT.json').write_text(json.dumps({'state': 'INITIALIZING', 'retry_archive': str(archived) if archived else None})+'\n', encoding='utf-8')
    if archived:
        (run/'retry_origin.json').write_text(json.dumps({'archived_directory': str(archived),
            'restart_step': 0, 'reason': 'no complete checkpoint; unsaved progress cannot be recovered'})+'\n', encoding='utf-8')
        print('INCOMPLETE_INITIALIZATION_ARCHIVED:', archived, flush=True)
    return archived


def initial_flags(run):
    state = run_state(run)
    if state == 'CHECKPOINT':
        print('CHECKPOINT_EXISTS: skip initial training; use the resume cell. No training started.')
        return None
    if state == 'INCOMPLETE_INITIALIZATION':
        print('NO_CHECKPOINT: archive failed initialization and restart from step zero; all old files retained.')
        return ['--retry-incomplete', '--stop-after-updates', '2']
    return ['--stop-after-updates', '2']


def launch_logged(command, run, extra):
    """Stream the child's actual traceback and persist it outside the run being initialized."""
    run = Path(run)
    logs = run.parent/'_diagnostics'
    logs.mkdir(parents=True, exist_ok=True)
    log = logs/(run.name + '_' + uuid.uuid4().hex[:8] + '.log')
    print('PROCESS_LOG:', log, flush=True)
    with log.open('w', encoding='utf-8', buffering=1) as handle:
        process = subprocess.Popen([*command, *extra], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding='utf-8', errors='replace', bufsize=1)
        try:
            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                handle.write(line)
            code = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
        finally:
            process.stdout.close()
    if code:
        raise RuntimeError(f'Training process exited {code}. Original traceback is above and in {log}')
    return log
