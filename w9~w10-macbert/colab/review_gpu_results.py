"""只读核对已返回的三档GPU报告；不加载模型、不启动训练。"""
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    2: '20261126_170611_3c525f',
    4: '20261126_180955_micro4_92ce3b',
    8: '20261126_181207_micro8_0990c9',
}
OUTPUT = ROOT / 'artifacts/w10/colab_review_20261126_micro2_micro4_micro8/review.json'


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    reports = []
    baseline = None
    raw_train = Path('D:/Desktop/校/计算机/datasets/LCQMC/train.txt')
    # 不打开test；按实际一基行号核对固定128条原句和标签。
    train_lines = raw_train.read_text(encoding='utf-8-sig').splitlines()
    assert len(train_lines) == 238766
    for micro, run in RUNS.items():
        folder = ROOT / 'colab' / run
        source = folder / 'gpu_report.json'
        source_before = sha(source)
        r = read(source)
        provenance = folder / 'provenance'
        manifest = read(provenance / 'bundle_manifest.json')
        verified = {}
        for name, item in manifest['files'].items():
            path = provenance / name
            if path.is_file():
                assert sha(path) == item['sha256'], (run, name)
                assert path.stat().st_size == item['bytes'], (run, name)
                verified[name] = sha(path)
        assert 'data/test.txt' not in manifest['files']
        assert sha(provenance / 'student_step.py') == sha(ROOT / 'student_step.py') == r['student_step_sha256']
        assert sha(provenance / 'fixed_train128.json') == r['sample_manifest_sha256']
        spec = read(provenance / 'model_spec.json')
        assert (r['model_repo'], r['model_revision']) == (spec['repo'], spec['revision'])
        assert (r['model_layers'], r['hidden_size'], r['attention_heads']) == (24, 1024, 16)
        assert r['model_device'] == 'cuda:0'
        assert r['status'] == 'GPU_PROBE_OK'
        assert (r['micro_batch_size'], r['accumulation_steps'], r['effective_batch_size']) == (micro, 64 // micro, 64)
        assert (r['actual_samples'], r['actual_updates']) == (128, 2)
        assert (r['max_length'], r['dtype'], r['seed']) == (128, 'float32', 42)
        assert r['core_check']['status'] == 'ACCUMULATION_CORE_OK'
        assert r['core_check']['cases'] == 6
        assert not any(r[k] for k in ('checkpoint_saved', 'dev_evaluated', 'test_opened', 'full_training_started', 'full_training_entry_ready'))
        loading = r['loading_info']
        assert set(loading['missing_keys']) == {'classifier.weight', 'classifier.bias'}
        assert not loading['mismatched_keys'] and not loading['error_msgs']
        assert all(key.startswith('cls.') for key in loading['unexpected_keys'])
        samples = read(provenance / 'fixed_train128.json')
        assert len(samples['samples']) == len({row['pair_id'] for row in samples['samples']}) == 128
        assert sha(raw_train) == samples['source_sha256']
        for row in samples['samples']:
            line = row['source_line_1based']
            fields = train_lines[line - 1].split('\t')
            assert row['pair_id'] == f'train:{line:06d}'
            assert fields == [row['text_a'], row['text_b'], str(row['label'])]
        assert len(r['updates']) == 2
        for index, update in enumerate(r['updates']):
            assert update['samples'] == 64
            assert update['role'] == ('warmup' if index == 0 else 'timed')
            observation = update['observation']
            assert [observation[k] for k in ('zero_grad_count', 'forward_count', 'backward_count', 'optimizer_step_count')] == [1, 64 // micro, 64 // micro, 1]
            assert math.isfinite(observation['returned_mean_loss'])
            for key in ('selected_gradient_norms', 'selected_parameter_max_changes'):
                assert all(math.isfinite(v) and v > 0 for v in observation[key].values())
            assert all(device == 'cuda:0' for device in update['input_devices'].values())
            assert update['input_shapes']['input_ids'] == [micro, 128]
            assert update['input_shapes']['labels'] == [micro]
            assert update.get('all_micro_outputs_on_cuda', update.get('all32_outputs_on_cuda')) is True
            if 'pair_ids' in update:
                assert update['pair_ids'] == [row['pair_id'] for row in samples['samples'][index * 64:(index + 1) * 64]]
        if micro > 2:
            cfg = read(provenance / 'run_config.json')
            assert cfg['micro_batch_size'] == micro and cfg['accumulation_steps'] == 64 // micro
            assert sha(provenance / 'colab_probe.py') == sha(ROOT / 'colab/colab_batch_probe.py')
            assert sha(provenance / 'gpu_micro2_reference.json') == sha(ROOT / 'colab' / RUNS[2] / 'gpu_report.json')
        conditions = {key: r[key] for key in (
            'model_repo', 'model_revision', 'student_step_sha256', 'sample_manifest_sha256',
            'max_length', 'dtype', 'seed', 'learning_rate', 'weight_decay', 'scheduler',
            'optimizer', 'gpu_name', 'versions', 'effective_batch_size')}
        if baseline is None:
            baseline = conditions
        else:
            assert conditions == baseline, run
        seconds = r['updates'][1]['seconds']
        assert seconds == r['timed64_seconds'] and math.isclose(r['pairs_per_second'], 64 / seconds)
        assert sha(source) == source_before
        reports.append({
            'micro_batch_size': micro, 'accumulation_steps': 64 // micro,
            'source_report': str(source), 'source_report_sha256': source_before,
            'available_provenance_files_verified': verified,
            'raw_train128_texts_and_labels_verified': True,
            'actual_samples': 128, 'actual_updates': 2,
            'warmup64_seconds': r['updates'][0]['seconds'], 'timed64_seconds': seconds,
            'pairs_per_second': 64 / seconds,
            'peak_allocated_GiB': max(u['peak_allocated_bytes'] for u in r['updates']) / 1024 ** 3,
            'peak_reserved_GiB': max(u['peak_reserved_bytes'] for u in r['updates']) / 1024 ** 3,
            'rough_train_only_hours_one_epoch': 238766 * seconds / 64 / 3600,
            'rough_train_only_hours_three_epochs': 238766 * 3 * seconds / 64 / 3600,
            'all_count_gradient_and_device_checks_passed': True,
        })
    b2, b4, b8 = reports
    result = {
        'status': 'GPU_THREE_CASES_REVIEWED_MICRO8_SELECTED', 'date': '2026-11-26',
        'source_reports_edited': False, 'student_core_edited': False,
        'new_training_started': False, 'same_recorded_conditions_except_microbatch': baseline,
        'same_physical_GPU_and_clock_proven': False, 'timed_updates_per_case': 1,
        'reports': reports, 'selected_micro_batch_size': 8, 'selected_accumulation_steps': 8,
        'observed_throughput_gain_micro8_vs_micro2_percent': (b8['pairs_per_second'] / b2['pairs_per_second'] - 1) * 100,
        'observed_time_reduction_micro8_vs_micro2_percent': (1 - b8['timed64_seconds'] / b2['timed64_seconds']) * 100,
        'formal_plan': {
            'train_rows_per_epoch': 238766, 'dev_rows': 8802, 'epochs_planned': 3, 'seed': 42,
            'full_groups64_per_epoch': 3730, 'tail_samples_per_epoch': 46,
            'tail_micro_batch_size': 2, 'tail_accumulation_steps': 23,
            'updates_per_epoch': 3731, 'total_updates': 11193,
            'checkpoint_every_updates_proposed': 500,
            'formal_training_entry_ready': False, 'checkpoint_resume_verified': False,
        },
        'limitations': [
            'One timed update per case; resource selection, not proof of global optimum or convergence.',
            'Formal optimizer/schedule/clipping/save overhead differs from probe; runtime is provisional.',
            'No trained checkpoint, dev result or full training exists in these probe reports.',
            'Tail repartition and resumable formal entry are proposed and not yet implemented.',
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print('GPU_REVIEW_OK cases=3 selected_micro=8 sources_unchanged=True new_training=False')
    print('REVIEW=' + str(OUTPUT))


if __name__ == '__main__':
    main()
