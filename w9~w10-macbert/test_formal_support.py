"""外围拒绝路径测试，不提供或代跑学生epoch参考实现。"""
from pathlib import Path
import copy
import tempfile
import unittest
from unittest.mock import patch

import run_formal_train as runner


def pending_core():
    """空骨架。"""
    raise NotImplementedError('student')


def filled_core():
    return []


class SupportTests(unittest.TestCase):
    def setUp(self):
        self.audit = [{'batch_size': 1, 'loss': 0.75, 'stages': [{'stage': 'after_step'}]}]
        self.records = [{'batch_size': 1, 'loss': 0.75, 'observation': {
            'stages': [{'stage': 'after_step'}], 'forward_count': 1,
            'backward_count': 1, 'optimizer_step_count': 1}}]

    def test_pending_gate(self):
        self.assertTrue(runner.student_pending(pending_core))
        self.assertFalse(runner.student_pending(filled_core))

    def test_actual_record_accepted(self):
        runner.check_records(self.records, self.audit)

    def test_single_pair_execution_records_override_and_step_count(self):
        locked = {'batch_size': 2, 'train_steps': 128, 'seed': 42}
        executed = runner.execution_configuration(locked, 256, 1)
        self.assertEqual(executed['batch_size'], 1)
        self.assertEqual(executed['train_steps'], 256)
        self.assertEqual(executed['seed'], 42)
        self.assertEqual(locked, {'batch_size': 2, 'train_steps': 128, 'seed': 42})
        self.assertEqual(executed['execution_override']['locked_batch_size'], 2)
        self.assertEqual(executed['execution_override']['executed_batch_size'], 1)

    def test_default_or_original_batch_preserves_existing_callers(self):
        locked = {'batch_size': 2, 'train_steps': 128}
        self.assertEqual(runner.execution_configuration(locked, 256, None), locked)
        self.assertEqual(runner.execution_configuration(locked, 256, 2), locked)

    def test_missing_batch_rejected(self):
        with self.assertRaises(AssertionError):
            runner.check_records([], self.audit)

    def test_wrong_loss_rejected(self):
        records = copy.deepcopy(self.records)
        records[0]['loss'] = 0.2
        with self.assertRaises(AssertionError):
            runner.check_records(records, self.audit)

    def test_fabricated_observation_rejected(self):
        records = copy.deepcopy(self.records)
        records[0]['observation']['stages'] = []
        with self.assertRaises(AssertionError):
            runner.check_records(records, self.audit)

    def test_extra_update_rejected(self):
        records = copy.deepcopy(self.records)
        records[0]['observation']['optimizer_step_count'] = 2
        with self.assertRaises(AssertionError):
            runner.check_records(records, self.audit)

    def test_output_refuses_overwrite_and_escape(self):
        with tempfile.TemporaryDirectory(prefix='w10d2_support_') as directory:
            root = Path(directory)
            with patch.object(runner, 'OUTPUT_ROOT', root):
                target = runner.require_new_output(root / 'run')
                self.assertTrue(target.is_dir())
                with self.assertRaises(FileExistsError):
                    runner.require_new_output(target)
                with self.assertRaises(ValueError):
                    runner.require_new_output(root.parent / 'outside_run')
                with self.assertRaises(ValueError):
                    runner.require_new_output(root)

    def test_locked_fingerprint_change_rejected_before_reading_sources(self):
        with patch.object(runner, 'sha', return_value='0' * 64):
            with self.assertRaisesRegex(ValueError, '锁定配置指纹变化'):
                runner.read_locked()


if __name__ == '__main__':
    unittest.main(verbosity=2)
