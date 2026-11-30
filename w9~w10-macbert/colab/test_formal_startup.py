"""Regression tests for failed initialization, checkpoint protection and original error logs."""
from pathlib import Path
import json
import sys
import tempfile
import unittest

from formal_large import sha, write_json
from formal_startup import run_state, prepare_new_run, initial_flags, launch_logged


class StartupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='macbert_startup_')
        self.root = Path(self.temp.name)
        self.run = self.root/'run'

    def tearDown(self):
        self.temp.cleanup()

    def checkpoint(self):
        folder = self.run/'checkpoint_000002_fixture'
        folder.mkdir(parents=True)
        (folder/'state.pt').write_bytes(b'checkpoint hash fixture; not a real torch payload')
        write_json(folder/'VALID.json', {'files': {'state.pt': sha(folder/'state.pt')}})
        write_json(self.run/'latest.json', {'directory': folder.name, 'marker_sha256': sha(folder/'VALID.json')})
        return folder

    def test_initial_failure_then_retry_preserves_original_and_error(self):
        self.assertEqual(initial_flags(self.run), ['--stop-after-updates', '2'])
        code = "from pathlib import Path; import sys; p=Path(sys.argv[1]); p.mkdir(); (p/'identity.json').write_text('{}'); raise RuntimeError('INJECTED_FIRST_TRAINING_FAILURE')"
        with self.assertRaisesRegex(RuntimeError, 'Original traceback'):
            launch_logged([sys.executable, '-c', code], self.run, [str(self.run)])
        logs = list((self.root/'_diagnostics').glob('*.log'))
        self.assertEqual(len(logs), 1)
        self.assertIn('RuntimeError: INJECTED_FIRST_TRAINING_FAILURE', logs[0].read_text('utf-8'))
        self.assertEqual(run_state(self.run), 'INCOMPLETE_INITIALIZATION')
        self.assertIn('--retry-incomplete', initial_flags(self.run))
        archive = prepare_new_run(self.run, retry_incomplete=True)
        self.assertEqual((archive/'identity.json').read_text(), '{}')
        self.assertTrue(logs[0].exists())
        self.assertEqual(json.loads((self.run/'retry_origin.json').read_text())['restart_step'], 0)

    def test_failed_initialization_requires_explicit_retry_at_cli(self):
        prepare_new_run(self.run)
        with self.assertRaisesRegex(ValueError, 'retry-incomplete'):
            prepare_new_run(self.run)
        self.assertTrue((self.run/'RUN_INIT.json').exists())

    def test_valid_checkpoint_cannot_be_restarted(self):
        folder = self.checkpoint()
        self.assertEqual(run_state(self.run), 'CHECKPOINT')
        self.assertIsNone(initial_flags(self.run))
        with self.assertRaisesRegex(ValueError, '--resume'):
            prepare_new_run(self.run, retry_incomplete=True)
        self.assertTrue(folder.exists())
        self.assertFalse(list(self.root.glob('*failed_init*')))

    def test_corrupt_checkpoint_cannot_be_restarted(self):
        folder = self.checkpoint()
        (folder/'state.pt').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'corrupt checkpoint'):
            prepare_new_run(self.run, retry_incomplete=True)
        self.assertTrue(folder.exists())

    def test_unpublished_checkpoint_cannot_be_restarted(self):
        prepare_new_run(self.run)
        (self.run/'checkpoint_000002_partial').mkdir()
        with self.assertRaisesRegex(ValueError, 'artifacts exist'):
            prepare_new_run(self.run, retry_incomplete=True)

    def test_unknown_directory_and_training_evidence_preserved(self):
        self.run.mkdir()
        (self.run/'unrelated.txt').write_text('keep')
        with self.assertRaisesRegex(ValueError, 'unrecognized'):
            prepare_new_run(self.run, retry_incomplete=True)
        (self.run/'identity.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'additional evidence'):
            prepare_new_run(self.run, retry_incomplete=True)
        self.assertEqual((self.run/'unrelated.txt').read_text(), 'keep')


if __name__ == '__main__':
    unittest.main(verbosity=2)
