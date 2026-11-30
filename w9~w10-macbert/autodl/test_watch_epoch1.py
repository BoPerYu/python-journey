from pathlib import Path
import hashlib
import json
import tempfile
import unittest
from watch_epoch1 import completion_state


class CompletionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='macbert_notice_')
        self.run = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def write(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding='utf-8')

    def complete(self):
        self.write(self.run/'status.json', dict(training_epochs=1, evaluation_epochs=1))
        self.write(self.run/'epoch_1/EXPORT_VALID.json', dict(files={}))
        folder = self.run/'checkpoint_003731_fixture'
        self.write(folder/'VALID.json', dict(progress=dict(epoch=1,global_step=3731)))
        (folder/'state.pt').write_bytes(b'fixture; no training weights')
        self.write(self.run/'latest.json', dict(directory=folder.name,
            marker_sha256=hashlib.sha256((folder/'VALID.json').read_bytes()).hexdigest()))
        return folder

    def test_missing_status_and_training_only_are_not_complete(self):
        self.assertFalse(completion_state(self.run)[0])
        self.write(self.run/'status.json', dict(training_epochs=1, evaluation_epochs=0))
        self.assertFalse(completion_state(self.run)[0])

    def test_full_committed_epoch_is_complete(self):
        self.complete()
        self.assertTrue(completion_state(self.run)[0])

    def test_missing_export_or_missing_state_not_complete(self):
        folder = self.complete()
        (self.run/'epoch_1/EXPORT_VALID.json').unlink()
        self.assertFalse(completion_state(self.run)[0])
        self.write(self.run/'epoch_1/EXPORT_VALID.json', dict(files={}))
        (folder/'state.pt').unlink()
        self.assertFalse(completion_state(self.run)[0])

    def test_pre_evaluation_checkpoint_is_not_complete(self):
        folder = self.complete()
        self.write(folder/'VALID.json', dict(progress=dict(epoch=0,global_step=3731)))
        self.write(self.run/'latest.json', dict(directory=folder.name,
            marker_sha256=hashlib.sha256((folder/'VALID.json').read_bytes()).hexdigest()))
        self.assertFalse(completion_state(self.run)[0])

    def test_corruption_and_traversal_do_not_trigger_success(self):
        folder = self.complete()
        (folder/'VALID.json').write_text('{}', encoding='utf-8')
        self.assertFalse(completion_state(self.run)[0])
        self.write(self.run/'latest.json', dict(directory='../outside', marker_sha256='x'))
        self.assertFalse(completion_state(self.run)[0])


if __name__ == '__main__':
    unittest.main(verbosity=2)
