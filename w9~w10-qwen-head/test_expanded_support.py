"""Cache identity and candidate boundaries; no model loading or core replacement."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import expanded_pipeline as runner


class ExpandedChecks(unittest.TestCase):
    def test_current_fixed_candidate_and_boundaries(self):
        obj, _, _ = runner.candidate()
        for change in ('train2000', 'test', 'overlap', 'duplicate', 'labels'):
            bad = copy.deepcopy(obj)
            if change == 'train2000':
                bad['train'] *= 10
            elif change == 'test':
                bad['test_opened'] = True
            elif change == 'overlap':
                bad['dev_diagnostic'][0].update(s1=bad['train'][0]['s1'], s2=bad['train'][0]['s2'])
            elif change == 'duplicate':
                bad['train'][1] = bad['train'][0].copy()
            else:
                bad['train'][0]['label'] = 0
            with self.subTest(change=change), self.assertRaises(ValueError):
                runner.validate_manifest(bad)

    def test_exclusive_evidence_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'report.json'
            runner.save(path, {'a': 1})
            with self.assertRaises(FileExistsError):
                runner.save(path, {'a': 2})
            self.assertEqual(runner.read(path), {'a': 1})

    def test_cache_accepts_valid_rejects_corruption_reordering_and_unfrozen(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            manifest = out / 'manifest.json'
            obj = {'train': [{'s1': 'a', 's2': 'b'}], 'dev_diagnostic': [{'s1': 'c', 's2': 'a'}]}
            runner.save(manifest, obj)
            vectors = np.zeros((3, 1024), dtype=np.float32)
            vectors[:, 0] = 1
            np.save(out / 'embeddings.npy', vectors, allow_pickle=False)
            meta = {'status': 'EXPANDED_CACHE_READY', 'identity': {'manifest_sha256': runner.old.sha(manifest),
                    'texts': ['a', 'b', 'c']}, 'embeddings_sha256': runner.old.sha(out / 'embeddings.npy'),
                    'frozen_weights_before': 'a'*64, 'frozen_weights_after': 'a'*64,
                    'all_requires_grad_false': True, 'all_grad_none': True}
            def write_meta(value):
                (out / 'cache.json').write_text(__import__('json').dumps(value), encoding='utf-8')
            write_meta(meta)
            self.assertEqual(runner.load_cache(out, obj, manifest)[1].shape, (3, 1024))
            for key, value in [('status', 'INCOMPLETE'), ('all_grad_none', False),
                               ('frozen_weights_after', 'b'*64), ('embeddings_sha256', 'c'*64)]:
                bad = copy.deepcopy(meta)
                bad[key] = value
                write_meta(bad)
                with self.subTest(key=key), self.assertRaises(ValueError):
                    runner.load_cache(out, obj, manifest)
            bad = copy.deepcopy(meta)
            bad['identity']['texts'] = ['b', 'a', 'c']
            write_meta(bad)
            with self.assertRaises(ValueError):
                runner.load_cache(out, obj, manifest)


if __name__ == '__main__':
    unittest.main()
