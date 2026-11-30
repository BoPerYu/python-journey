"""数据纪律回归：只使用临时合成 train/dev，不读取原始 test。"""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from prepare_macbert import build_manifest, canonical, read_source, save_new_or_same, validate_manifest


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root/'train.txt').write_text(''.join(f'a{i}\tb{i}\t{i%2}\n' for i in range(30)), encoding='utf-8')
        (self.root/'dev.txt').write_text(''.join(f'c{i}\td{i}\t{i%2}\n' for i in range(20)), encoding='utf-8')

    def build(self):
        return build_manifest(self.root, 8, 6)

    def test_reproducible_and_nested(self):
        large = self.build()
        self.assertEqual(large, self.build())
        small = build_manifest(self.root, 4, 3)
        for split, n in [('train',4), ('dev',3)]:
            self.assertEqual(large[split][:n], small[split])

    def test_reverse_duplicate_collapses(self):
        with (self.root/'train.txt').open('a', encoding='utf-8') as f:
            f.write('b0\ta0\t0\n')
        clean, keys, audit = read_source(self.root/'train.txt', 'train')
        self.assertEqual(len(clean), 30)
        self.assertEqual(audit['duplicate_extra_rows'], 1)

    def test_conflicting_pair_excluded(self):
        with (self.root/'train.txt').open('a', encoding='utf-8') as f:
            f.write('b0\ta0\t1\n')
        clean, _, audit = read_source(self.root/'train.txt', 'train')
        self.assertNotIn(('a0','b0'), {canonical(r) for r in clean})
        self.assertEqual(audit['conflicting_pair_groups_excluded'], 1)

    def test_full_dev_exclusion(self):
        with (self.root/'dev.txt').open('a', encoding='utf-8') as f:
            f.write('b0\ta0\t0\n')
        manifest = build_manifest(self.root, 29, 6)
        self.assertNotIn(('a0','b0'), {canonical(r) for r in manifest['train']})

    def test_test_split_forbidden(self):
        with self.assertRaises(ValueError):
            read_source(self.root/'test.txt', 'test')

    def test_split_filename_mismatch(self):
        with self.assertRaises(ValueError):
            read_source(self.root/'train.txt', 'dev')

    def test_empty_source_rejected(self):
        (self.root/'train.txt').write_text('', encoding='utf-8')
        with self.assertRaises(ValueError):
            self.build()

    def test_bad_label_rejected(self):
        (self.root/'train.txt').write_text('a\tb\t2\n', encoding='utf-8')
        with self.assertRaises(ValueError):
            self.build()

    def test_blank_sentence_rejected(self):
        (self.root/'train.txt').write_text(' \tb\t1\n', encoding='utf-8')
        with self.assertRaises(ValueError):
            self.build()

    def test_source_tamper_detected(self):
        manifest = self.build()
        with (self.root/'train.txt').open('a', encoding='utf-8') as f:
            f.write('extra\trow\t0\n')
        with self.assertRaises(ValueError):
            validate_manifest(manifest)

    def test_manifest_tamper_detected(self):
        manifest = self.build()
        manifest['train'][0]['label'] = 1-manifest['train'][0]['label']
        with self.assertRaises(ValueError):
            validate_manifest(manifest)

    def test_json_roundtrip_and_source_line(self):
        manifest = json.loads(json.dumps(self.build()))
        validate_manifest(manifest)
        for row in manifest['train']:
            self.assertEqual(row['pair_id'], f'train:{row["source_line_1based"]:06d}')

    def test_no_silent_overwrite(self):
        path = self.root/'out.json'
        save_new_or_same(path, {'a': 1})
        save_new_or_same(path, {'a': 1})
        with self.assertRaises(ValueError):
            save_new_or_same(path, {'a': 2})

    def test_existing_label_counts_with_integer_keys_are_same_json(self):
        path = self.root/'counts.json'
        save_new_or_same(path, {'labels': {0: 3, 1: 5}})
        save_new_or_same(path, {'labels': {0: 3, 1: 5}})
        self.assertEqual(json.loads(path.read_text(encoding='utf-8')), {'labels': {'0': 3, '1': 5}})

    def test_reordered_manifest_rejected(self):
        manifest = copy.deepcopy(self.build())
        manifest['train'].reverse()
        with self.assertRaises(ValueError):
            validate_manifest(manifest)


if __name__ == '__main__':
    unittest.main(verbosity=2)
