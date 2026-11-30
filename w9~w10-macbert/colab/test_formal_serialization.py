"""Reproduce the supplied Colab failure and exercise an actual tiny Transformers load report."""
from pathlib import Path
import json
import tempfile
import unittest

from formal_large import write_json


class LoadingJsonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='macbert_loading_json_')
        self.root = Path(self.temp.name)
        self.path = self.root/'loading.json'

    def tearDown(self):
        self.temp.cleanup()

    def test_supplied_failure_reproduced_and_fixed(self):
        report = {'missing_keys': {'classifier.weight', 'classifier.bias'},
                  'unexpected_keys': {'cls.predictions.bias'}, 'mismatched_keys': set(), 'error_msgs': []}
        with self.assertRaisesRegex(TypeError, 'set is not JSON serializable'):
            json.dumps(report)
        write_json(self.path, report)
        data = json.loads(self.path.read_text('utf-8'))
        self.assertEqual(data['missing_keys'], ['classifier.bias', 'classifier.weight'])
        self.assertEqual(data['mismatched_keys'], [])
        self.assertIsInstance(report['missing_keys'], set)
        self.assertFalse(self.path.with_name('loading.json.tmp').exists())

    def test_nested_sets_frozensets_deterministic(self):
        report = {'nested': [{'keys': frozenset(['z', 'a'])}], 'name': '中文'}
        write_json(self.path, report)
        original = self.path.read_bytes()
        write_json(self.path, report)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(json.loads(original)['nested'][0]['keys'], ['a', 'z'])

    def test_unknown_objects_fail_without_replacing_existing_report(self):
        write_json(self.path, {'valid': True})
        original = self.path.read_bytes()
        with self.assertRaises(TypeError):
            write_json(self.path, {'unexpected': object()})
        self.assertEqual(self.path.read_bytes(), original)

    def test_nonfinite_numbers_remain_rejected(self):
        for bad in (float('nan'), float('inf'), -float('inf')):
            with self.assertRaises(ValueError):
                write_json(self.path, {'loss': bad})
        self.assertFalse(self.path.exists())

    def test_actual_transformers_tiny_bert_loading_report(self):
        import transformers
        from transformers import BertConfig, BertForPreTraining, BertForSequenceClassification
        config = BertConfig(vocab_size=31, hidden_size=16, num_hidden_layers=1,
                            num_attention_heads=2, intermediate_size=32, max_position_embeddings=16)
        pretrained = self.root/'tiny_random_pretraining_fixture'
        BertForPreTraining(config).save_pretrained(pretrained)
        model, report = BertForSequenceClassification.from_pretrained(pretrained, num_labels=2,
            local_files_only=True, attn_implementation='eager', output_loading_info=True)
        self.assertEqual(set(report['missing_keys']), {'classifier.weight', 'classifier.bias'})
        write_json(self.path, report)  # The exact failing API boundary, with a real library report.
        recorded = json.loads(self.path.read_text('utf-8'))
        self.assertEqual(set(recorded['missing_keys']), set(report['missing_keys']))
        self.assertEqual(set(recorded['unexpected_keys']), set(report['unexpected_keys']))
        self.assertEqual(model.config.hidden_size, 16)
        model.config.save_pretrained(self.root/'configuration')
        print('ACTUAL_TINY_BERT_LOADING_JSON_OK transformers=' + transformers.__version__)


if __name__ == '__main__':
    unittest.main(verbosity=2)
