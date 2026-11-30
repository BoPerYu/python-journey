"""Small CPU checks only. These never evaluate the real LCQMC test."""
from pathlib import Path
from unittest.mock import patch
import csv
import json
import tempfile
import unittest

import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer
import evaluate_test as e
import training_support as s


class FinalEvaluationTests(unittest.TestCase):
    def test_saved_classifier_and_tokenizer_reload_then_evaluate_and_recompute(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'vocab.txt').write_text('[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n甲\n乙\n', encoding='utf-8')
            tokenizer = BertTokenizer(vocab_file=str(root / 'vocab.txt'))
            cfg = BertConfig(vocab_size=7, hidden_size=8, intermediate_size=12,
                             num_hidden_layers=1, num_attention_heads=2, num_labels=2)
            model = BertForSequenceClassification(cfg)
            with torch.no_grad():
                model.classifier.weight.zero_()
                model.classifier.bias.zero_()
            model.save_pretrained(root / 'model')
            tokenizer.save_pretrained(root / 'model')
            before = s.sha(root / 'model/model.safetensors')
            loaded, tok = e.load_export(root / 'model')
            self.assertFalse(loaded.training)
            self.assertTrue(all(not p.requires_grad for p in loaded.parameters()))
            rows = [(1, '甲', '乙', 0), (2, '乙', '甲', 1), (3, '甲', '甲', 1)]
            torch.set_num_threads(1)
            report = s.evaluate(loaded, tok, rows, root / 'result')
            self.assertEqual(report['confusion_matrix'], [[1, 0], [2, 0]])
            self.assertAlmostEqual(report['accuracy'], 1 / 3)
            self.assertAlmostEqual(report['macro_f1'], .25)
            self.assertEqual(e.verify_predictions(root / 'result', rows), report)
            self.assertEqual(s.sha(root / 'model/model.safetensors'), before)
            metrics = root / 'result/metrics.json'
            data = e.read_json(metrics)
            s.write_json(metrics, dict(data, accuracy=.99))
            with self.assertRaises(ValueError):
                e.verify_predictions(root / 'result', rows)
            s.write_json(metrics, data)
            with self.assertRaises(ValueError):
                e.verify_predictions(root / 'result', rows[::-1])

    def test_preflight_selects_dev_best_and_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / 'run'
            run.mkdir()
            export = run / 'epoch_3'
            (export / 'model').mkdir(parents=True)
            s.write_json(export / 'model/config.json', dict(num_hidden_layers=24, hidden_size=1024, num_attention_heads=16))
            s.write_json(export / 'EXPORT_VALID.json', dict(files={'model/config.json': s.sha(export / 'model/config.json')}))
            status = dict(training_epochs=3, evaluation_epochs=3, planned_epochs=3,
                          history=[dict(epoch=i, rows=8802, accuracy=.8 + i / 100) for i in (1, 2, 3)],
                          best=dict(epoch=3, accuracy=.83))
            # Keep exactly the same float as the history, independent of literal rounding.
            status['best']['accuracy'] = status['history'][-1]['accuracy']
            s.write_json(run / 'status.json', status)
            s.write_json(run / 'identity_autodl.json', dict(recipe=s.RECIPE))
            contract = dict(package_files={}, run_files={}, selected_epoch=3, training_recipe=s.RECIPE)
            s.write_json(root / 'test_contract.json', contract)
            with patch.object(s, 'read_rows', return_value=[(1, 'a', 'b', 0)]):
                self.assertEqual(e.preflight(root, run)[2], export / 'model')
                status['history'][0]['accuracy'] = .99
                s.write_json(run / 'status.json', status)
                with self.assertRaises(ValueError):
                    e.preflight(root, run)
            with self.assertRaises(ValueError):
                e.verify_files(root, {'run/status.json': 'wrong digest'})
            with self.assertRaises(ValueError):
                e.verify_files(root, {'../outside.txt': 'wrong digest'})


if __name__ == '__main__':
    unittest.main()
