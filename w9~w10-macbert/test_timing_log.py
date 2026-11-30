"""模型加载信息的日志兼容检查，不导入深度学习库。"""
import json
from pathlib import Path
import tempfile
import unittest
from time_macbert import write_report


class TimingLogTests(unittest.TestCase):
    def test_loading_report_with_set_fields_survives(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'report.json'
            write_report(path, {'loading_info': {'missing_keys': {'classifier.bias','classifier.weight'},
                                                 'unexpected_keys': set()},
                                'steps': [{'seconds': 1.25, 'forward_count': 1}]})
            loaded = json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(loaded['loading_info']['missing_keys'], ['classifier.bias','classifier.weight'])
            self.assertEqual(loaded['loading_info']['unexpected_keys'], [])
            self.assertEqual(loaded['steps'][0]['seconds'], 1.25)

    def test_invalid_nonfinite_timing_cannot_be_saved(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                write_report(Path(temp)/'report.json', {'seconds': float('nan')})


if __name__ == '__main__':
    unittest.main(verbosity=2)
