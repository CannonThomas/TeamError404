import tempfile
import unittest
from pathlib import Path

import runner
from compare_results import compare, load_run


class ComparisonTests(unittest.TestCase):
    def test_pairing_uses_ids_and_rejects_missing_checkpoints(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            config = dict.fromkeys(
                ['model', 'model_revision', 'dataset', 'dataset_revision',
                 'max_tokens', 'precision', 'question_batch_size'], 'same')
            config['question_ids'] = [7, 3]
            row = runner.evaluate('1+1', '2', lambda p: ['FINAL: 2'] * len(p))
            for condition in ('base', 'final'):
                folder = root / condition
                folder.mkdir()
                runner.write_json(folder / 'run.json', config)
                runner.write_json(folder / 'batch-0000.json',
                                  [dict(row, question_id=i) for i in (3, 7)])
            report = compare(root / 'base', root / 'final')
            self.assertEqual(report['questions'], 2)
            self.assertEqual(report['final_only_correct_ids'], [])
            runner.write_json(root / 'final/batch-0000.json', [dict(row, question_id=7)])
            with self.assertRaises(ValueError):
                load_run(root / 'final')

    def test_rejects_mismatched_precision(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for condition, precision in (('base', 'float16'), ('final', 'float32')):
                folder = root / condition
                folder.mkdir()
                config = dict.fromkeys(
                    ['model', 'model_revision', 'dataset', 'dataset_revision',
                     'max_tokens', 'question_batch_size'], 'same')
                config.update(precision=precision, question_ids=[7])
                runner.write_json(folder / 'run.json', config)
                runner.write_json(folder / 'batch-0000.json', [{'question_id': 7}])
            with self.assertRaisesRegex(ValueError, 'precision'):
                compare(root / 'base', root / 'final')


if __name__ == '__main__':
    unittest.main()
