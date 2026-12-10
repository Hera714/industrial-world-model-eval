"""Historical path translation and frozen provenance must remain distinct."""
from pathlib import Path
import tempfile
import unittest
from benchmark.paths import current_relative, resolve_path, evidence_path
from scripts.check_path_migration import verify

ROOT = Path(__file__).resolve().parents[1]


class PathMigrationTest(unittest.TestCase):
    def test_checkpoint_manifest_path(self):
        old = 'reports/week6/results/training/arx.pt'
        self.assertEqual(current_relative(old), 'reports/boptest_prediction_control/results/training/arx.pt')
        self.assertEqual(resolve_path(ROOT, old), ROOT / current_relative(old))

    def test_frozen_config_is_not_runtime_config(self):
        old = 'configs/experiments/week6_boptest.yaml'
        original = evidence_path(ROOT, old)
        current = resolve_path(ROOT, old)
        self.assertNotEqual(original, current)
        self.assertTrue(original.is_file())
        self.assertIn(b'reports/week6', original.read_bytes())
        self.assertIn(b'reports/boptest_prediction_control', current.read_bytes())

    def test_snapshot_internal_names_preserved(self):
        old = 'reports/week5/results/reproduction/20261124_230352_341929/code_snapshot/scripts/week5_pipeline.py'
        self.assertEqual(current_relative(old), old.replace('reports/week5/', 'reports/dynamics_evaluation/'))

    def test_unknown_paths_are_not_rewritten(self):
        self.assertEqual(current_relative('reports/custom_run/result.csv'), 'reports/custom_run/result.csv')

    def test_missing_full_checkout_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'Missing'):
                verify(directory)

    def test_current_benchmark_config_structure(self):
        from benchmark.config import load_config
        for name, count in [('boptest_smoke.yaml', 2), ('boptest_full_benchmark.yaml', 11)]:
            config = load_config(ROOT / 'configs/benchmark' / name, ROOT, verify_files=False)
            self.assertEqual(len(config['model']['instances']), count)
            self.assertNotIn('week', config['dataset']['manifest']['path'])

    def test_available_bytes_match_ledger(self):
        result = verify(allow_missing=True)
        self.assertGreater(result['verified_files'], 500)


if __name__ == '__main__':
    unittest.main()
