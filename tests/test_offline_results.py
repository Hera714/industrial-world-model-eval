"""Regression checks for saved-result verification and non-destructive output."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from scripts import reproduce_results as offline


class OfflineResultsTest(unittest.TestCase):
    def test_saved_results(self):
        result, tables = offline.verify(offline.ROOT)
        self.assertEqual(result['closed_loop_episodes'], 204)
        self.assertEqual(result['valid_plan_scores'] + result['invalid_plan_scores'], 1056)
        self.assertEqual(len(tables['prediction_vs_control_by_episode.csv']), 88)

    def fixture(self, directory):
        root = Path(directory)
        manifest = json.loads((offline.ROOT / offline.MANIFEST).read_text())
        for relative in [str(offline.MANIFEST), *manifest['inputs_sha256']]:
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(offline.ROOT / relative, target)
        return root, manifest

    def test_missing_input_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root, manifest = self.fixture(directory)
            (root / next(iter(manifest['inputs_sha256']))).unlink()
            with self.assertRaisesRegex(ValueError, 'Missing input'):
                offline.verify(root)

    def test_corrupt_input_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root, manifest = self.fixture(directory)
            path = root / next(iter(manifest['inputs_sha256']))
            path.write_bytes(path.read_bytes() + b'\n')
            with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
                offline.verify(root)

    def test_duplicate_identity_fails_even_with_updated_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root, manifest = self.fixture(directory)
            relative = (offline.BASE / 'residual_mlp/control_comparison.csv').as_posix()
            path = root / relative
            lines = path.read_text().splitlines(keepends=True)
            lines[2] = lines[1]
            path.write_text(''.join(lines))
            manifest['inputs_sha256'][relative] = hashlib.sha256(path.read_bytes()).hexdigest()
            (root / offline.MANIFEST).write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, '204 unique'):
                offline.verify(root)

    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            marker = path / 'keep.txt'
            marker.write_text('unchanged')
            with patch('sys.argv', ['reproduce_results.py', '--output', directory]), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(offline.main(), 1)
            self.assertEqual(marker.read_text(), 'unchanged')


if __name__ == '__main__':
    unittest.main()
