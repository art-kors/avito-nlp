import tempfile
import unittest
from pathlib import Path

from utils.paths import DATASET_OWNER, DATASET_SLUG, run_paths


class RunPathsTest(unittest.TestCase):
    def test_local_dataset_and_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            data = self.make_dataset(project / 'dataset')
            self.assertEqual(run_paths(project, project / 'missing-kaggle'), (data, project))

    def test_kaggle_mounts_only_need_csvs(self):
        for mount in (f'datasets/{DATASET_OWNER}/{DATASET_SLUG}', DATASET_SLUG,
                      f'{DATASET_SLUG}/{DATASET_SLUG}', f'{DATASET_SLUG}/dataset'):
            with self.subTest(mount=mount), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                data = self.make_dataset(root / 'input' / mount)
                self.assertEqual(run_paths(root / 'repo', root), (data, root / 'working'))

    def test_incomplete_kaggle_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'input').mkdir()
            with self.assertRaisesRegex(FileNotFoundError, 'Add Input'):
                run_paths(root / 'repo', root)

    @staticmethod
    def make_dataset(data):
        data.mkdir(parents=True)
        for name in ('train.csv', 'val.csv', 'test.csv'):
            (data / name).touch()
        return data
