import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class LicensedDatasetTests(unittest.TestCase):
    def test_provenance_and_license_attribution_are_recorded(self):
        data = json.loads((ROOT / 'data' / 'licensed_novels.json').read_text(encoding='utf-8'))
        self.assertTrue(data)
        self.assertTrue(all('US public domain' in row['license'] for row in data))
        self.assertTrue(all('CC BY-SA 4.0' in row['license'] for row in data))
        self.assertTrue(all(row['underlying_work_status'] for row in data))
        self.assertTrue(all(row['attribution'] for row in data))
        self.assertTrue(all('zh.wikisource.org' in row['source_url'] for row in data))
        self.assertTrue(all(row['source_commit'] for row in data))
        self.assertTrue((ROOT / 'data' / 'licensed_sources' / 'INDEX.md').exists())
        self.assertTrue((ROOT / 'data' / 'licensed_sources' / 'LICENSES.md').exists())
        self.assertTrue((ROOT / 'data' / 'licensed_sources' / 'NOTICE.md').exists())

    def test_grouped_split_has_no_work_leakage_and_keeps_each_source_genre(self):
        rows = json.loads((ROOT / 'data' / 'licensed_novels.json').read_text(encoding='utf-8'))
        train = [row for row in rows if row['split'] == 'train']
        test = [row for row in rows if row['split'] == 'test']
        self.assertTrue(train and test)
        self.assertFalse({row['work_id'] for row in train} & {row['work_id'] for row in test})
        genres = {row['genre'] for row in rows}
        self.assertEqual({row['genre'] for row in train}, genres)
        self.assertEqual({row['genre'] for row in test}, genres)
        self.assertTrue(all(row['genre'] not in {'校园', '悬疑', '科幻', '仙侠'} for row in rows))

    def test_split_manifest_identifies_held_out_works(self):
        manifest = json.loads((ROOT / 'reports' / 'licensed_dataset_split.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['split'], 'grouped by work_id')
        self.assertTrue(manifest['test_work_ids'])
        self.assertFalse(set(manifest['train_work_ids']) & set(manifest['test_work_ids']))


if __name__ == '__main__':
    unittest.main()
