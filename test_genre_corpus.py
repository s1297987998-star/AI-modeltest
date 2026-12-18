import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS = {'校园', '悬疑', '科幻', '仙侠'}


class GenreCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = json.loads((ROOT / 'data' / 'genre_novels_train.json').read_text(encoding='utf-8'))
        cls.test = json.loads((ROOT / 'data' / 'genre_novels_test.json').read_text(encoding='utf-8'))
        cls.sources = json.loads((ROOT / 'data' / 'genre_novels_sources.json').read_text(encoding='utf-8'))
        cls.manifest = json.loads((ROOT / 'reports' / 'genre_novels_split.json').read_text(encoding='utf-8'))

    def test_work_group_split_has_no_leakage_and_every_genre(self):
        train_works = {r['work_id'] for r in self.train if not r['work_id'].startswith('demo-original-')}
        test_works = {r['work_id'] for r in self.test}
        self.assertFalse(train_works & test_works)
        self.assertEqual({r['label'] for r in self.train}, LABELS)
        self.assertEqual({r['label'] for r in self.test}, LABELS)
        self.assertEqual(self.manifest['split'], 'grouped by complete source work; project demo rows stay in training')

    def test_real_excerpts_are_long_and_have_revision_level_provenance(self):
        real_rows = [r for r in self.train + self.test if not r['work_id'].startswith('demo-original-')]
        self.assertEqual(len(real_rows), self.manifest['train_real_novel_count'] + self.manifest['test_real_novel_count'])
        self.assertGreaterEqual(sum(len(r['text']) for r in real_rows) / len(real_rows), 350)
        for row in real_rows:
            self.assertGreaterEqual(len(row['text']), 240)
            self.assertLessEqual(len(row['text']), 500)
            self.assertTrue(row['source_url'].startswith('https://zh.wikisource.org/'))
            self.assertTrue(row['revision_id'])
            self.assertIn('CC BY-SA 4.0', row['license'])
            self.assertTrue(row['underlying_work_status'])
            self.assertTrue(row['attribution'])

    def test_original_demo_rows_are_train_only_and_not_counted_as_novels(self):
        demos = [r for r in self.train if r['work_id'].startswith('demo-original-')]
        self.assertEqual(len(demos), 32)
        self.assertFalse(any(r['work_id'].startswith('demo-original-') for r in self.test))
        self.assertEqual(self.manifest['train_count_including_demo'], len(self.train))

    def test_sources_list_matches_grouped_works(self):
        source_works = {w['work_id'] for w in self.sources['works']}
        data_works = {r['work_id'] for r in self.train + self.test if not r['work_id'].startswith('demo-original-')}
        self.assertEqual(source_works, data_works)
        self.assertTrue(all(w['pages'] and all(p['revision_id'] for p in w['pages']) for w in self.sources['works']))


if __name__ == '__main__':
    unittest.main()
