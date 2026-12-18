import unittest

from boundary_training_specs import SPECS
from generate_boundary_corpus import build_prompt
from train_calibrate import coverage_rows


class BoundaryCorpusSpecTest(unittest.TestCase):
    def test_predeclared_split_and_unique_stories(self):
        self.assertEqual(len(SPECS), 60)
        self.assertEqual(len({r['id'] for r in SPECS}), 60)
        self.assertEqual(len({r['title'] for r in SPECS}), 60)
        self.assertEqual(len({r['premise'] for r in SPECS}), 60)
        self.assertEqual(sum(r['split'] == 'train' for r in SPECS), 40)
        self.assertEqual(sum(r['split'] == 'test' for r in SPECS), 20)
        for group, train, test in [('campus_mystery', 16, 8), ('campus_control', 8, 4), ('xianxia', 16, 8)]:
            subset = [r for r in SPECS if r['group'] == group]
            self.assertEqual(sum(r['split'] == 'train' for r in subset), train)
            self.assertEqual(sum(r['split'] == 'test' for r in subset), test)

    def test_expected_labels(self):
        for row in SPECS:
            expected = {'campus_mystery': '悬疑', 'campus_control': '校园', 'xianxia': '仙侠'}[row['group']]
            self.assertEqual(row['genre'], expected)

    def test_generation_does_not_use_classifier_feedback(self):
        source = SPECS[0]
        prompt = build_prompt(source)
        self.assertNotIn('小模型校准评估反馈', prompt)
        self.assertIn('取得至少两件可核对的线索', prompt)
        xianxia = next(r for r in SPECS if r['group'] == 'xianxia')
        self.assertIn('实际参与并改变行动结果', build_prompt(xianxia))
    def test_full_coverage_keeps_label_and_reaches_ending(self):
        row = {'id': 'sample', 'work_id': 'sample-work', 'label': '悬疑',
               'text': '开' * 300 + '中' * 700 + '终' * 300}
        rows = coverage_rows([row])
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(r['label'] == '悬疑' and r['work_id'] == 'sample-work' for r in rows))
        self.assertIn('开', rows[0]['text'])
        self.assertIn('终', rows[-1]['text'])
        self.assertLessEqual(max(len(r['text']) for r in rows), 360)


if __name__ == '__main__':
    unittest.main()
