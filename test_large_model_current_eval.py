import json
import tempfile
import unittest
from pathlib import Path

import evaluate_large_model as evaluation
from large_model_eval_specs import SPECS


class CurrentLinkageEvaluationTests(unittest.TestCase):
    def source_rows(self):
        return [{'id': spec['id'], 'base_prompt': evaluation.build_base_prompt(spec),
                 'base_body': f"{spec['id']} 原首稿", 'base_seconds': 12.0,
                 'base_scores': {'校园': 1.0, '悬疑': 0.0, '科幻': 0.0, '仙侠': 0.0},
                 'blind_body': '旧修订稿', 'feedback_scores': {'校园': 1.0}}
                for spec in SPECS]

    def test_reuse_copies_only_first_draft(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'old.json'
            path.write_text(json.dumps(self.source_rows(), ensure_ascii=False), encoding='utf-8')
            rows = evaluation.reuse_first_drafts({}, path)
        self.assertEqual(len(rows), len(SPECS))
        for spec in SPECS:
            row = rows[spec['id']]
            self.assertEqual(row['base_body'], f"{spec['id']} 原首稿")
            self.assertNotIn('base_scores', row)
            self.assertNotIn('blind_body', row)
            self.assertNotIn('feedback_scores', row)
            self.assertEqual(row['base_reused_from'], 'old.json')

    def test_reuse_rejects_changed_generation_prompt(self):
        source = self.source_rows()
        source[0]['base_prompt'] = '旧版提示词'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'old.json'
            path.write_text(json.dumps(source, ensure_ascii=False), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Base prompt changed'):
                evaluation.reuse_first_drafts({}, path)


if __name__ == '__main__':
    unittest.main()
