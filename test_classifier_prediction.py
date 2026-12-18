import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import core


class ClassifierPredictionTests(unittest.TestCase):
    def test_real_novel_model_uses_overlapping_windows_for_the_entire_text(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_path = root / 'models' / 'rbt3_genre'
            model_path.mkdir(parents=True)
            (model_path / 'config.json').write_text('{}', encoding='utf-8')

            text = '完整章节正文' * 500
            tokenizer = Mock(return_value={
                'input_ids': torch.ones((3, 4), dtype=torch.long),
                'attention_mask': torch.ones((3, 4), dtype=torch.long),
                'overflow_to_sample_mapping': torch.zeros(3, dtype=torch.long),
            })
            model = Mock()
            model.config = SimpleNamespace(id2label=dict(enumerate(core.GENRES)))
            model.side_effect = lambda **batch: SimpleNamespace(
                logits=torch.tensor([[3.0, 0.0, 0.0, 0.0]] * batch['input_ids'].shape[0])
            )

            with patch.object(core, 'ROOT', root), patch.object(
                core, '_load_classifier', return_value=(tokenizer, model)
            ):
                scores, name = core.predict(text, model_kind='rbt3_genre')

            self.assertEqual(tokenizer.call_args.args[0], text)
            self.assertEqual(tokenizer.call_args.kwargs['return_overflowing_tokens'], True)
            self.assertEqual(tokenizer.call_args.kwargs['max_length'], 256)
            self.assertEqual(name, 'RBT3 真实小说候选模型')
            self.assertAlmostEqual(sum(scores.values()), 1.0, places=6)
            self.assertEqual(model.call_count, 1)
            self.assertNotIn('overflow_to_sample_mapping', model.call_args.kwargs)


if __name__ == '__main__':
    unittest.main()
