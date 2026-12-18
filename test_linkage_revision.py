import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from streamlit.testing.v1 import AppTest

import core


LOW = {'校园': 0.18, '悬疑': 0.55, '科幻': 0.17, '仙侠': 0.10}
HIGH = {'校园': 0.82, '悬疑': 0.08, '科幻': 0.06, '仙侠': 0.04}
CALIBRATED_NAME = 'RBT3 领域适配校准模型'


class LinkageUnitTests(unittest.TestCase):
    def test_creative_default_is_domain_adapted_calibrated_model(self):
        self.assertEqual(core.CREATIVE_CLASSIFIER_KIND, 'rbt3_calib_boundary_ensemble')
        info = core.calibration_info(core.CREATIVE_CLASSIFIER_KIND)
        self.assertTrue(info['calibrated'])
        self.assertEqual(info['label'], '校准概率')
        self.assertAlmostEqual(info['temperature'], 1.0)
        ensemble = core.ROOT / 'models' / core.CREATIVE_CLASSIFIER_KIND / 'ensemble.json'
        self.assertTrue(ensemble.exists())
        self.assertEqual(len(json.loads(ensemble.read_text(encoding='utf-8'))['members']), 3)

    def test_suspense_preset_is_distinct_and_guards_against_campus_drift(self):
        self.assertNotEqual(core.GENRE_PRESETS['校园']['title'], core.GENRE_PRESETS['悬疑']['title'])
        self.assertEqual(core.GENRE_PRESETS['悬疑']['title'], '第三份证词')
        for campus_word in ('新生', '图书馆', '借书卡', '课程', '社团'):
            self.assertNotIn(campus_word, core.GENRE_PRESETS['悬疑']['premise'])
        guidance = core.genre_guidance('题材：悬疑', genre='悬疑')
        self.assertIn('不能写成以课程、宿舍、社团、同伴成长为主的校园日常', guidance)
        prompt = core.build_chapter_prompt('作品：测试\n题材：悬疑', '大纲', '', '', '第一章', '用行动推进', genre='悬疑')
        self.assertIn('不能写成以课程、宿舍、社团、同伴成长为主的校园日常', prompt)

    def test_should_revise(self):
        self.assertTrue(core.should_revise(LOW, '校园', 0.50))
        self.assertFalse(core.should_revise(HIGH, '校园', 0.50))
        self.assertTrue(core.should_revise({'校园': 0.44, '悬疑': 0.30, '科幻': 0.16, '仙侠': 0.10}, '校园', 0.50))
        self.assertFalse(core.should_revise({'校园': 0.51, '悬疑': 0.49, '科幻': 0.0, '仙侠': 0.0}, '校园', 0.50))

    def test_build_revision_prompt_feeds_diagnosis_back(self):
        base = '基础提示词\n【题材主线约束：校园】'
        prompt = core.build_revision_prompt(base, '上一稿正文', LOW, '校园')
        self.assertIn(base, prompt)
        self.assertIn('上一稿正文', prompt)
        self.assertIn('【小模型校准评估反馈】', prompt)
        self.assertIn('悬疑', prompt)
        self.assertIn('0.55', prompt)
        self.assertIn('0.18', prompt)
        self.assertIn(core.GENRE_RULES['校园'], prompt)

    def test_build_revision_prompt_handles_small_margin(self):
        scores = {'校园': 0.42, '悬疑': 0.40, '科幻': 0.10, '仙侠': 0.08}
        prompt = core.build_revision_prompt('base', 'draft', scores, '校园')
        self.assertIn('分差', prompt)
        self.assertIn('0.42', prompt)

    def test_predict_applies_temperature_from_calibration_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'models' / 'rbt3_calib_bal').mkdir(parents=True)
            (root / 'models' / 'rbt3_calib_bal' / 'config.json').write_text('{}', encoding='utf-8')
            (root / 'models' / 'creative_calibration.json').write_text(json.dumps({
                'models': {'rbt3_calib_bal': {'temperature': 2.0, 'calibrated': True}}
            }), encoding='utf-8')
            tokenizer = Mock(return_value={
                'input_ids': torch.ones((1, 4), dtype=torch.long),
                'attention_mask': torch.ones((1, 4), dtype=torch.long),
                'overflow_to_sample_mapping': torch.zeros(1, dtype=torch.long),
            })
            model = Mock()
            model.config = SimpleNamespace(id2label=dict(enumerate(core.GENRES)))
            model.side_effect = lambda **batch: SimpleNamespace(logits=torch.tensor([[3.0, 0.0, 0.0, 0.0]]))
            with patch.object(core, 'ROOT', root), patch.object(core, '_load_classifier', return_value=(tokenizer, model)):
                scores, name = core.predict('测试正文', model_kind='rbt3_calib_bal')
            expected = math.exp(1.5) / (math.exp(1.5) + 3.0)
            self.assertAlmostEqual(scores['校园'], expected, places=6)
            self.assertAlmostEqual(sum(scores.values()), 1.0, places=6)
            self.assertEqual(name, CALIBRATED_NAME)
    def test_equal_weight_ensemble_averages_three_members(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_dir = root / 'models' / 'rbt3_calib_boundary_ensemble'
            model_dir.mkdir(parents=True)
            members = ['member42', 'member43', 'member44']
            (model_dir / 'ensemble.json').write_text(json.dumps({'members': members}), encoding='utf-8')
            member_scores = {
                'member42': {'校园': 0.60, '悬疑': 0.30, '科幻': 0.05, '仙侠': 0.05},
                'member43': {'校园': 0.30, '悬疑': 0.60, '科幻': 0.05, '仙侠': 0.05},
                'member44': {'校园': 0.30, '悬疑': 0.60, '科幻': 0.05, '仙侠': 0.05},
            }
            original_predict = core.predict
            def fake_predict(text, model_kind):
                if model_kind == 'rbt3_calib_boundary_ensemble':
                    return original_predict(text, model_kind=model_kind)
                return member_scores[model_kind], model_kind
            with patch.object(core, 'ROOT', root), patch.object(core, 'predict', side_effect=fake_predict):
                scores, name = original_predict('校园背景悬疑正文', model_kind='rbt3_calib_boundary_ensemble')
            self.assertAlmostEqual(scores['校园'], 0.40)
            self.assertAlmostEqual(scores['悬疑'], 0.50)
            self.assertAlmostEqual(sum(scores.values()), 1.0)
            self.assertIn('三随机种子等权', name)

    def test_original_campus_suspense_is_fixed_in_default_ensemble(self):
        rows = json.loads((core.ROOT / 'data' / 'large_model_eval.json').read_text(encoding='utf-8'))
        row = next(r for r in rows if r['id'] == 'eval-suspense-01')
        scores, _ = core.predict(row['base_body'], model_kind=core.CREATIVE_CLASSIFIER_KIND)
        self.assertEqual(max(scores, key=scores.get), '悬疑')
        self.assertGreater(scores['悬疑'], 0.50)
        self.assertGreater(scores['悬疑'], scores['校园'])


class LinkageFlowTests(unittest.TestCase):
    def run_app(self, predict_side_effect):
        generate = Mock(side_effect=[('初稿正文', ''), ('修订正文', '')] * 3)
        predict = Mock(side_effect=predict_side_effect)
        with (patch.dict('os.environ',{'LONGCAT_API_KEY':'test-key'}),
              patch('core.generate_chapter', generate), patch('core.predict', predict)):
            app = AppTest.from_file(str(Path(__file__).parent / 'app.py'), default_timeout=10).run()
            app.button(key='generate_candidates').click().run()
        self.assertFalse(app.exception)
        return app, generate, predict

    def test_low_score_candidate_is_revised_and_accepted(self):
        app, generate, predict = self.run_app(
            [(LOW, CALIBRATED_NAME), (HIGH, CALIBRATED_NAME)] * 3
        )
        self.assertEqual(generate.call_count, 6)
        self.assertEqual(predict.call_count, 6)
        revision_prompt = generate.call_args_list[1].args[2]
        self.assertIn('【小模型校准评估反馈】', revision_prompt)
        self.assertIn('悬疑', revision_prompt)
        self.assertIn('初稿正文', revision_prompt)
        self.assertIn('【题材主线约束：校园】', revision_prompt)
        candidates = app.session_state['candidates']
        self.assertEqual(candidates[0]['body'], '修订正文')
        self.assertEqual(candidates[0]['initial_body'], '初稿正文')
        self.assertAlmostEqual(candidates[0]['scores']['校园'], 0.82)
        self.assertAlmostEqual(candidates[0]['initial_scores']['校园'], 0.18)
        self.assertTrue(candidates[0]['revisions'][0]['accepted'])
        captions = [item.value for item in app.caption]
        self.assertTrue(any('小模型联动修订' in text and '0.180' in text and '0.820' in text for text in captions))
        self.assertTrue(any('校准概率' in text for text in captions))

    def test_non_improving_revision_is_rejected(self):
        worse = {'校园': 0.10, '悬疑': 0.60, '科幻': 0.20, '仙侠': 0.10}
        app, generate, predict = self.run_app(
            [(LOW, CALIBRATED_NAME), (worse, CALIBRATED_NAME)] * 3
        )
        self.assertEqual(generate.call_count, 6)
        candidates = app.session_state['candidates']
        self.assertEqual(candidates[0]['body'], '初稿正文')
        self.assertFalse(candidates[0]['revisions'][0]['accepted'])
        # The UI keeps the original candidate and records the rejected round.
        self.assertEqual(candidates[0]['revisions'][0]['after']['校园'], 0.10)
        captions = [item.value for item in app.caption]
        self.assertTrue(any('小模型联动修订' in text and '0.180' in text for text in captions))


if __name__ == '__main__':
    unittest.main()