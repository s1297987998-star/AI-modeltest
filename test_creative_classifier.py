import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

import core


class CreativeClassifierTests(unittest.TestCase):
    def setUp(self):
        environment=patch.dict('os.environ',{'LONGCAT_API_KEY':'test-key'})
        environment.start()
        self.addCleanup(environment.stop)

    def test_manual_analysis_uses_real_novel_classifier(self):
        app = AppTest.from_file(str(Path(__file__).parent / 'app.py')).run()
        scores = dict.fromkeys(core.GENRES, 0.25)
        with (
            patch('core.generate_chapter', return_value=('候选正文' * 400, '')),
            patch('core.predict', return_value=(scores, 'RBT3 真实小说训练候选模型')) as predict,
        ):
            app.button(key='generate_candidates').click().run()
            self.assertFalse(app.exception)
            next(button for button in app.button if button.label == '分析当前正文').click().run()

        self.assertFalse(app.exception)
        self.assertGreaterEqual(predict.call_count, 4)
        manual_calls = [call for call in predict.call_args_list if call.kwargs.get('model_kind') == core.CREATIVE_CLASSIFIER_KIND]
        self.assertGreaterEqual(len(manual_calls), 4)
        self.assertTrue(any('真实小说训练模型' in item.value for item in app.caption))


if __name__ == '__main__':
    unittest.main()
