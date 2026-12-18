import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

import core


ORIGINAL = '一、人物卡\n林澈：独自进入档案室。\n二、五章大纲\n第一章：在档案室寻找蓝色钥匙。'
EDITED = '一、人物卡\n苏禾：留在操场，绝不进入档案室。\n二、五章大纲\n第一章：在操场把红色钥匙交给同学，结尾决定报名接力赛。'


def completion(body):
    response = Mock(ok=True)
    response.json.return_value = {'choices': [{'message': {'content': body}, 'finish_reason': 'stop'}]}
    return response


class OutlineEditFlowTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict('os.environ', {'LONGCAT_API_KEY': 'test-key'})
        environment.start()
        self.addCleanup(environment.stop)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        (root / 'data').mkdir()
        patcher = patch('core.ROOT', root)
        patcher.start()
        self.addCleanup(patcher.stop)
        classifier = patch('core.predict', return_value=({'校园': 0.85, '悬疑': 0.08, '科幻': 0.04, '仙侠': 0.03}, 'test'))
        classifier.start()
        self.addCleanup(classifier.stop)
        self.app = AppTest.from_file(str(Path(__file__).parent / 'app.py'), default_timeout=10).run()
        with patch('core.generate_outline', return_value=ORIGINAL):
            self.app.button(key='generate_outline').click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.text_area(key='outline').value, ORIGINAL)

    def test_editor_and_generate_button_submit_the_same_form(self):
        submit = self.app.button(key='generate_candidates')
        self.assertTrue(submit.proto.is_form_submitter)
        self.assertTrue(submit.form_id)
        for widget in [self.app.text_area(key='outline'), self.app.text_input(key='chapter'),
                       self.app.text_area(key='previous'), self.app.select_slider(key='target')]:
            self.assertEqual(widget.form_id, submit.form_id)

    def test_edit_then_click_sends_latest_draft_to_all_http_requests(self):
        # No intermediate run: submit the edits and the generation click together.
        self.app.text_area(key='outline').set_value(EDITED)
        self.app.text_input(key='chapter').set_value('第一章')
        with patch('core.requests.post', return_value=completion('苏禾在操场交出红色钥匙。' * 150)) as post:
            self.app.button(key='generate_candidates').click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(post.call_count, 3)
        for call in post.call_args_list:
            prompt = call.kwargs['json']['messages'][-1]['content']
            self.assertIn(EDITED, prompt)
            self.assertNotIn(ORIGINAL, prompt)

    def test_old_session_copy_cannot_replace_the_current_editor(self):
        self.app.text_area(key='outline').set_value(EDITED).run()
        # An open session from the previous implementation can retain this copy.
        self.app.session_state['edited_outline'] = ORIGINAL
        with patch('core.requests.post', return_value=completion('苏禾在操场交出红色钥匙。' * 150)) as post:
            self.app.button(key='generate_candidates').click().run()
        self.assertFalse(self.app.exception)
        for call in post.call_args_list:
            prompt = call.kwargs['json']['messages'][-1]['content']
            self.assertIn(EDITED, prompt)
            self.assertNotIn(ORIGINAL, prompt)

    def test_clearing_editor_does_not_restore_generated_outline(self):
        self.app.text_area(key='outline').set_value('')
        with patch('core.requests.post', return_value=completion('新的章节正文。' * 250)) as post:
            self.app.button(key='generate_candidates').click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(post.call_count, 3)
        for call in post.call_args_list:
            self.assertNotIn(ORIGINAL, call.kwargs['json']['messages'][-1]['content'])

    def test_reediting_replaces_candidates_and_saved_outline(self):
        for outline, body in [(EDITED, '第一版正文。' * 250),
                              (EDITED.replace('红色钥匙', '绿色信封'), '第二版正文。' * 250)]:
            self.app.text_area(key='outline').set_value(outline)
            with patch('core.requests.post', return_value=completion(body)) as post:
                self.app.button(key='generate_candidates').click().run()
            self.assertFalse(self.app.exception)
            self.assertEqual(post.call_count, 3)
            for call in post.call_args_list:
                self.assertIn(outline, call.kwargs['json']['messages'][-1]['content'])
            self.assertEqual(self.app.text_area[ next(i for i, w in enumerate(self.app.text_area) if w.label == '人工编辑正文') ].value, body)
        next(button for button in self.app.button if button.label == '保存章节').click().run()
        self.assertFalse(self.app.exception)
        with core.connection() as db:
            saved_body, metadata = db.execute('SELECT body,metadata FROM chapters').fetchone()
        self.assertEqual(saved_body, body)
        self.assertEqual(json.loads(metadata)['outline'], outline)

    def test_automatic_continuations_keep_the_edited_outline(self):
        self.app.text_area(key='outline').set_value(EDITED)
        self.app.select_slider(key='target').set_value(1000)
        responses = [completion('甲' * 300), completion('乙' * 700)] * 3
        with patch('core.requests.post', side_effect=responses) as post:
            self.app.button(key='generate_candidates').click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(post.call_count, 6)
        for call in post.call_args_list:
            prompt = call.kwargs['json']['messages'][-1]['content']
            self.assertIn(EDITED, prompt)
            self.assertNotIn(ORIGINAL, prompt)


class ChapterPromptPriorityTests(unittest.TestCase):
    def test_edited_outline_follows_old_context_summary_and_target(self):
        context = '作品：测试\n题材：校园\n设定：林澈进入档案室。'
        previous = '林澈打算寻找蓝色钥匙。'
        chapter = '第一章：进入档案室。'
        prompt = core.build_chapter_prompt(context, EDITED, previous, '', chapter, '用行动推进')
        self.assertIn(EDITED, prompt)
        self.assertIn(previous, prompt)
        self.assertIn(chapter, prompt)
        self.assertIn('以“最终人物卡与创作任务卡、大纲（作者当前编辑稿）”为最高优先级', prompt)
        self.assertIn('如果它们与编辑稿的角色、事件、地点、时间线或冲突不一致，忽略冲突部分', prompt)


if __name__ == '__main__':
    unittest.main()
