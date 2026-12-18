import os
import unittest
import tempfile
from unittest.mock import Mock, patch
from pathlib import Path

from streamlit.testing.v1 import AppTest
import core


class GenerationPromptTests(unittest.TestCase):
    def setUp(self):
        environment=patch.dict(os.environ,{'LONGCAT_API_KEY':'test-key'})
        environment.start()
        self.addCleanup(environment.stop)

    def test_current_edited_outline_is_sent_for_every_candidate(self):
        edited = '人物卡修订：林澈不得进入档案室。大纲修订：本章发现红色钥匙。'
        passing = {'校园': 0.80, '悬疑': 0.08, '科幻': 0.07, '仙侠': 0.05}
        generate = Mock(return_value=('候选正文', ''))
        predict = Mock(return_value=(passing, 'test'))

        with patch('core.generate_chapter', generate), patch('core.predict', predict):
            app = AppTest.from_file(str(Path(__file__).parent / 'app.py')).run()
            app.text_area(key='premise').set_value('旧设定：林澈可以进入档案室。').run()
            app.text_area(key='outline').set_value(edited).run()
            app.button(key='generate_candidates').click().run()

        self.assertFalse(app.exception)
        self.assertEqual(generate.call_count, 3)
        for call in generate.call_args_list:
            prompt = call.args[2]
            self.assertIn(edited, prompt)
            self.assertIn('旧设定：林澈可以进入档案室。', prompt)
            self.assertIn('以编辑稿为准', prompt)
        self.assertTrue(all(call.kwargs['model_kind'] == core.CREATIVE_CLASSIFIER_KIND for call in predict.call_args_list))


class GenreFlowTests(unittest.TestCase):
    def setUp(self):
        environment=patch.dict(os.environ,{'LONGCAT_API_KEY':'test-key'})
        environment.start()
        self.addCleanup(environment.stop)
        directory=tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root=Path(directory.name)
        (root/'data').mkdir()
        patcher=patch('core.ROOT',root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def app(self):
        return AppTest.from_file(str(Path(__file__).parent/'app.py'),default_timeout=10).run()

    def test_campus_defaults_reach_outline_and_all_candidates(self):
        outline='一、人物卡\n沈知微与许蔓：读书会成员。\n二、五章大纲\n第一章：两人因共写日记的公开范围产生分歧。'
        generate=Mock(return_value=('候选正文',''))
        scores={'校园':0.80,'悬疑':0.08,'科幻':0.07,'仙侠':0.05}
        with patch('core.chat',return_value=outline) as chat, patch('core.generate_chapter',generate), patch('core.predict',return_value=(scores,'test')):
            app=self.app()
            self.assertEqual(app.selectbox(key='genre').value,'校园')
            self.assertEqual(app.text_input(key='title').value,'同一本日记')
            self.assertIn('共写日记',app.text_area(key='premise').value)
            self.assertIn('全书围绕两人共用的同一本日记展开',app.text_area(key='premise').value)
            self.assertIn('同伴关系和自我成长',app.text_input(key='style').value)
            self.assertNotIn('追踪线索',app.text_input(key='chapter').value)
            app.button(key='generate_outline').click().run()
            self.assertFalse(app.exception)
            outline_prompt=chat.call_args.args[2]
            self.assertIn('作品：同一本日记',outline_prompt)
            self.assertIn('不另拟标题',outline_prompt)
            self.assertIn('全书围绕两人共用的同一本日记展开',outline_prompt)
            self.assertIn('【题材主线约束：校园】',outline_prompt)
            self.assertIn('因是否公开一篇谈论社团落选的日记产生分歧',outline_prompt)
            self.assertNotIn('第三份证词',outline_prompt)
            app.button(key='generate_candidates').click().run()
        self.assertFalse(app.exception)
        self.assertEqual(generate.call_count,3)
        for call in generate.call_args_list:
            prompt=call.args[2]
            self.assertIn(outline,prompt)
            self.assertIn('【题材主线约束：校园】',prompt)
            self.assertIn('同伴关系与自我成长为主线',prompt)
            self.assertIn('只有作者在设定、编辑稿或创作意见中明确要求混合题材',prompt)

    def test_untouched_legacy_campus_example_is_migrated(self):
        app=self.app()
        legacy={
            'title':'没有记录的日记',
            'premise':'大一新生沈知微参加图书馆读书会，和室友许蔓发起一本共写日记，记录成绩单与活动报道之外的校园生活。两人因是否公开一篇谈论社团落选的日记产生分歧，在课程、宿舍与社团合作中学会表达、尊重与承担。',
            'style':'克制温暖，贴近校园日常，以同伴关系和自我成长推进，人物动机合理',
            'chapter':'第一章：加入读书会，与室友发起共写日记，因公开范围产生第一次分歧',
        }
        for field,value in legacy.items():
            app.session_state[field]=value
        app.session_state['preset_version']=1
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.text_input(key='title').value,'同一本日记')
        self.assertIn('全书围绕两人共用的同一本日记展开',app.text_area(key='premise').value)

    def test_legacy_title_does_not_override_authored_premise(self):
        app=self.app()
        app.session_state['preset_version']=1
        app.session_state['genre']='校园'
        app.session_state['title']='没有记录的日记'
        app.session_state['premise']='作者自己改写的校园故事'
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.text_input(key='title').value,'没有记录的日记')
        self.assertEqual(app.text_area(key='premise').value,'作者自己改写的校园故事')

    def test_genre_switch_updates_untouched_examples(self):
        app=self.app()
        for genre in ['悬疑','科幻','仙侠','校园']:
            with self.subTest(genre=genre):
                app.selectbox(key='genre').select(genre).run()
                self.assertFalse(app.exception)
                preset=core.GENRE_PRESETS[genre]
                self.assertEqual(app.text_input(key='title').value,preset['title'])
                self.assertEqual(app.text_area(key='premise').value,preset['premise'])
                self.assertEqual(app.text_input(key='style').value,preset['style'])
                self.assertEqual(app.text_input(key='chapter').value,preset['chapter'])

    def test_genre_switch_preserves_authored_content_and_marks_outline_stale(self):
        app=self.app()
        with patch('core.chat',return_value='作者的大纲'):
            app.button(key='generate_outline').click().run()
        app.text_input(key='title').set_value('作者的作品').run()
        app.text_area(key='premise').set_value('作者的设定').run()
        app.text_input(key='style').set_value('作者的风格').run()
        app.text_input(key='chapter').set_value('作者的章节目标').run()
        app.selectbox(key='genre').select('悬疑').run()
        self.assertFalse(app.exception)
        self.assertEqual(app.text_input(key='title').value,'作者的作品')
        self.assertEqual(app.text_area(key='premise').value,'作者的设定')
        self.assertEqual(app.text_input(key='style').value,'作者的风格')
        self.assertEqual(app.text_input(key='chapter').value,'作者的章节目标')
        self.assertEqual(app.text_area(key='outline').value,'作者的大纲')
        self.assertTrue(any('创作设定已变化' in item.value for item in app.warning))


class BackendCredentialTests(unittest.TestCase):
    def test_no_api_key_widget_and_legacy_session_secret_is_removed(self):
        with patch('core.configured_api_key',return_value='backend-secret'):
            app=AppTest.from_file(str(Path(__file__).parent/'app.py')).run()
            app.session_state['api_key']='legacy-secret'
            app.run()
        self.assertFalse(app.exception)
        self.assertFalse(any('API Key' in item.label for item in app.text_input))
        self.assertNotIn('api_key',app.session_state)
        self.assertFalse(app.button(key='generate_outline').disabled)

    def test_backend_credential_is_used_without_entering_page_session(self):
        outline='一、人物卡\n后端生成。\n二、五章大纲\n第一章：测试。'
        with (patch('core.configured_api_key',return_value='backend-secret'),
              patch('core.generate_outline',return_value=outline) as generate):
            app=AppTest.from_file(str(Path(__file__).parent/'app.py')).run()
            app.button(key='generate_outline').click().run()
        self.assertFalse(app.exception)
        self.assertEqual(generate.call_args.args[0],'backend-secret')
        self.assertNotIn('api_key',app.session_state)

    def test_missing_backend_credential_disables_generation(self):
        with patch('core.configured_api_key',return_value=''):
            app=AppTest.from_file(str(Path(__file__).parent/'app.py')).run()
        self.assertFalse(app.exception)
        self.assertTrue(app.button(key='generate_outline').disabled)
        self.assertTrue(any('后端大模型连接尚未配置' in item.value for item in app.warning))


if __name__ == '__main__':
    unittest.main()
