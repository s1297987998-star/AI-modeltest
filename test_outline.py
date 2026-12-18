import unittest
from unittest.mock import patch
from core import clean_outline_ending, generate_outline, genre_guidance, OUTLINE_RULES
class OutlineTests(unittest.TestCase):
    def test_remove_invitation(self):
        text='一、人物卡\n主角：林知夏\n二、五章大纲\n第五章：她发现门后的脚印。\n\n---\n\n需要我展开某一章的详细正文，或调整人物设定吗？'
        result=clean_outline_ending(text)
        self.assertTrue(result.endswith('她发现门后的脚印。'))
        self.assertNotIn('需要我',result)
    def test_preserve_story_question(self):
        text='第五章\n章末悬念：门外的人究竟是谁？'
        self.assertEqual(clean_outline_ending(text),text)
    def test_preserve_dialogue(self):
        text='第五章\n章末钩子：她低声问：“需要我留下吗？”'
        self.assertEqual(clean_outline_ending(text),text)
    @patch('core.chat',return_value='一、人物卡\n二、五章大纲\n第五章：真相浮现。\n需要我继续吗？')
    def test_rules_and_cleanup(self,chat):
        result=generate_outline('test','model','题材：悬疑')
        self.assertIn(OUTLINE_RULES,chat.call_args.args[2])
        self.assertTrue(result.endswith('真相浮现。'))

    @patch('core.chat',return_value='一、人物卡\n二、五章大纲\n第五章：两人完成读书会。')
    def test_selected_genre_controls_outline_even_when_premise_mentions_another(self,chat):
        generate_outline('test','model','题材：校园\n设定：图书馆读书会讨论悬疑小说。')
        prompt=chat.call_args.args[2]
        self.assertIn('【题材主线约束：校园】',prompt)
        self.assertIn('同伴关系与自我成长为主线',prompt)
        self.assertIn('不强制每章设置秘密、异常或反转',prompt)
        self.assertNotIn('【题材主线约束：悬疑】',prompt)

    def test_explicit_genre_takes_priority_over_context(self):
        guidance=genre_guidance('题材：校园',genre='悬疑')
        self.assertIn('【题材主线约束：悬疑】',guidance)
        self.assertNotIn('【题材主线约束：校园】',guidance)

    def test_unknown_genre_does_not_imply_campus(self):
        self.assertEqual(genre_guidance('设定：校园里的日记。'),'')
