import unittest
from unittest.mock import patch
from core import generate_chapter, text_length
class LengthTests(unittest.TestCase):
    def test_count(self):
        self.assertEqual(text_length('甲 乙\n。'),3)
    @patch('core.chat',return_value='甲'*1500)
    def test_full(self,chat):
        body,note=generate_chapter('test','model','prompt',1500)
        self.assertEqual(text_length(body),1500)
        self.assertEqual(chat.call_count,1)
        self.assertFalse(note)
    @patch('core.chat',side_effect=['甲'*300,'乙'*700])
    def test_extend(self,chat):
        body,note=generate_chapter('test','model','prompt',1000)
        self.assertEqual(text_length(body),1000)
        self.assertEqual(chat.call_count,2)
    @patch('core.chat',side_effect=['甲'*300,RuntimeError('timeout')])
    def test_preserve(self,chat):
        body,note=generate_chapter('test','model','prompt',1000)
        self.assertEqual(text_length(body),300)
        self.assertTrue(note)
    @patch('core.chat',return_value='甲')
    def test_bounded(self,chat):
        body,note=generate_chapter('test','model','prompt',1000)
        self.assertEqual(chat.call_count,3)
        self.assertTrue(note)
