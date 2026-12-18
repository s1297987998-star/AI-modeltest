import unittest
from unittest.mock import patch, Mock
import requests
from core import chat, parse_completion

class CompletionTests(unittest.TestCase):
    def test_text(self):
        self.assertEqual(parse_completion({'choices':[{'message':{'content':' 大纲 '},'finish_reason':'stop'}]}),'大纲')
    def test_blocks(self):
        self.assertEqual(parse_completion({'choices':[{'message':{'content':[{'type':'text','text':'正文'}]}}]}),'正文')
    def test_reasoning_only(self):
        with self.assertRaisesRegex(RuntimeError,'思考'):
            parse_completion({'choices':[{'message':{'reasoning_content':'hidden'}}]})
    def test_truncated(self):
        with self.assertRaisesRegex(RuntimeError,'长度上限'):
            parse_completion({'choices':[{'message':{},'finish_reason':'length'}]})
    def test_missing(self):
        for data in ({}, {'choices':[]}, {'choices':[{'message':{}}]}, {'error':{'code':'x'}}, []):
            with self.subTest(data=data), self.assertRaises(RuntimeError): parse_completion(data)
    @patch('core.requests.post')
    def test_request(self, post):
        post.return_value=Mock(ok=True)
        post.return_value.json.return_value={'choices':[{'message':{'content':'人物卡与五章大纲'}}]}
        self.assertEqual(chat('test-secret','LongCat-2.5','test'),'人物卡与五章大纲')
        payload=post.call_args.kwargs['json']
        self.assertEqual(payload['thinking'],{'type':'disabled'})
        self.assertEqual(payload['max_tokens'],6000)
    @patch('core.requests.post', side_effect=requests.Timeout)
    def test_timeout(self, post):
        with self.assertRaisesRegex(RuntimeError,'超时'): chat('test','model','prompt')

if __name__=='__main__': unittest.main()
