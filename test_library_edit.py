import json
import sqlite3
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class LibraryEditTests(unittest.TestCase):
    def test_edit_updates_content_and_saved_outline_without_opinion(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'chapters.db'

            @contextmanager
            def connection():
                db = sqlite3.connect(path)
                try:
                    with db:
                        yield db
                finally:
                    db.close()

            metadata = {
                'genre': '悬疑',
                'title': '旧作品名',
                'premise': '旧设定',
                'style': '旧风格',
                'outline': '旧任务卡与大纲',
                'chapter': '第一章旧目标',
                'target': 1500,
                'previous': '旧摘要',
                'opinion': '这条意见编辑后不需要保留',
            }
            with connection() as db:
                db.execute('CREATE TABLE chapters(id INTEGER PRIMARY KEY,title TEXT,body TEXT,metadata TEXT)')
                db.execute(
                    'INSERT INTO chapters(id,title,body,metadata) VALUES(?,?,?,?)',
                    (1, '旧章节标题', '旧正文', json.dumps(metadata, ensure_ascii=False)),
                )

            with patch('core.connection', side_effect=connection):
                app = AppTest.from_file(str(Path(__file__).parent / 'app.py')).run()
                self.assertFalse(app.exception)
                app.button(key='edit_1').click().run()
                app.text_input(key='edit_name_1').set_value('新章节标题').run()
                app.text_area(key='edit_body_1').set_value('新正文内容').run()
                app.text_area(key='edit_outline_1').set_value('新任务卡与大纲').run()
                app.text_area(key='edit_premise_1').set_value('新设定').run()
                app.button(key='save_edit_1').click().run()

            self.assertFalse(app.exception)
            with connection() as db:
                row = db.execute('SELECT title,body,metadata FROM chapters WHERE id=1').fetchone()
            self.assertEqual(row[0], '新章节标题')
            self.assertEqual(row[1], '新正文内容')
            saved = json.loads(row[2])
            self.assertEqual(saved['outline'], '新任务卡与大纲')
            self.assertEqual(saved['premise'], '新设定')
            self.assertNotIn('opinion', saved)
            self.assertTrue(any('已更新' in item.value for item in app.success))


if __name__ == '__main__':
    unittest.main()
