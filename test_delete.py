import os, sqlite3, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager
from streamlit.testing.v1 import AppTest

class DeleteTests(unittest.TestCase):
    def test_delete_only_selected_id(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'chapters.db'
            @contextmanager
            def connection():
                db=sqlite3.connect(path)
                try:
                    with db: yield db
                finally: db.close()
            with connection() as db:
                db.execute('CREATE TABLE chapters(id INTEGER PRIMARY KEY,title TEXT,body TEXT,metadata TEXT)')
                db.executemany('INSERT INTO chapters(id,title,body) VALUES(?,?,?)',[(1,'同名章节','第一条'),(2,'同名章节','第二条')])
            with patch('core.connection',side_effect=connection):
                app=AppTest.from_file(str(Path(__file__).parent/'app.py')).run()
                self.assertFalse(app.exception)
                self.assertTrue(app.button(key='delete_2').disabled)
                app.checkbox(key='delete_confirm_2').check().run()
                app.button(key='delete_2').click().run()
                self.assertFalse(app.exception)
                with connection() as db:
                    self.assertEqual(db.execute('SELECT id FROM chapters').fetchall(),[(1,)])
                self.assertEqual(len(app.expander),1)
                self.assertTrue(any('已删除' in message.value for message in app.success))

if __name__=='__main__': unittest.main()


