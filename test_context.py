import json,tempfile,unittest,sqlite3
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager
from streamlit.testing.v1 import AppTest
import core
class ContextTests(unittest.TestCase):
    def test_migration_and_restore(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'data').mkdir()
            path=root/'data/chapters.db'
            db=sqlite3.connect(path)
            db.execute('CREATE TABLE chapters(id INTEGER PRIMARY KEY,title TEXT,body TEXT)')
            db.execute("INSERT INTO chapters VALUES(1,'old','old body')");db.commit();db.close()
            with patch('core.ROOT',root):
                with core.connection() as db:
                    self.assertEqual(db.execute('SELECT metadata FROM chapters WHERE id=1').fetchone()[0],'{}')
                    data={'title':'saved title','genre':'科幻','premise':'saved premise','style':'saved style','outline':'saved outline','chapter':'chapter 1','target':2000,'previous':'summary','opinion':'保留悬念，先埋线索'}
                    db.execute('INSERT INTO chapters(title,body,metadata) VALUES(?,?,?)',('new','saved body',json.dumps(data)))
                a=AppTest.from_file(str(Path(__file__).parent/'app.py')).run()
                a.button(key='restore_2').click().run()
                self.assertFalse(a.exception)
                self.assertEqual(a.text_area(key='outline').value,'saved outline')
                self.assertEqual(a.session_state['edited_outline'],'saved outline')
                self.assertEqual(a.session_state['opinion'],'保留悬念，先埋线索')
                self.assertEqual(a.session_state['opinion_draft'],'保留悬念，先埋线索')
                self.assertEqual(a.text_input(key='title').value,'saved title')
                self.assertIn('saved body',a.text_area(key='previous').value)
                self.assertEqual(a.selectbox(key='genre').value,'科幻')
    def test_opinion_dialog_saves_input(self):
        a=AppTest.from_file(str(Path(__file__).parent/'app.py')).run()
        a.button(key='open_opinion_dialog').click().run()
        a.text_area(key='opinion_draft').set_value('本章先埋线索，不揭示日记作者身份。').run()
        a.button(key='save_opinion').click().run()
        self.assertFalse(a.exception)
        self.assertEqual(a.session_state['opinion'],'本章先埋线索，不揭示日记作者身份。')
if __name__=='__main__':unittest.main()
