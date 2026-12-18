import os,sys,unittest,json,zipfile,io
from pathlib import Path
from unittest.mock import patch
os.chdir(Path(__file__).parent)
from core import assess_scores,predict,GENRES,parse_chapter_number,library_records,group_library_records,continuous_chapter_segments,build_work_export_package,connection
from prepare_calibration_split import assign_splits
from streamlit.testing.v1 import AppTest
class ProjectTests(unittest.TestCase):
    def setUp(self):
        environment=patch.dict(os.environ,{'LONGCAT_API_KEY':'test-key'})
        environment.start()
        self.addCleanup(environment.stop)

    def test_uncertainty(self):
        self.assertTrue(assess_scores(dict(zip(GENRES,[.27,.26,.24,.23])),GENRES[0])['uncertain'])
        self.assertFalse(assess_scores(dict(zip(GENRES,[.7,.1,.1,.1])),GENRES[0])['uncertain'])
    def test_empty(self):
        with self.assertRaises(ValueError): predict('  ')
    def test_group_split(self):
        works={f'{label}-{work}':{'metadata':{'genre':label}} for label in GENRES for work in range(5)}
        counts={work_id:12 for work_id in works}
        assignment,plan=assign_splits(works,counts)
        for label in GENRES:
            ids={work_id for work_id in works if works[work_id]['metadata']['genre']==label}
            self.assertTrue(ids & {key for key,value in assignment.items() if value=='train'})
            self.assertTrue(ids & {key for key,value in assignment.items() if value=='cal'})
            self.assertTrue(ids & {key for key,value in assignment.items() if value=='test'})
            self.assertEqual(len(plan[label]['cal']),1)
    def test_candidate_edits(self):
        a=AppTest.from_file('app.py').run()
        self.assertFalse(a.exception)
        scores=dict(zip(GENRES,[.27,.26,.24,.23]))
        with patch('core.chat',return_value='正文'),patch('core.predict',return_value=(scores,'test')):
            next(b for b in a.button if b.label=='生成三个候选并分析').click().run()
        self.assertFalse(a.exception)
        editor=next(x for x in a.text_area if x.label=='人工编辑正文')
        editor.set_value('edited draft').run()
        next(x for x in a.selectbox if x.label=='选择候选').select(1).run()
        next(x for x in a.selectbox if x.label=='选择候选').select(0).run()
        self.assertEqual(next(x for x in a.text_area if x.label=='人工编辑正文').value,'edited draft')
        next(x for x in a.text_input if x.label=='作品名').set_value('changed').run()
        self.assertTrue(any('先前设定' in w.value for w in a.warning))
        self.assertTrue(next(b for b in a.button if b.label=='保存章节').disabled)


class BatchExportTests(unittest.TestCase):
    def saved(self, chapter_id, chapter, title='同一本日记', body=None):
        return (chapter_id, f'{title} / {chapter}', body or f'{chapter}正文',
                json.dumps({'title': title, 'chapter': chapter}, ensure_ascii=False))

    def test_parse_arabic_and_chinese_chapter_numbers(self):
        cases={'第3章：测试':3,'第十二章 公开':12,'第二十一章：合作':21,
               '第一百零五章':105,'第两百章':200,'第零章 序':0}
        for text,expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(parse_chapter_number(text),expected)
        self.assertIsNone(parse_chapter_number('校园日记'))

    def test_sort_continuous_segments_and_keep_gaps_separate(self):
        rows=[self.saved(1,'第三章'),self.saved(2,'第一章'),self.saved(3,'第五章'),
              self.saved(4,'第二章'),self.saved(5,'第六章'),self.saved(6,'未命名章节')]
        segments=continuous_chapter_segments(library_records(rows))
        self.assertEqual([[row['chapter_number'] for row in segment] for segment in segments],
                         [[1,2,3],[5,6],[None]])
        self.assertEqual([segment[0]['id'] for segment in segments],[2,3,6])

    def test_zip_contains_joined_and_separate_utf8_text_files(self):
        rows=[self.saved(1,'第三章',body='第三段'),self.saved(2,'第一章',body='第一段'),
              self.saved(3,'第五章',body='第五段'),self.saved(4,'第二章',body='第二段'),
              self.saved(5,'未命名章节',body='未编号正文')]
        records=library_records(rows)
        package,entries=build_work_export_package('同一本日记',records)
        with zipfile.ZipFile(io.BytesIO(package)) as archive:
            self.assertEqual(len(archive.namelist()),3)
            self.assertEqual(len(set(archive.namelist())),3)
            joined=archive.read(entries[0]['filename']).decode('utf-8')
            self.assertLess(joined.index('第一段'),joined.index('第二段'))
            self.assertLess(joined.index('第二段'),joined.index('第三段'))
            self.assertNotIn('第五段',joined)
            fifth=archive.read(entries[1]['filename']).decode('utf-8')
            unknown=archive.read(entries[2]['filename']).decode('utf-8')
            self.assertIn('第五段',fifth)
            self.assertNotIn('第三段',fifth)
            self.assertIn('未编号正文',unknown)

    def test_duplicate_numbers_do_not_overwrite_zip_entries(self):
        rows=[self.saved(1,'第一章',body='旧版第一章'),self.saved(2,'第一章',body='新版第一章'),
              self.saved(3,'第一章',body='第三版第一章'),self.saved(4,'第二章',body='第二章内容')]
        records=library_records(rows)
        self.assertTrue(all(len(segment)==1 for segment in continuous_chapter_segments(records)))
        package,entries=build_work_export_package('同一本日记',records)
        with zipfile.ZipFile(io.BytesIO(package)) as archive:
            self.assertEqual(len(archive.namelist()),len(entries))
            self.assertEqual(len(set(archive.namelist())),len(entries))
            all_text='\n'.join(archive.read(name).decode('utf-8') for name in archive.namelist())
            for body in ('旧版第一章','新版第一章','第三版第一章','第二章内容'):
                self.assertIn(body,all_text)

    def test_grouping_uses_work_title_and_supports_legacy_rows(self):
        modern=self.saved(1,'第一章',title='作品甲')
        legacy=(2,'作品乙 / 第二章：旧记录','旧正文','not-json')
        records=library_records([modern,legacy])
        groups=group_library_records(records)
        self.assertEqual(set(groups),{'作品甲','作品乙'})
        self.assertEqual(records[1]['chapter_number'],2)
        self.assertEqual(records[1]['chapter_label'],'第二章：旧记录')


if __name__=='__main__':unittest.main()


