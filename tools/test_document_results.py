import json
import tempfile
import unittest
from pathlib import Path
from document_results import generate, grouped_report, quality, cell


class DocumentResultsTests(unittest.TestCase):
    def test_cells(self):
        self.assertEqual(cell('a|b\n<c>'), 'a&#124;b<br>&lt;c&gt;')
        self.assertEqual(cell(0), '0')
        self.assertEqual(cell(None), '—')

    def test_quality_includes_review_errors(self):
        rows = [{'expected':'review','predicted':'match'}, {'expected':'match','predicted':'review'}, {'expected':'reject','predicted':'reject'}]
        self.assertEqual(quality(rows), [1,3,'0/1','1/1','0/1',1,0])

    def test_blocked_run_has_documents(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            self.assertFalse(generate(p))
            self.assertIn('PARTIAL / FAILED',(p/'documents/README.md').read_text())
            self.assertIn('BLOCKED',(p/'documents/conditional.md').read_text())
            self.assertIn('BLOCKED',(p/'documents/composite.md').read_text())

    def test_saved_results_and_inconsistent_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); folder=p/'conditional'; model=folder/'fuzzy'; model.mkdir(parents=True)
            out=p/'documents';out.mkdir()
            row=dict(id='a',domain='economic',group='g',split='test',left='Газ',right='Gas',condition='product',expected='match',lang='cross',slice='legacy',critical='')
            (folder/'suite.json').write_text(json.dumps({'cases':[row]}))
            (folder/'status.csv').write_text('approach,status,seconds\nfuzzy,OK,1\n')
            (model/'cold.json').write_text(json.dumps([dict(row,predicted='review',score=.55)]))
            self.assertTrue(grouped_report(p,out,'conditional',[]))
            report=out/'conditional-economic.md'
            self.assertIn('0/1',report.read_text());self.assertIn('0.550000',report.read_text())
            self.assertIn('Диагностические примеры ошибок',report.read_text())
            first=report.read_bytes();self.assertTrue(grouped_report(p,out,'conditional',[]));self.assertEqual(first,report.read_bytes())
            (model/'cold.json').write_text(json.dumps([dict(row,left='wrong',predicted='match',score=.55)]))
            self.assertFalse(grouped_report(p,out,'conditional',[]))
            self.assertIn('несогласованность входа',report.read_text())
            self.assertNotIn('0.550000',report.read_text())
            (model/'cold.json').unlink()
            self.assertFalse(grouped_report(p,out,'conditional',[]))
            self.assertIn('Неполный запуск',report.read_text())
