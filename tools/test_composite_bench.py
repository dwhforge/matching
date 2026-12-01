import collections, unittest
from composite_bench import build_suite,quality,summarize_relation

class CompositeFixtureTests(unittest.TestCase):
    def test_counts_and_splits(self):
        s=build_suite();self.assertEqual(collections.Counter(r['split'] for r in s['cases']),{'validation':12,'test':68});self.assertEqual(len(s['facts']),6)
        self.assertEqual(len({r['id'] for r in s['cases']}),80)
        a={r['group'] for r in s['cases'] if r['split']=='test'};b={r['group'] for r in s['cases'] if r['split']=='validation'};self.assertFalse(a&b)
        self.assertEqual(len(s['feedback'][0]['tests']),4)
    def test_panels(self):
        s=build_suite();by={r['id']:r for r in s['cases']}
        for p in s['panels']:
            rows=[by[x] for x in p['cases']];self.assertGreaterEqual(len(rows),2);self.assertTrue(all(r['left']==rows[0]['left'] for r in rows));self.assertEqual(len({r['right']['id'] for r in rows}),len(rows));self.assertTrue(all(r['split']=='test' for r in rows))
    def test_no_implicit_gold_knowledge(self):
        s=build_suite();known={r['left']['id'] for r in s['facts']}
        self.assertTrue(all(r['left']['id'] not in known for r in s['cases'] if r.get('relation_truth')))
        self.assertTrue(all(r['expected']=='review' for r in s['cases'] if r.get('relation_truth')))
    def test_metrics(self):
        s=build_suite();rows=[dict(r,predicted=r['expected'],evidence=[{'score':0.9 if r.get('relation_truth')=='match' else 0.1}]) for r in s['cases'] if r['split']=='test'];self.assertEqual(quality(rows)['accuracy'],1);self.assertEqual(summarize_relation(rows)['auc'],1);self.assertEqual(summarize_relation(rows)['within_source_rank_accuracy'],1)
        self.assertEqual(quality([dict(expected='review',predicted='match')])['false_match'],1)
if __name__=='__main__':unittest.main()
