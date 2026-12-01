import unittest,collections,copy
from conditional_bench import build_suite,validate,switch_metrics,quality
class ConditionalBenchTests(unittest.TestCase):
    def test_suite(self):
        s=build_suite()['cases'];self.assertEqual(sum(r['slice']=='legacy' for r in s),117)
        self.assertEqual(sum(r['split']=='validation' for r in s),28)
        self.assertEqual(sum(r['split']=='test' and r['switch_id'] is not None for r in s),60)
        for lang in ('ru','en','cross'):
            self.assertTrue(any(r['lang']==lang and r['switch_id'] for r in s))
        self.assertEqual(len(build_suite(True)['cases'])-len(s),384)
    def test_leakage(self):
        s=build_suite()['cases'];r=copy.deepcopy(s[0]);r['id']='extra';r['split']='test'
        with self.assertRaises(ValueError):validate(s+[r])
    def test_ties_are_not_switches(self):
        rs=[dict(r,score=.5,predicted='review') for r in build_suite()['cases'] if r['split']=='test' and r['switch_id']]
        q=switch_metrics(rs);self.assertEqual(q['switch_groups'],30);self.assertEqual(q['switch_ties'],30);self.assertEqual(q['switch_rank_accuracy'],0)
    def test_perfect(self):
        rs=[dict(r,score=1 if r['expected']=='match' else 0,predicted=r['expected']) for r in build_suite()['cases'] if r['split']=='test']
        q=quality(rs);self.assertEqual(q['switch_decision_accuracy'],1);self.assertEqual(q['critical_total'],11);self.assertEqual(q['critical_rejected'],11)
if __name__=='__main__':unittest.main()
