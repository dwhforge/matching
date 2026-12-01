import unittest
from decision_bench import cases, validate, summarize
class DecisionTest(unittest.TestCase):
    def test_plan(self):
        rows=list(cases(0))
        self.assertEqual(sum(s=='reference' for s,*_ in rows),768)
        for s,m,i,l,g,r in rows:
            self.assertIn(g,r['options'])
            self.assertEqual('Domain:' in r['context'], m!='blind')
            self.assertNotIn('gold',r)
    def test_metrics(self):
        rows=[dict(prediction='equivalent',gold='conflict',confidence=.9,margin=.8,ms=3,probabilities={'equivalent':.9,'conflict':.1}),dict(gold='unknown',error='fail')]
        x=summarize(rows); self.assertEqual(x['errors'],1); self.assertEqual(x['thresholds']['0.8']['unsafe_equivalent'],1)
        self.assertEqual(x['thresholds']['0.8']['coverage'],.5)
    def test_validation(self):
        r={'options':{'a':'A','b':'B'}}
        validate(r,{'a':.5,'b':.5})
        for p in ({'a':1}, {'a':.8,'b':.8}, {'a':float('nan'),'b':.1}):
            with self.assertRaises(ValueError): validate(r,p)
if __name__=='__main__': unittest.main()
