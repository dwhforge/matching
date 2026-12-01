import unittest,copy
from case_study import build_groups,check_result,switch_metrics,methods
from assisted_bench import validate

class CaseStudyTests(unittest.TestCase):
    def test_panels_and_metadata(self):
        gs=list(build_groups());self.assertEqual(len(gs),len({g['id'] for g in gs}))
        families={g['family'] for g in gs if 'family' in g};self.assertEqual(len(families),12)
        for family in families:
            a,b=[g for g in gs if g.get('family')==family];self.assertEqual(a['right'],b['right']);self.assertEqual(a['queries'][0]['left'],b['queries'][0]['left']);self.assertNotEqual(a['queries'][0]['expected_ids'],b['queries'][0]['expected_ids'])
        for g in gs:
            validate(g['request']);ids={r['id'] for r in g['right']}
            self.assertLessEqual(len(ids),30)
            for q in g['queries']:
                self.assertTrue(set(q['expected_ids']+q['dangerous_ids'])<=ids);self.assertFalse(set(q['expected_ids'])&set(q['dangerous_ids']))
    def test_strict_switch_no_tie_credit(self):
        gs=list(build_groups());p=next(g for g in gs if g['id']=='switch-gas-product');o=next(g for g in gs if g['id']=='switch-gas-operation')
        def result(a,b):return {'predictions':[{'ranking':{'candidates':[{'right_id':'product','score':a},{'right_id':'operation','score':b}]}}]}
        results={(p['id'],'joint'):{'fuzzy-case':result(.9,.8)},(o['id'],'joint'):{'fuzzy-case':result(.7,.8)}}
        self.assertTrue(switch_metrics([p,o],results)[0]['strict_switch'])
        results[(o['id'],'joint')]['fuzzy-case']=result(.8,.8);self.assertFalse(switch_metrics([p,o],results)[0]['strict_switch'])
    def test_zero_runtime_calls_and_candidate_contract(self):
        g=next(build_groups());q=g['queries'][0]
        ids=['product','operation'];suite={'queries':[q],'right':g['right'],'plan':{'proposal':g['control']}}
        row={**q,'retrieval':{'shortlist':[{'right_id':x} for x in ids],'compatible':2},'ranking':{'candidates':[{'right_id':x,'rank':i+1,'evidence':[{}]} for i,x in enumerate(ids)]}}
        r={'llm_calls':0,'predictions':[row]};check_result(r,suite)
        bad=copy.deepcopy(r);bad['llm_calls']=1
        with self.assertRaises(ValueError):check_result(bad,suite)
        bad=copy.deepcopy(r);bad['predictions'][0]['ranking']['candidates'][0]['right_id']='invented'
        with self.assertRaises(ValueError):check_result(bad,suite)
    def test_offline_uses_no_model(self):
        for v in ('joint','split','quantity','aspect-only','paraphrase','llm'):self.assertEqual(methods(v,True),['jw-with-constraints','fuzzy'])

if __name__=='__main__':unittest.main()
