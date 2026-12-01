import copy,json,tempfile,unittest,os
from unittest.mock import patch
from pathlib import Path
from assisted_fixtures import groups
from assisted_bench import validate,metrics,report,snapshot_for,compile_modes,with_llm_approaches
class AssistedTests(unittest.TestCase):
    def test_compiler_settings_never_enable_llm_implicitly(self):
        with patch.dict(os.environ,{'COMPILER_BASE_URL':'http://invalid.local/v1','COMPILER_MODEL':'configured'},clear=True):
            self.assertEqual(compile_modes(),['control'])
            os.environ['ASSISTED_COMPILE_MODE']='both'
            self.assertEqual(compile_modes(),['control','llm'])
            os.environ['ASSISTED_COMPILE_MODE']='llm'
            with self.assertRaises(ValueError):compile_modes()
    def test_llm_ranking_requires_explicit_opt_in_and_retains_baseline(self):
        with patch.dict(os.environ,{'COMPILER_MODEL':'configured'},clear=True):
            self.assertEqual(with_llm_approaches(['fuzzy']),['fuzzy'])
            with self.assertRaises(ValueError):with_llm_approaches(['fuzzy-llm'])
            os.environ['ASSISTED_LLM_RANK']='1'
            self.assertEqual(with_llm_approaches(['fuzzy','frida-reranker']),['fuzzy','frida-reranker','fuzzy-llm','frida-reranker-llm'])
    def test_fixtures(self):
        gs=list(groups());self.assertEqual(len(gs),12)
        for g in gs:
            validate(g['request']);ids={r['id'] for r in g['right']};self.assertEqual(len(ids),len(g['right']))
            for q in g['queries']:
                self.assertTrue(set(q['expected_ids'])<=ids);self.assertFalse(set(q['expected_ids'])&set(q['dangerous_ids']))
        self.assertEqual(max(g['scale'] for g in gs),100000)
    def test_metadata_only(self):
        r=copy.deepcopy(next(groups())['request']);r['intent']['left_samples']=[]
        with self.assertRaises(ValueError):validate(r)
    def test_fact_mapping_is_bound(self):
        g=next(g for g in groups() if g['id']=='department-parent');p={'proposal':copy.deepcopy(g['control'])};p['proposal']['rules'].reverse();self.assertTrue(all(f['rule']==0 for f in snapshot_for(g,p)['facts']));p['proposal']['rules'].pop(0)
        with self.assertRaises(ValueError):snapshot_for(g,p)
    def test_retrieval_vs_ranking_metrics(self):
        def row(ids,ranked,gold,corridor='red'):
            return dict(expected_ids=gold,dangerous_ids=['wrong'],retrieval={'shortlist':[{'right_id':i} for i in ids],'right_total':100},ranking={'corridor':corridor,'candidates':[{'right_id':i} for i in ranked]},retrieval_ns=100,ranking_ns=200)
        r=dict(predictions=[row(['wrong'],['wrong'],['gold']),row(['gold','wrong'],['wrong','gold'],['gold']),row(['gold'],['gold'],['gold'],'green'),row(['a','b'],['a','b'],['a','b'],'green')],index_build_ns=100,model_load_ns=0)
        m=metrics(r);self.assertEqual(m['retrieved'],3);self.assertEqual(m['hits1'],2);self.assertEqual(m['green_wrong'],1);self.assertEqual(m['dangerous_top1'],2);self.assertAlmostEqual(m['hits1_given_retrieval'],2/3)
    def test_blocked_report(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);report(next(groups()),d,{}, {'compile':'missing endpoint'},'llm');t=(d/'report.md').read_text();self.assertIn('BLOCKED',t);self.assertIn('ICE TTF',t);self.assertIn('missing endpoint',t)
if __name__=='__main__':unittest.main()
