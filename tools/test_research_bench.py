import json, os, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import research_bench as b

class Tests(unittest.TestCase):
    def test_existing_split(self):
        r=b.reference();d=b.isolate(r['train'],r['validation'],r['feedback'],{'reference':r['test'],'adapt_test':r['adapt_test'],**{k:b.contrast_rows(k) for k in b.DOMAINS}})
        self.assertEqual(len(d['train']),1227);self.assertEqual(len(d['validation']),288);self.assertEqual(len(d['tests']['reference']),384);self.assertEqual(len(d['feedback']),286);self.assertEqual(len(d['tests']['adapt_test']),286)
        self.assertEqual(sum(len(d['tests'][k]) for k in b.DOMAINS),117)
        self.assertEqual(sum(r['critical']=='sales_vs_production' for r in d['tests']['economic']),11)
    def test_leakage_removes_group_not_test(self):
        a=b.row('a','b','match','g','x');other=b.row('q','w','reject','g','x');test=b.row('B','A','match','test','x')
        d=b.isolate([a,other],[],[],{'test':[test]});self.assertEqual(d['train'],[]);self.assertEqual(d['tests']['test'],[test]);self.assertEqual(d['removed']['train']['rows'],2)
    def test_review_is_not_reject(self):
        r=[dict(expected='reject',predicted='review',critical='sales_vs_production'),dict(expected='match',predicted='match'),dict(expected='review',predicted='reject')];m=b.metrics(r)
        self.assertEqual(m['hard_negative_rejected'],0);self.assertEqual(m['critical_rejected'],0);self.assertEqual(m['review_rejected'],1);self.assertEqual(m['false_reject'],0);self.assertEqual(m['coverage'],2/3);self.assertEqual(m['selective_accuracy'],1/2);self.assertEqual(b.quality_gate(m),'UNSAFE_OR_FALSE_REJECT')
    def test_conditional(self):
        c=b.conditional_cases();self.assertEqual([b.pairkey(r) for r in c['product']],[b.pairkey(r) for r in c['operation']]);self.assertEqual(sum(a['expected']!=z['expected'] for a,z in zip(c['product'],c['operation'])),6)
    def test_teacher_cache_and_no_examples(self):
        pairs=[dict(group=f'g{i}',left=f'Example {i}-{j}',right=f'Example {i}-{j+10}',expected='match' if j%2==0 else 'reject') for i in range(12) for j in range(4)]
        raw={'model':'mock','usage':{'prompt_tokens':10,'completion_tokens':100},'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'pairs':pairs})}}]}
        class Response:
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self):return json.dumps(raw).encode()
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'COMPILER_BASE_URL':'http://localhost:1234/v1','COMPILER_MODEL':'mock','TEACHER_PAIRS':'48','FORCE_RECOMPILE':'0','REPLAY_ONLY':'0'}),patch.object(b.urllib.request,'urlopen',return_value=Response()) as api:
            p=Path(d);tr,va=b.teacher('economic',p/'first',p/'cache');self.assertEqual(len(tr)+len(va),48)
            request=json.loads(api.call_args.args[0].data);user=json.loads(request['messages'][1]['content']);self.assertEqual(set(user),{'intent','target_pairs'});self.assertEqual(set(user['intent']),b.validate_request(b.intent_for('economic')).keys())
            self.assertNotIn('holdout',json.dumps(user));self.assertNotIn('samples',user['intent']);b.teacher('economic',p/'second',p/'cache');self.assertEqual(api.call_count,1);self.assertEqual(b.read(p/'second'/'compile-counters.json')['llm_calls'],0)
    def test_percentiles(self):
        self.assertEqual(b.percentile([1000000,2000000,3000000],.95),3);self.assertIsNone(b.percentile([],0.95))
if __name__=='__main__':unittest.main()
