"""No endpoint required: benchmark protocol invariants and exhaustive scan semantics."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory

from critical_fixtures import panels
from critical_bench import checked_reply, independent_llm, augmented_right, score_llm


class ProtocolTests(unittest.TestCase):
    def test_reject_unknown_or_fabricated_ids(self):
        with self.assertRaises(ValueError):
            checked_reply({'ranked_ids':['nonexistent'], 'decision':'match', 'reason':'invented'}, {'a','b'})
        with self.assertRaises(ValueError):
            checked_reply({'ranked_ids':['a','a'], 'decision':'match', 'reason':'duplicate'}, {'a','b'})
        with self.assertRaises(ValueError):
            checked_reply({'ranked_ids':['a'], 'decision':'GREEN', 'reason':'invalid'}, {'a','b'})

    def test_no_positive_is_not_ground_truth_negative(self):
        row = {'left_id':'x','expected_ids':[],'dangerous_ids':[], 'ranked_ids':['a'],
               'decision':'review','status':'OK','tokens':{},'calls':1}
        m = score_llm([row], 1)
        self.assertEqual(m['false_auto_match_known'], 0)
        self.assertEqual(m['review'], 1)
        self.assertTrue(m['qualified'])

    def test_scale_matches_rust_filler_contract(self):
        g = next(g for g in panels() if g['id']=='critical-org-scale-100k')
        universe = augmented_right(g)
        self.assertEqual(len(universe),100000)
        self.assertEqual(universe[0]['id'], 'scale-000004')
        self.assertEqual(universe[-1]['id'], 'near3')
        self.assertEqual(universe[0]['fields']['name']['value'],
                         'Synthetic reference object 000004 / Каталожная позиция 000004')

    def test_llm_only_gets_full_input_with_blinded_ids_and_no_gold(self):
        g=next(g for g in panels() if g['id']=='critical-broad-gas-industry')
        observed=[]
        def fake_request(base_url, model, key, system, body, timeout):
            observed.append(body)
            self.assertEqual(len(body['right']),len(g['right']))
            self.assertTrue(all(r['id'].startswith('r') for r in body['right']))
            self.assertTrue(body['left']['id'].startswith('l'))
            self.assertNotIn('expected_ids', str(body))
            self.assertNotIn('dangerous_ids', str(body))
            self.assertNotIn('control', str(body))
            answer=next(r['id'] for r in body['right'] if r['fields']['text']['value']=='Добыча природного газа')
            return ({'ranked_ids':[answer],'decision':'review','reason':'possible industry'},
                    {'prompt_tokens':12,'completion_tokens':9},0.1)
        opts=SimpleNamespace(llm_url='http://mock/v1',llm_model='mock',llm_key='',timeout=5,
                             llm_chunk=100,llm_max_calls=20)
        with TemporaryDirectory() as d, patch('critical_bench.llm_request',side_effect=fake_request):
            summary=independent_llm(g,opts,Path(d))
        self.assertEqual(summary['status'],'OK')
        self.assertEqual(summary['queries_completed'],1)
        self.assertEqual(summary['hit_at_1'],1)
        self.assertEqual(len(observed),1)

    def test_chunked_llm_inspects_all_right_and_reconciles(self):
        g=next(g for g in panels() if g['id']=='critical-broad-gas-industry')
        observed=[]
        def fake_request(base_url, model, key, system, body, timeout):
            observed.append(body)
            targets=[r['id'] for r in body['right'] if r['fields']['text']['value']=='Добыча природного газа']
            return ({'ranked_ids':targets,'decision':'review','reason':'candidate review'}, {},0.1)
        opts=SimpleNamespace(llm_url='http://mock/v1',llm_model='mock',llm_key='',timeout=5,
                             llm_chunk=2,llm_max_calls=20)
        with TemporaryDirectory() as d, patch('critical_bench.llm_request',side_effect=fake_request):
            result=independent_llm(g,opts,Path(d))
        self.assertEqual(result['status'],'OK')
        self.assertEqual(result['hit_at_1'],1)
        self.assertEqual(len(observed),3) # two chunks + global re-rank


    def test_runner_writes_full_report_without_llm_endpoint(self):
        from critical_bench import run
        g = next(g for g in panels() if g['id']=='critical-broad-gas-industry')
        def pretend_rust(cli, args, **kwargs):
            suite = __import__('json').loads(Path(args[1]).read_text())
            return {'llm_calls':0, 'index_build_ns':1, 'model_load_ns':0,
                    'predictions':[{'left':q['left']} for q in suite['queries']]}
        with TemporaryDirectory() as d, \
             patch('critical_bench.compile_group', return_value={'proposal':g['control']}), \
             patch('critical_bench.snapshot_for', return_value=g['snapshot']), \
             patch('critical_bench.rust', side_effect=pretend_rust), \
             patch('critical_bench.metrics', return_value={'retrieval_recall':0.5,'mrr':0.25,'hits1':1,'dangerous_top1':1}):
            opts=SimpleNamespace(out=Path(d)/'bench', revision='test', method=['fuzzy'],
                compile_mode=['control'],panel=[g['id']],cli=Path('/tmp/mock-cli'),timeout=5,
                llm_url='',llm_model='',llm_key='',llm_chunk=50,llm_max_calls=10,
                require_llm=False)
            self.assertEqual(run(opts), 0)
            report=opts.out/g['id']/'report.md'
            self.assertTrue(report.exists())
            self.assertIn('gas-chain',report.read_text())
            self.assertIn('matching:control:fuzzy',report.read_text())
            self.assertIn('BLOCKED_NO_LLM_ENDPOINT',report.read_text())


if __name__ == '__main__': unittest.main()
