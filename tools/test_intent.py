"""Contract/runner tests. Fake compiler/CLI exercise orchestration, not model accuracy."""
import collections
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from compile_intent import read, validate_request, cache_key, config
from intent_bench import run, quality, reference_holdout

ROOT=Path('fixtures/v07')

# Only a harness test double. No simulated accuracy is reported as model performance.
FAKE_CLI='''#!/usr/bin/env python3
import json,sys,os
from pathlib import Path
assert not any(k.startswith("COMPILER_") for k in os.environ)
cmd=sys.argv[1]
if cmd=="compile-intent":
    req=json.load(open(sys.argv[2])); proposal=json.load(open(sys.argv[3]));print(json.dumps({"request":req,"proposal":proposal,"compiler":sys.argv[4]}))
elif cmd=="benchmark-intent":
    rows=json.load(open(sys.argv[3])); c={k:sum(r["expected"]==k for r in rows) for k in ("match","reject","review")}
    print(json.dumps(dict(simulation_only=True,total=len(rows),correct=c["review"],unsafe_matches=0,suggested_correct=c["review"],unsafe_suggestions=0,false_rejects=0,hard_negative_total=c["reject"],hard_negative_rejected=0,hard_negative_review=c["reject"],hard_negative_false_match=0,positive_total=c["match"],positive_matched=0,review_expected=c["review"],review_correct=c["review"],review_rejected=0,top_k=30,retrieval={"queries_with_positive":0,"hits_at_1_after_filter":0,"hits_at_k_after_filter":0,"negative_top1_after_filter":0,"rows":[]},rows=[dict(group=r["group"],language="mixed",expected=r["expected"],result=dict(left=r["left"],right=r["right"],decision="review"),intent_assessment={"suggested_decision":"review"}) for r in rows])))
else:raise RuntimeError(cmd)
'''

class ContractTests(unittest.TestCase):
    def test_compiler_inputs_strictly_names_and_three_descriptions(self):
        for p in list(ROOT.glob('*-intent.json'))+list(ROOT.glob('*-domain.json'))+[ROOT/'blind.json']:
            validate_request(read(p))
        req=read(ROOT/'economic-intent.json')
        for forbidden in ('left_samples','right_samples','statistics','holdout','examples'):
            with self.assertRaises(ValueError):validate_request({**req,forbidden:[]})
        with self.assertRaises(ValueError):validate_request({**req,'left_schema':[{'name':'text','description':'sample text'}]})

    def test_holdout_contrasts(self):
        rows=[]
        for p in ROOT.glob('*-holdout.json'):rows+=read(p)
        self.assertEqual(collections.Counter(r['expected'] for r in rows),{'match':37,'reject':70,'review':10})
        self.assertEqual(sum(r.get('critical')=='sales_vs_production' for r in rows),11)
        self.assertEqual(len({(r['left']['id'],r['right']['id']) for r in rows}),len(rows))
        groups=collections.defaultdict(list)
        for r in rows:groups[r['group']].append(r)
        for g in groups.values():
            self.assertEqual(len({json.dumps(r['left'],sort_keys=True) for r in g}),1)
            if any(r['expected']=='reject' for r in g):self.assertTrue(any(r['expected']=='match' for r in g))
        self.assertTrue(all(r['expected']=='reject' for r in rows if r.get('critical')))

    def test_quality_requires_real_rejection_not_review(self):
        r={'unsafe_matches':0,'unsafe_suggestions':0,'false_rejects':0,'review_rejected':0,'critical_rejected':10,'critical_total':11,'hard_negative_total':70,'hard_negative_rejected':69,'positive_total':37,'positive_matched':37,'review_correct':10,'review_expected':10}
        with patch.dict(os.environ,{'MIN_HARD_NEGATIVE_RECALL':'0.90','MIN_POSITIVE_RECALL':'0.70'},clear=False):
            self.assertEqual(quality(r),'CRITICAL_MISSED')
            r['critical_rejected']=11;self.assertEqual(quality(r),'PASS')
            r['unsafe_suggestions']=1;self.assertEqual(quality(r),'UNSAFE')
            r['unsafe_suggestions']=0;r['hard_negative_rejected']=0;self.assertEqual(quality(r),'LOW_COVERAGE')

    def test_reference_is_test_only(self):
        with tempfile.TemporaryDirectory() as t:
            rows=read(reference_holdout(Path(t)))
            self.assertEqual(len(rows),384)
            self.assertEqual(collections.Counter(r['expected'] for r in rows),{'match':64,'reject':128,'review':192})

    def test_http_cache_shared_blind_and_resume(self):
        requests=[];proposal=read(ROOT/'economic-expert.json')
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*_):pass
            def send_json(self,obj):
                raw=json.dumps(obj).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
            def do_GET(self):
                self.send_json({'data':[{'id':'mock'}]})
            def do_POST(self):
                body=json.loads(self.rfile.read(int(self.headers['Content-Length'])));requests.append(body)
                self.send_json({'model':'mock','choices':[{'finish_reason':'stop','message':{'content':json.dumps(proposal)}}],'usage':{'prompt_tokens':123,'completion_tokens':45}})
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            with tempfile.TemporaryDirectory() as t:
                t=Path(t);cli=t/'fake-cli';cli.write_text(FAKE_CLI);cli.chmod(0o755)
                env={'COMPILER_BASE_URL':f'http://127.0.0.1:{server.server_port}/v1','COMPILER_MODEL':'mock','COMPILER_API_KEY':'test-secret','COMPILER_JSON_MODE':'1','COMPILER_EXTRA_JSON':'{}','INTENT_CACHE_DIR':str(t/'cache'),'INTENT_DOMAINS':'economic finance','COMPILE_MODES':'blind domain_only intent expert','INTENT_BACKENDS':'rust','INTENT_REFERENCE':'0','INTENT_STRICT_QUALITY':'0','COMPILE_OFFLINE':'0','REPLAY_ONLY':'0','FORCE_RECOMPILE':'0','RESUME':'0','INTENT_BUILD_FEATURES':''}
                with patch.dict(os.environ,env,clear=False),contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(run(t/'results',str(cli)),0)
                    self.assertEqual(len(requests),5) # one blind, two domain, two intent
                    for body in requests:
                        req=json.loads(body['messages'][1]['content']);validate_request(req)
                        self.assertEqual(len(body['messages']),2)
                        self.assertNotIn('test-secret',json.dumps(body))
                    ledger=read(t/'results/summary.json')
                    self.assertEqual(len(ledger),16)
                    self.assertTrue(any(r.get('compile_source')=='same_run' for r in ledger))
                    self.assertTrue(any(r.get('quality_status')=='CRITICAL_MISSED' for r in ledger))
                    # No endpoint calls in replay; completed runtime reports are reused.
                    os.environ['REPLAY_ONLY']='1';os.environ['RESUME']='1'
                    self.assertEqual(run(t/'results',str(cli)),0);self.assertEqual(len(requests),5)
                    ledger=read(t/'results/summary.json');self.assertTrue(all(r['cached'] for r in ledger if 'cached' in r))
        finally:server.shutdown();server.server_close();thread.join()

    def test_unconfigured_compiler_preserves_expert_runtime(self):
        with tempfile.TemporaryDirectory() as t:
            t=Path(t);cli=t/'fake-cli';cli.write_text(FAKE_CLI);cli.chmod(0o755)
            env={'COMPILER_BASE_URL':'','COMPILER_MODEL':'','INTENT_CACHE_DIR':str(t/'cache'),'INTENT_DOMAINS':'economic','COMPILE_MODES':'blind expert','INTENT_BACKENDS':'rust','INTENT_REFERENCE':'0','INTENT_STRICT_QUALITY':'0','COMPILE_OFFLINE':'0','REPLAY_ONLY':'0','FORCE_RECOMPILE':'0','RESUME':'0','INTENT_BUILD_FEATURES':''}
            with patch.dict(os.environ,env,clear=False),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run(t/'results',str(cli)),1)
                statuses={r['experiment']:r['status'] for r in read(t/'results/summary.json')}
                self.assertEqual(statuses,{'economic/blind/compile':'FAIL','economic/expert/compile':'OK','economic/blind/contrasts/rust':'BLOCKED','economic/expert/contrasts/rust':'OK'})

    def test_invalid_endpoint_is_rejected(self):
        with patch.dict(os.environ,{'COMPILER_BASE_URL':'http://192.168.1.1:bad/v1','COMPILER_MODEL':'test'},clear=False):
            with self.assertRaises(ValueError):config()

if __name__=='__main__':unittest.main()
