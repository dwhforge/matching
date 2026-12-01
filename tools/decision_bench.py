#!/usr/bin/env python3
"""Offline decision benchmark. Labels never enter the model request."""
import argparse, json, math, time, resource, urllib.request, sys
from pathlib import Path
from collections import defaultdict

REL = {'equivalent':'Both describe the same business concept', 'conflict':'Different, incompatible or disjoint business concepts', 'left_broader':'Left includes right and additional cases', 'left_narrower':'Right includes left and additional cases', 'overlap':'Partially overlapping concepts, neither includes the other', 'unknown':'Insufficient information to decide'}
DIM = {'activity':'business activity or operation','product':'product or commodity','location':'geographic location','time':'time period','financial_measure':'financial measure','entity':'organization or person','facility':'physical facility','identifier':'identifier or code'}
YESNO = {'yes':'Yes, supported by the supplied records','no':'No, not supported by the supplied records','unknown':'Insufficient information'}
ROOT = Path(__file__).resolve().parents[1]

def read(name): return json.loads((ROOT / name).read_text())
def request(context, question, options): return dict(context=context, question=question, options=options)
def relation(left,right,domain):
    return request((f'Domain: {domain}\n' if domain else '')+f'Left: {left}\nRight: {right}', 'What is the semantic relation of the left business concept to the right?', REL)

def cases(limit):
    for c in read('fixtures/decision/domain-cases.json'):
        for mode, domain, gold in [('blind','',c.get('blind',c['label'])),('domain_only',c['domain'],c['label'])]+([('wrong_context',c['wrong_domain'],c['wrong_label'])] if 'wrong_domain' in c else []):
            yield 'domain',mode,c['id'],c['lang'],gold,relation(c['left'],c['right'],domain)
    rows=[r for r in read('fixtures/v4-relations-reference.json') if r['split']=='test']
    # Stable interleaving avoids taking only the first class or object for a smoke run.
    buckets=defaultdict(list)
    for r in rows: buckets[(r['group'],r['label'])].append(r)
    rows=[b[i] for i in range(max(map(len,buckets.values()))) for b in buckets.values() if i<len(b)]
    for i,r in enumerate(rows[:limit] if limit else rows):
        for mode,domain in [('blind',''),('domain_only','Business and economic activity / Экономическая деятельность')]:
            yield 'reference',mode,str(i),r['lang'],r['label'].lower(),relation(r['left'],r['right'],domain)
    for c in read('fixtures/decision/compiler-cases.json'):
        for mode,domain in [('blind',''),('domain_only',c['domain'])]:
            context=(f'Domain: {domain}\n' if domain else '')+'Records:\n'+'\n'.join(c['samples'])
            for key in DIM:
                gold=c['dimensions'].get(key,False)
                yield 'compiler_dimension',mode,c['id']+'/'+key,'mixed','yes' if gold else 'no',request(context,f'Do the records explicitly encode {DIM[key]} as a distinguishing characteristic?',YESNO)
            for i,h in enumerate(c['hypotheses']):
                yield 'compiler_hypothesis',mode,c['id']+'/'+str(i),'mixed',h['label'],relation(h['left'],h['right'],domain)

class RuJev:
    def __init__(self,path,threads):
        import torch
        from transformers import AutoModel, AutoTokenizer
        from safetensors.torch import load_file
        torch.set_num_threads(threads)
        self.torch=torch; self.tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.model=AutoModel.from_pretrained(path,local_files_only=True).eval()
        self.head=torch.nn.Linear(self.model.config.hidden_size,1).eval()
        self.head.load_state_dict(load_file(str(Path(path)/'head.safetensors')))
        self.cal=json.loads((Path(path)/'calibration.json').read_text())
    def score(self,r):
        t=self.torch; keys=list(r['options']); text=r['context']+'\nQuestion: '+r['question']
        enc=self.tok([text]*len(keys),[r['options'][k] for k in keys],truncation=True,max_length=self.cal['max_len'],padding=True,return_tensors='pt')
        with t.inference_mode():
            x=self.model(input_ids=enc['input_ids'],attention_mask=enc['attention_mask']).last_hidden_state[:,0]
            p=t.softmax(self.head(x).squeeze(-1)/self.cal['temperature'],dim=0).tolist()
        return dict(zip(keys,p))

class Kev:
    def __init__(self,port,timeout): self.url=f'http://127.0.0.1:{port}/v1/systemone'; self.timeout=timeout
    def score(self,r):
        data={'state':r['context'],'model':'kev-latest','questions':{'decision':{'type':'choice','instructions':r['question'],'criteria':r['options']}}}
        req=urllib.request.Request(self.url,json.dumps(data).encode(),{'Content-Type':'application/json'})
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=self.timeout) as resp:
            return json.load(resp)['answers']['decision']['probabilities']

def validate(r,p):
    if set(p)!=set(r['options']) or not all(isinstance(v,(int,float)) and math.isfinite(v) and 0<=v<=1 for v in p.values()) or abs(sum(p.values())-1)>0.005: raise ValueError(f'invalid scores: {p}')

def summarize(rows):
    n=len(rows); valid=[r for r in rows if 'prediction' in r]; correct=sum(r['prediction']==r['gold'] for r in valid)
    thresholds={}
    for threshold in (0.5,0.7,0.8,0.9,0.95):
        accepted=[r for r in valid if r['prediction']!='unknown' and r['confidence']>=threshold and r['margin']>=0.1]
        thresholds[str(threshold)]={'coverage':len(accepted)/n,'accuracy':sum(r['prediction']==r['gold'] for r in accepted)/len(accepted) if accepted else None,'unsafe_equivalent':sum(r['prediction']=='equivalent' and r['gold']!='equivalent' for r in accepted)}
    times=sorted(r['ms'] for r in valid)
    return {'total':n,'errors':n-len(valid),'accuracy':correct/n,'correct':correct,'brier':sum(sum((p-(k==r['gold']))**2 for k,p in r['probabilities'].items()) for r in valid)/len(valid) if valid else None,'p50_ms':times[len(times)//2] if times else None,'p95_ms':times[min(len(times)-1,int(.95*len(times)))] if times else None,'thresholds':thresholds}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--backend',choices=['rujev','kev','plan'],required=True); ap.add_argument('--out',type=Path); ap.add_argument('--model',default='models/ru-jev'); ap.add_argument('--port',type=int,default=8009); ap.add_argument('--threads',type=int,default=4); ap.add_argument('--limit',type=int,default=0); ap.add_argument('--timeout',type=int,default=120); ap.add_argument('--worker',action='store_true'); a=ap.parse_args()
    if a.worker:
        if a.backend=='plan': ap.error('plan cannot be a worker')
        model=RuJev(a.model,a.threads) if a.backend=='rujev' else Kev(a.port,a.timeout)
        for line in sys.stdin:
            try:
                r=json.loads(line); p=model.score(r); validate(r,p); reply={'probabilities':p}
            except Exception as exc: reply={'error':str(exc)}
            print(json.dumps(reply),flush=True)
        return 0
    if a.out is None: ap.error('--out required unless --worker')
    a.out.mkdir(parents=True,exist_ok=True)
    plan=list(cases(a.limit)); (a.out/'plan.json').write_text(json.dumps([dict(suite=s,mode=m,id=i,lang=l,gold=g,request=r) for s,m,i,l,g,r in plan],ensure_ascii=False,indent=2))
    if a.backend=='plan': return
    start=time.perf_counter(); model=RuJev(a.model,a.threads) if a.backend=='rujev' else Kev(a.port,a.timeout); load_ms=(time.perf_counter()-start)*1000
    rows=[]; groups=defaultdict(list)
    with (a.out/'decisions.jsonl').open('w') as f:
        for s,m,i,l,g,r in plan:
            row=dict(suite=s,mode=m,id=i,lang=l,gold=g); start=time.perf_counter()
            try:
                p=model.score(r); validate(r,p); ranked=sorted(p,key=lambda k:(-p[k],k)); row.update(prediction=ranked[0],confidence=p[ranked[0]],margin=p[ranked[0]]-p[ranked[1]],probabilities=p)
            except Exception as exc: row['error']=str(exc)
            row['ms']=(time.perf_counter()-start)*1000; rows.append(row); f.write(json.dumps(row,ensure_ascii=False)+'\n'); f.flush()
            for key in (f'{s}/{m}',f'{s}/{m}/lang/{l}',f'{s}/{m}/gold/{g}'): groups[key].append(row)
            if len(rows)%20==0: print(f'{len(rows)}/{len(plan)}',flush=True)
            if len(rows)==3 and all('error' in x for x in rows): break
    summary={'backend':a.backend,'model_load_ms':load_ms,'client_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'planned':len(plan),'processed':len(rows),'groups':{k:summarize(v) for k,v in groups.items()}}
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary['groups'],indent=2)); return int(len(rows)!=len(plan) or any('error' in r for r in rows))
if __name__=='__main__': raise SystemExit(main())
