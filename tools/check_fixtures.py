#!/usr/bin/env python3
"""Static fixture integrity, no model or Rust execution; not a runtime test."""
import pathlib,json,tomllib,re,collections
root=pathlib.Path(__file__).resolve().parents[1]
files=list((root/'fixtures').rglob('*.json')); tomls=list(root.rglob('Cargo.toml'))
for p in files:json.loads(p.read_text())
for p in tomls:tomllib.loads(p.read_text())
def load(p):return json.loads((root/p).read_text())
def overlap(a,b):return a['group']==b['group'] or (a['left']['fields']==b['left']['fields'] and a['right']['fields']==b['right']['fields']) or (a['left']['fields']==b['right']['fields'] and a['right']['fields']==b['left']['fields'])
workflows={}
for p in (root/'fixtures/v03').glob('*.json'):
 m=json.loads(p.read_text())
 if not isinstance(m,dict) or 'stages' not in m:continue
 h=load(m['holdout']);seen=[]
 assert bool(m.get('context')) != bool(m.get('context_request'));context=load(m.get('context') or m['context_request'])
 if m.get('context_request'):
  for side in ('left','right'):
   assert not any(s['fields']==e[side]['fields'] for s in context[side+'_samples'] for e in h),p
 for s in m['stages']:
  f=load(s['feedback']);seen+=f;v=load(s['validation']) if s['validation'] else [];load(s['config'])
  assert not any(overlap(x,y) for x in f+v for y in h),p
  assert not any(overlap(x,y) for x in seen for y in v),p
 workflows[p.name]={'feedback':len(seen),'holdout':len(h),'stages':len(m['stages'])}
# Reference decision interpreter for explicit context fixtures only.
def tokens(s):return re.findall(r'[^\W_]+',s.lower(),flags=re.UNICODE)
def parse(ctx,rec,side):
 vals=collections.defaultdict(set);unknown=[]
 for field,value in rec['fields'].items():
  dims=[d for d in ctx['semantic']['dimensions'] if any(b['dimension']==d['id'] and field in b[side] for b in ctx['bindings'])]
  if not dims or value['type']=='null':continue
  if dims[0].get('kind')=='exact':
   from decimal import Decimal
   t=value['type'];v=value['value'];key=('number',Decimal(str(v))) if t in ('integer','decimal') else (t,v)
   vals[dims[0]['id']].add(key);continue
  ts=tokens(str(value['value']));terms=[]
  for d in dims:
   for c in d.get('concepts',[]):
    terms.extend((tokens(a),d['id'],c['id']) for a in [c['id']]+c.get('aliases',[]))
  terms.sort(key=lambda x:(-len(x[0]),x[0],x[1],x[2]));stops=set(sum((tokens(s) for s in ctx['semantic'].get('stop_words',[])),[]))
  i=0
  while i<len(ts):
   m=next((a for a in terms if a[0] and ts[i:i+len(a[0])]==a[0]),None)
   if m:vals[m[1]].add(m[2]);i+=len(m[0]);continue
   if ts[i] not in stops and any(d['policy']!='ignore' for d in dims):unknown.append(ts[i])
   i+=1
 return vals,unknown
def decide(ctx,e):
 a,u=parse(ctx,e['left'],'left');b,w=parse(ctx,e['right'],'right');uncertain=bool(u or w);conflict=False;blocked=False;seen=False
 for d in ctx['semantic']['dimensions']:
  if d['policy']=='ignore':continue
  x,y=a[d['id']],b[d['id']];seen|=bool(x or y)
  if not x or not y:uncertain|=bool(d.get('required') or x or y);continue
  if x==y:continue
  if d.get('kind','semantic')=='semantic' and not d.get('concepts'):uncertain=True;continue
  if x.isdisjoint(y):conflict=True
  elif x<y and d['policy']=='left_subset':pass
  else:blocked=True
 return 'review' if uncertain or not seen else 'reject' if conflict else 'review' if blocked else 'match'
counts={}
for path in ['fixtures/context-suite.json','fixtures/v03/structured-suite.json']:
 rows=[(e,decide(s['context'],e)) for s in load(path) for e in s['checks']];bad=[(e['group'],r,e['expected']) for e,r in rows if r!=e['expected']]
 assert not bad,(path,bad);counts[path]={'correct':len(rows),'total':len(rows)}
print(json.dumps({'kind':'static_reference_only','json_files':len(files),'cargo_manifests':len(tomls),'manifest_leakage_checks':workflows,'explicit_context_reference':counts},ensure_ascii=False,indent=2))
