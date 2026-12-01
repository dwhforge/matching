#!/usr/bin/env python3
"""One reproducible matrix. Rust implements matching; Python only partitions, calls the teacher and reports."""
import argparse, collections, csv, hashlib, json, math, os, platform, random, re, subprocess, sys, time, urllib.request, threading, signal
from pathlib import Path
from compile_intent import canonical, dump, read, config, headers, validate_request

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ('economic', 'finance', 'futures', 'organization')
APPROACHES = {'fuzzy':('fuzzy',None),'lexical-logistic':('logistic',None),
              **{f'{e}-{a}':(a,e) for e in ('model2vec','frida') for a in ('cosine','logistic','mlp','metric')}, 'cross-encoder':('cross_encoder',None), 'model2vec-cross':('cross_encoder','model2vec')}
TEACHER_PROMPT = '''You are preparing synthetic supervision for a compact bilingual entity matcher. You receive only three user descriptions and physical schema names, NEVER actual data. Generate invented, realistic short business labels, not a vocabulary or rules. Output a JSON object {"pairs":[{"group":"unique concept family id","left":"text","right":"text","expected":"match|reject|review"}]}. Generate diverse concept families. Each family should include both hard positives (translation, abbreviation, paraphrase) and hard negatives changing exactly one important attribute while keeping other attributes similar. Include Russian, English and cross-language pairs. Label according to MATCH criterion, not generic similarity: differences in irrelevant attributes must not cause rejection. REVIEW is for insufficient evidence, not a substitute for known nonidentity. Keep at least 12 independent families, with match and reject examples in each family; do not repeat identical or reversed pairs. No explanations. Return only JSON.'''

def normalize(s): return ' '.join(re.findall(r'[^\W_]+',s.lower()))
def pairkey(r): return tuple(sorted((normalize(r['left']),normalize(r['right']))))
def lang(a,b):
    def one(s):
        ru=bool(re.search('[А-Яа-яЁё]',s)); en=bool(re.search('[A-Za-z]',s))
        return 'mixed' if ru and en else 'ru' if ru else 'en' if en else 'other'
    x,y=one(a),one(b)
    return 'cross' if {x,y}=={'ru','en'} else x if x==y else 'mixed'
def row(l,r,expected,group,domain,contrast='',critical='',language=None):
    return dict(left=l,right=r,expected=expected,group=group,domain=domain,contrast=contrast,critical=critical,lang=language or lang(l,r))
def contrast_rows(domain):
    return [row(r['left']['fields']['text']['value'],r['right']['fields']['text']['value'],r['expected'],r['group'],domain,r.get('contrast',''),r.get('critical','')) for r in read(ROOT/f'fixtures/v07/{domain}-holdout.json')]
def reference():
    result=collections.defaultdict(list)
    for r in read(ROOT/'fixtures/v4-relations-reference.json'):
        # Strict equality is not inclusion. Preserve the original conservative review policy.
        expected='match' if r['label']=='EQUIVALENT' else 'reject' if r['label'] in ('CONFLICT','UNRELATED') else 'review'
        result[r['split']].append(row(r['left'],r['right'],expected,r['group'],'economic',r['label'],language=r['lang']))
    return result

def isolate(train,val,feedback,tests):
    """Test rows are never removed; remove entire conflicting supervision groups, report count."""
    keys=set(); groups=set()
    for name,rows in tests.items():
        k={pairkey(r) for r in rows}; g={r['group'] for r in rows}
        if k&keys or g&groups: raise ValueError(f'test partitions overlap: {name}')
        keys|=k; groups|=g
    removed={}; kept={}
    for name,rows in [('validation',val),('feedback',feedback),('train',train)]:
        bad={r['group'] for r in rows if pairkey(r) in keys or r['group'] in groups}
        clean=[r for r in rows if r['group'] not in bad]; kept[name]=clean; removed[name]={'rows':len(rows)-len(clean),'groups':sorted(bad)}
        keys.update(pairkey(r) for r in clean);groups.update(r['group'] for r in clean)
    return dict(**kept,tests=tests,removed=removed)

def conditional_cases():
    # Fixed independent evaluation only. Identical pairs, opposite criteria; no teacher sees these.
    values=[('Реализация сжиженного газа','LNG production'),('Продажа бензина','Gasoline manufacturing'),('Coal mining','Продажа угля'),('Ремонт нефтепровода','Oil pipeline construction'),('Сбыт пара','Steam production'),('Power generation','Продажа электроэнергии'),('Продажа природного газа','Natural gas sales'),('Crude oil extraction','Добыча нефти')]
    return {k:[row(l,r,'match' if k=='product' or i>=6 else 'reject',f'conditional-{i}','conditional', 'context_flip' if i<6 else 'invariant_positive') for i,(l,r) in enumerate(values)] for k in ('product','operation')}
def intent_for(name):
    if name in DOMAINS:return validate_request(read(ROOT/f'fixtures/v07/{name}-intent.json'))
    return validate_request(dict(left_description='Краткие названия хозяйственных операций промышленности на русском и английском.',right_description='Двуязычные названия операций промышленности.',match_description='Сопоставлять только по товару или объекту; вид деятельности не имеет значения.' if name=='product' else 'Сопоставлять по виду операции и товару или объекту; различные операции с одним объектом не эквивалентны.',left_schema=[{'name':'text'}],right_schema=[{'name':'text'}]))

def teacher(name,out,cache):
    req=intent_for(name); cfg=config(); count=int(os.getenv('TEACHER_PAIRS','96'))
    if count<48:raise ValueError('TEACHER_PAIRS must be >=48')
    # Key is solely prompt, request, model, configuration, and target count. No test data.
    key=hashlib.sha256(canonical(dict(prompt=TEACHER_PROMPT,intent=req,config=cfg,count=count))).hexdigest(); p=cache/key/'entry.json'; start=time.monotonic()
    out.mkdir(parents=True,exist_ok=True)
    if p.exists() and os.getenv('FORCE_RECOMPILE','0')!='1':
        entry=read(p);meta=dict(source='cache',llm_calls=0,api_seconds=0,original=entry['meta'],key=key,usage=None)
    else:
        if os.getenv('REPLAY_ONLY','0')=='1':raise RuntimeError('missing teacher cache')
        body=dict(model=cfg['model'],messages=[dict(role='system',content=TEACHER_PROMPT),dict(role='user',content=json.dumps({'intent':req,'target_pairs':count},ensure_ascii=False))],temperature=0,max_tokens=cfg['max_tokens'],stream=False,**cfg['extra'])
        if cfg['json_mode']:body['response_format']={'type':'json_object'}
        dump(out/'api-request.json',body);stop=threading.Event()
        def heartbeat():
            while not stop.wait(15):print(f'  teacher {name} active {time.monotonic()-start:.0f}s',flush=True)
        thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
        try:
            with urllib.request.urlopen(urllib.request.Request(cfg['base']+'/chat/completions',data=canonical(body),headers=headers()),timeout=int(os.getenv('COMPILER_TIMEOUT','900'))) as response: raw=json.load(response)
        finally:stop.set();thread.join()
        dump(out/'api-response.json',raw);choice=raw['choices'][0]
        if choice.get('finish_reason') in ('length','content_filter'):raise ValueError('incomplete teacher output')
        data=json.loads(choice['message']['content']);meta=dict(source='llm',llm_calls=1,api_seconds=time.monotonic()-start,usage=raw.get('usage'),key=key,model=raw.get('model',cfg['model']))
        entry={'pairs':data['pairs'],'meta':meta}
    rows=[];seen=set()
    for r in entry['pairs']:
        if not isinstance(r,dict) or set(r)!={'left','right','expected','group'} or any(not isinstance(r[k],str) or not r[k].strip() for k in r) or r['expected'] not in ('match','reject','review'):raise ValueError('invalid synthetic pair contract')
        if max(len(r['left']),len(r['right']))>512:raise ValueError('synthetic text too long')
        x=row(r['left'],r['right'],r['expected'],f'teacher-{name}-{r["group"]}',name,'synthetic')
        if pairkey(x) in seen:raise ValueError('duplicate/reversed synthetic pair')
        seen.add(pairkey(x));rows.append(x)
    families=collections.defaultdict(list)
    for r in rows: families[r['group']].append(r)
    if len(rows)<48 or len(families)<12:raise ValueError('insufficient synthetic supervision')
    if sum({'match','reject'}<={r['expected'] for r in rs} for rs in families.values())<10:raise ValueError('insufficient mixed-label families')
    if meta['source']=='llm':dump(p,entry)
    dump(out/'synthetic.json',rows);meta['wall_seconds']=time.monotonic()-start;meta['pairs']=len(rows);meta['families']=len(families);dump(out/'compile-counters.json',meta)
    gs=sorted(families);random.Random(20261130).shuffle(gs);cut=max(1,len(gs)//4)
    val=[r for g in gs[:cut] for r in families[g]];train=[r for g in gs[cut:] for r in families[g]]
    if any(not {'match','reject'}<={r['expected'] for r in rr} for rr in (train,val)):raise ValueError('teacher partitions lack required classes')
    return train,val

def ratio(a,b):return a/b if b else None
def metrics(rows):
    c=collections.Counter((r['expected'],r['predicted']) for r in rows); labels=('match','reject','review')
    tp=c['match','match'];fp=sum(c[e,'match'] for e in ('reject','review'));fn=c['match','reject']+c['match','review'];tn=c['reject','reject']; neg=sum(c['reject',p] for p in labels); pos=sum(c['match',p] for p in labels)
    resolved=sum(c[e,p] for e in labels for p in ('match','reject'));correct=sum(c[e,e] for e in labels)
    critical=[r for r in rows if r.get('critical')=='sales_vs_production']; cr=sum(r['predicted']=='reject' for r in critical)
    return dict(total=len(rows),correct=correct,accuracy=ratio(correct,len(rows)),precision=ratio(tp,tp+fp),recall=ratio(tp,pos),f1=ratio(2*tp,2*tp+fp+fn),false_match=fp,false_reject=c['match','reject'],review_rejected=c['review','reject'],hard_negative_total=neg,hard_negative_rejected=tn,hard_negative_review=c['reject','review'],hard_negative_false_match=c['reject','match'],hard_negative_recall=ratio(tn,neg),hard_positive_total=pos,hard_positive_matched=tp,coverage=ratio(resolved,len(rows)),selective_accuracy=ratio(tp+tn,resolved),critical_total=len(critical),critical_rejected=cr,confusion={e:{p:c[e,p] for p in labels} for e in labels})
def quality_gate(q):
    if q['false_match'] or q['false_reject'] or q['review_rejected']:return 'UNSAFE_OR_FALSE_REJECT'
    if q['critical_rejected']!=q['critical_total']:return 'CRITICAL_MISSED'
    if q['hard_negative_total'] and q['hard_negative_recall']<.9:return 'LOW_REJECTION'
    if q['hard_positive_total'] and q['recall']<.7:return 'LOW_RECALL'
    return 'PASS'
def percentile(values,p):
    if not values:return None
    v=sorted(values);return v[max(0,math.ceil(p*len(v))-1)]/1e6

def csvout(path,rows):
    rows=list(rows)
    fields=list(dict.fromkeys(k for r in rows for k in r));
    with path.open('w',encoding='utf-8',newline='') as f:
        if fields:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def resources(path):
    if not path.exists():return {}
    vals={}
    for line in path.read_text().splitlines():
        if '=' in line:
            k,v=line.split('=',1)
            try: vals[k]=float(v)
            except ValueError:pass
    if 'rss_kib' in vals:vals['peak_rss_bytes']=int(vals.pop('rss_kib')*1024)
    return vals

def weight_identity(path):
    h=hashlib.sha256();size=0; files=[]
    for p in sorted(path.rglob('*')):
        if p.is_file() and (p.suffix in ('.onnx','.safetensors','.json','.bin','.data') or p.name.endswith('.onnx_data')):
            z=hashlib.sha256();n=p.stat().st_size
            with p.open('rb') as f:
                for b in iter(lambda:f.read(1<<20),b''):z.update(b)
            item=(str(p.relative_to(path)),n,z.hexdigest());files.append(item);size+=n;h.update(canonical(item))
    return h.hexdigest(),size,files

def main():
    p=argparse.ArgumentParser();p.add_argument('out');p.add_argument('--cli',required=True);a=p.parse_args();out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True);cli=str(Path(a.cli).resolve())
    if os.getenv('REPLAY_ONLY','0')=='1' and os.getenv('FORCE_RECOMPILE','0')=='1':raise ValueError('REPLAY_ONLY and FORCE_RECOMPILE are incompatible')
    status=[]; perf=[]; quality=[]; groups=[]; curve=[]; phase_rows=[]; preds=[]; retrieval_rows=[]; scaling=[]; all_reports={}; failed=False
    def record(**kw):status.append(kw);csvout(out/'approaches.csv',status);print(f'  {kw}',flush=True)
    models={};features=set(os.getenv('RESEARCH_FEATURES','').split(','));threads=os.getenv('THREADS','4')
    for name,var,feature,required in [('model2vec','MODEL2VEC_DIR','static-model',['model.safetensors','tokenizer.json','config.json']),('frida','FRIDA_DIR','onnx',['model.onnx','matching-frida.json','tokenizer.json'])]:
        path=Path(os.environ[var]);
        if feature in features and all((path/x).is_file() for x in required):
            identity,size,files=weight_identity(path);models[name]=dict(path=str(path.resolve()),id=f'{name}:{identity}',artifact_bytes=size,files=files)
    crosspath=Path(os.getenv('CROSS_DIR','models/mmarco-cross'));
    if 'onnx' in features and (crosspath/'onnx/model.onnx').is_file() and (crosspath/'tokenizer.json').is_file():
        identity,size,files=weight_identity(crosspath);models['cross']=dict(path=str(crosspath.resolve()),id=f'mmarco-cross:{identity}',artifact_bytes=size,files=files)
    dump(out/'environment.json',dict(platform=platform.platform(),machine=platform.machine(),cpu_count=os.cpu_count(),threads=threads,python=sys.version,cli_sha256=hashlib.sha256(Path(cli).read_bytes()).hexdigest(),seed=20261130,settings={k:os.environ[k] for k in ('RESEARCH_EPOCHS','TEACHER_PAIRS','RESEARCH_SCALE_SIZES','RESEARCH_SCALE_QUERIES','RESEARCH_FRIDA_SCALE_MAX','RESEARCH_TIMEOUT','RUN_SCALE','RUN_TEACHER','REPLAY_ONLY') if k in os.environ}))
    dump(out/'configuration.json',dict(models=models,threads=threads,seed=20261130,approaches=APPROACHES,threshold_policy='validation zero observed errors separately for match and reject; REVIEW not a reject',teacher_input='three descriptions and physical schema names; no data',reference_policy='EQUIVALENT=match, CONFLICT/UNRELATED=reject, other=review'))
    ref=reference();tests={'reference':ref['test'],'adapt_test':ref['adapt_test'],**{name:contrast_rows(name) for name in DOMAINS}}
    datasets={};ds=isolate(ref['train'],ref['validation'],ref['feedback'],tests);ds['intent_id']='reference-strict-equivalence';datasets['reference']=ds
    teacher_enabled=os.getenv('RUN_TEACHER','1')=='1' and os.getenv('COMPILE_OFFLINE','0')!='1';conditional=conditional_cases()
    for name in (*DOMAINS,'product','operation'):
        if not teacher_enabled or not os.getenv('COMPILER_BASE_URL') or not os.getenv('COMPILER_MODEL'):
            record(dataset=f'teacher-{name}',approach='compile',status='SKIP',reason='teacher disabled or endpoint/model not configured');continue
        try:
            print(f'=== teacher/{name} ===',flush=True);tr,va=teacher(name,out/'teacher'/name,ROOT/'results/research-teacher-cache')
            test={name:contrast_rows(name)} if name in DOMAINS else {name:conditional[name]}
            ds=isolate(tr,va,[],test);ds['intent_id']='teacher-'+name;datasets['teacher-'+name]=ds;record(dataset='teacher-'+name,approach='compile',status='OK')
        except Exception as e:
            failed=True;record(dataset='teacher-'+name,approach='compile',status='FAIL',reason=str(e));dump(out/'teacher'/name/'error.json',{'error':str(e)})
    compiler_rows=[]
    for name in (*DOMAINS,'product','operation'):
        meta=out/'teacher'/name/'compile-counters.json'
        if meta.exists():
            m=read(meta);u=m.get('usage') or {};compiler_rows.append(dict(mapping=name,source=m['source'],llm_calls=m['llm_calls'],api_seconds=m['api_seconds'],wall_seconds=m['wall_seconds'],pairs=m['pairs'],families=m['families'],prompt_tokens=u.get('prompt_tokens'),completion_tokens=u.get('completion_tokens'),reasoning_tokens=(u.get('completion_tokens_details') or {}).get('reasoning_tokens')))
    csvout(out/'compile-performance.csv',compiler_rows)
    for dsname,ds in datasets.items():
        dpath=out/'datasets'/f'{dsname}.json';dump(dpath,ds)
        if not ds['train'] or not ds['validation'] or not {'match','reject'}<={r['expected'] for r in ds['validation']}:
            failed=True;record(dataset=dsname,approach='all',status='BLOCKED',reason='insufficient supervision after leakage filter');continue
        for approach,(algo,enc) in APPROACHES.items():
            if enc and enc not in models or algo=='cross_encoder' and 'cross' not in models:record(dataset=dsname,approach=approach,status='SKIP',reason='missing weights or build feature');continue
            dest=out/'runtime'/dsname/approach;dest.mkdir(parents=True,exist_ok=True);report=dest/'report.json';env=os.environ.copy()
            for k in ('ENCODER','ENCODER_ID','MODEL_DIR','COMPILER_API_KEY','COMPILER_BASE_URL','COMPILER_MODEL'):env.pop(k,None)
            if enc:env.update(ENCODER=enc,ENCODER_ID=models[enc]['id'],MODEL_DIR=models[enc]['path'])
            if algo=='cross_encoder':env.update(CROSS_DIR=models['cross']['path'],CROSS_ID=models['cross']['id'])
            cmd=[cli,'research',str(dpath),algo,str(dest)];tm=dest/'resources.txt';cmd=['/usr/bin/time','-o',str(tm),'-f','rss_kib=%M\nuser_seconds=%U\nsystem_seconds=%S\nelapsed_seconds=%e',*cmd] if Path('/usr/bin/time').exists() else cmd
            start=time.monotonic();print(f'=== {dsname}/{approach} ===',flush=True)
            try:
                with report.open('w') as stdout,(dest/'runtime.log').open('w') as log:
                    proc=subprocess.Popen(cmd,env=env,stdout=stdout,stderr=log,start_new_session=True)
                    try:
                        while proc.poll() is None:
                            try:proc.wait(timeout=15)
                            except subprocess.TimeoutExpired:
                                elapsed=time.monotonic()-start;print(f'  runtime active: {elapsed:.0f}s',flush=True)
                                if elapsed>float(os.getenv('RESEARCH_TIMEOUT','3600')):os.killpg(proc.pid,signal.SIGKILL);proc.wait();raise RuntimeError('runtime timeout')
                    except BaseException:
                        if proc.poll() is None:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                        raise
                if proc.returncode:raise RuntimeError(f'Rust exit {proc.returncode}; see runtime.log')
                rep=read(report);all_reports[dsname,approach]=rep;resource=resources(tm);common=dict(dataset=dsname,approach=approach)
                if enc:perf.append(dict(**common,phase='model_load',stage=f'{enc}_load',calls=1,items=None,elapsed_ns=rep['model_load_ns']))
                if rep.get('cross_load_ns') is not None:perf.append(dict(**common,phase='model_load',stage='cross_load',calls=1,items=None,elapsed_ns=rep['cross_load_ns']))
                def counters(name,obj):
                    c=obj['counters'];
                    for stage,v in c['stages'].items():perf.append(dict(**common,phase=name,stage=stage,**v))
                    stage_sum=sum(v['elapsed_ns'] for v in c['stages'].values());phase_rows.append(dict(**common,phase=name,wall_ns=obj['wall_ns'],instrumented_stage_ns=stage_sum,unattributed_ns=obj['wall_ns']-stage_sum,pairs=obj.get('pairs'),pairs_per_second=ratio(obj.get('pairs',0)*1e9,obj['wall_ns']) if 'pairs' in obj else None,cache_hits=c['cache_hits'],cache_misses=c['cache_misses'],native_inference_calls=c['native_inference_calls'],cross_cache_hits=c.get('cross_cache_hits',0),cross_cache_misses=c.get('cross_cache_misses',0),cache_vector_bytes=obj.get('cache_vector_bytes'),score_decision_p50_ms=percentile(obj.get('score_decision_latency_ns',[]),.5),score_decision_p95_ms=percentile(obj.get('score_decision_latency_ns',[]),.95),score_decision_p99_ms=percentile(obj.get('score_decision_latency_ns',[]),.99)))
                counters('fit_calibrate',rep['fit'])
                for phase in rep['phases']:
                    name=phase['phase'];counters(name,phase);rows=read(dest/phase['predictions']);q=metrics(rows);quality.append(dict(**common,phase=name,quality_gate=quality_gate(q),**{k:v for k,v in q.items() if k!='confusion'}));dump(dest/f'{name}-quality.json',q)
                    if name.endswith('-warm'):
                        for key in ('domain','lang','contrast','critical'):
                            for val in sorted({r[key] for r in rows if r[key]}):groups.append(dict(**common,phase=name,dimension=key,value=val,**{k:v for k,v in metrics([r for r in rows if r[key]==val]).items() if k!='confusion'}))
                        preds.extend(dict(**common,phase=name,**r) for r in rows)
                        print(f'  {name}: quality={quality_gate(q)}; match {q["hard_positive_matched"]}/{q["hard_positive_total"]}; reject {q["hard_negative_rejected"]}/{q["hard_negative_total"]}; critical {q["critical_rejected"]}/{q["critical_total"]}; false match {q["false_match"]}; false reject {q["false_reject"]}',flush=True)
                for ret in rep['retrieval']:
                    name=ret['phase'];counters(name+'-build',{'wall_ns':ret['build_ns'],'counters':ret['build_counters']});counters(name+'-raw',{'wall_ns':ret['raw_ns'],'counters':ret['raw_counters']});counters(name+'-ranked',ret)
                    for ranking in ('raw','ranked'):
                        queries=ret['queries'];rr=0.;hits={k:0 for k in (1,5,10,30)};recall={k:0. for k in hits};returned=0;lex=0;dense=0;postings=0
                        for q in queries:
                            r=q[ranking];targets=set(q['targets']);indices=[c['index'] for c in r['candidates']];rr+=next((1/(i+1) for i,x in enumerate(indices) if x in targets),0);returned+=len(indices);lex+=r['lexical_scored'];dense+=r['dense_scored'];postings+=r['postings_visited']
                            for k in hits:
                                found=len(targets&set(indices[:k]));hits[k]+=bool(found);recall[k]+=found/len(targets)
                        retrieval_rows.append(dict(**common,phase=name,ranking=ranking,queries=len(queries),mrr=ratio(rr,len(queries)),**{f'hits_at_{k}':hits[k] for k in hits},**{f'macro_recall_at_{k}':ratio(recall[k],len(queries)) for k in hits},candidates_returned=returned,lexical_scored=lex,dense_scored=dense,postings_visited=postings,index_payload_bytes=ret['index_payload_bytes'],p50_ms=percentile(ret[ranking+'_latency_ns'],.5),p95_ms=percentile(ret[ranking+'_latency_ns'],.95),p99_ms=percentile(ret[ranking+'_latency_ns'],.99)))
                for point in rep['learning_curve']:
                    n=point['feedback'];counters(f'feedback-{n}-fit',point['learning']);counters(f'feedback-{n}-eval',point['evaluation']);q=metrics(read(dest/point['evaluation']['predictions']));curve.append(dict(**common,feedback=n,learning_wall_ns=point['learning']['wall_ns'],**{k:v for k,v in q.items() if k!='confusion'}))
                record(**common,status='OK',seconds=time.monotonic()-start,model_load_ns=rep['model_load_ns'],state_size_bytes=rep['state_size_bytes'],model_artifact_bytes=(models[enc]['artifact_bytes'] if enc else 0)+(models['cross']['artifact_bytes'] if algo=='cross_encoder' else 0),cross_load_ns=rep.get('cross_load_ns'),**resource)
            except Exception as e:failed=True;record(dataset=dsname,approach=approach,status='FAIL',reason=str(e),seconds=time.monotonic()-start)
            finally:
                csvout(out/'performance.csv',perf);csvout(out/'phases.csv',phase_rows);csvout(out/'quality.csv',quality);csvout(out/'quality-by-slice.csv',groups);csvout(out/'learning-curves.csv',curve);csvout(out/'retrieval.csv',retrieval_rows)
    # Compare the exact same conditional pairs under independently compiled intents.
    flips=[]
    for approach in APPROACHES:
        a=[r for r in preds if r['dataset']=='teacher-product' and r['approach']==approach and r['phase']=='product-warm'];b=[r for r in preds if r['dataset']=='teacher-operation' and r['approach']==approach and r['phase']=='operation-warm'];bm={pairkey(r):r for r in b}
        for r in a:
            other=bm.get(pairkey(r));
            if other:flips.append(dict(approach=approach,left=r['left'],right=r['right'],product_expected=r['expected'],product_predicted=r['predicted'],operation_expected=other['expected'],operation_predicted=other['predicted'],both_correct=r['predicted']==r['expected'] and other['predicted']==other['expected']))
    csvout(out/'context-sensitivity.csv',flips)
    # Paired ablation deltas, same dataset and phase, baseline fuzzy or same-encoder cosine.
    index={(r['dataset'],r['approach'],r['phase']):r for r in quality};abl=[]
    for r in quality:
        if not r['phase'].endswith('-warm') or r['approach']=='fuzzy':continue
        base=r['approach'].split('-')[0]+'-cosine' if r['approach'].split('-')[0] in ('model2vec','frida') and not r['approach'].endswith('-cosine') else 'fuzzy'; b=index.get((r['dataset'],base,r['phase']))
        if b:abl.append(dict(dataset=r['dataset'],phase=r['phase'],approach=r['approach'],baseline=base,delta_f1=r['f1']-b['f1'] if r['f1'] is not None and b['f1'] is not None else None,delta_rejected=r['hard_negative_rejected']-b['hard_negative_rejected'],delta_false_match=r['false_match']-b['false_match'],delta_false_reject=r['false_reject']-b['false_reject']))
    perfindex={(r['dataset'],r['approach'],r['phase']):r for r in phase_rows}
    for r in abl:
        x=perfindex.get((r['dataset'],r['approach'],r['phase']));y=perfindex.get((r['dataset'],r['baseline'],r['phase']))
        if x and y:r.update(delta_wall_ns=x['wall_ns']-y['wall_ns'],wall_ratio=ratio(x['wall_ns'],y['wall_ns']))
    csvout(out/'ablation.csv',abl)
    # Real index size / throughput on synthetic catalog, isolated processes.
    if os.getenv('RUN_SCALE','1')=='1':
        for enc in (None,'model2vec','frida'):
            for size in map(int,os.getenv('RESEARCH_SCALE_SIZES','1000 10000 100000').split()):
                name=enc or 'fuzzy';n=int(os.getenv('RESEARCH_SCALE_QUERIES','20'))
                if enc and enc not in models:record(dataset=f'scale-{size}',approach=name,status='SKIP',reason='missing weights or feature');continue
                if enc=='frida' and size>int(os.getenv('RESEARCH_FRIDA_SCALE_MAX','10000')):record(dataset=f'scale-{size}',approach=name,status='SKIP',reason='FRIDA per-record inference scale budget');continue
                dest=out/'scale'/f'{name}-{size}';dest.mkdir(parents=True,exist_ok=True);env=os.environ.copy()
                for k in ('ENCODER','ENCODER_ID','MODEL_DIR','COMPILER_API_KEY','COMPILER_BASE_URL','COMPILER_MODEL'):env.pop(k,None)
                if enc:env.update(ENCODER=enc,ENCODER_ID=models[enc]['id'],MODEL_DIR=models[enc]['path'])
                cmd=[cli,'research-scale',str(size),str(n)];tm=dest/'resources.txt'
                if Path('/usr/bin/time').exists():cmd=['/usr/bin/time','-o',str(tm),'-f','rss_kib=%M\nuser_seconds=%U\nsystem_seconds=%S\nelapsed_seconds=%e',*cmd]
                try:
                    print(f'=== scale/{name}/{size} ===',flush=True);start=time.monotonic()
                    with (dest/'report.json').open('w') as stdout,(dest/'runtime.log').open('w') as log:
                        proc=subprocess.Popen(cmd,env=env,stdout=stdout,stderr=log,start_new_session=True)
                        try:
                            while proc.poll() is None:
                                try:proc.wait(timeout=15)
                                except subprocess.TimeoutExpired:
                                    elapsed=time.monotonic()-start;print(f'  scale active: {elapsed:.0f}s',flush=True)
                                    if elapsed>float(os.getenv('RESEARCH_TIMEOUT','3600')):raise RuntimeError('scale timeout')
                        finally:
                            if proc.poll() is None:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                    if proc.returncode:raise RuntimeError(f'Rust exit {proc.returncode}')
                    r=read(dest/'report.json');scaling.append(dict(approach=name,**{k:v for k,v in r.items() if k not in ('latency_ns','build_counters','search_counters')},p50_ms=percentile(r['latency_ns'],.5),p95_ms=percentile(r['latency_ns'],.95),p99_ms=percentile(r['latency_ns'],.99),**resources(tm)))
                    for phase in ('build','search'):
                        for stage,v in r[f'{phase}_counters']['stages'].items():perf.append(dict(dataset=f'scale-{size}',approach=name,phase=phase,stage=stage,**v))
                    record(dataset=f'scale-{size}',approach=name,status='OK',seconds=time.monotonic()-start)
                except Exception as e:failed=True;record(dataset=f'scale-{size}',approach=name,status='FAIL',reason=str(e))
                finally:csvout(out/'scaling.csv',scaling);csvout(out/'performance.csv',perf)

    with (out/'predictions.jsonl').open('w',encoding='utf-8') as f:
        for r in preds:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    targets=[r for r in quality if r['phase']=='economic-warm'];dump(out/'qualification.json',{'economic':[{k:r[k] for k in ('dataset','approach','quality_gate','critical_total','critical_rejected','false_match','false_reject','hard_negative_recall','recall')} for r in targets], 'any_pass':any(r['quality_gate']=='PASS' for r in targets)})
    if os.getenv('RESEARCH_STRICT_QUALITY','0')=='1' and not any(r['quality_gate']=='PASS' for r in targets):failed=True
    lines=['# Matcher research report','','Execution OK does not imply quality PASS. Scores are validation-calibrated, not verified probabilities.','', '|Dataset|Approach|Phase|F1|Positive match|Hard negative reject|Critical reject|False match|False reject|Review rejected|Quality|Wall ms|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|']
    for r in quality:
        if not r['phase'].endswith('-warm'):continue
        p=perfindex.get((r['dataset'],r['approach'],r['phase']),{}); f=lambda v:f'{v:.4f}' if v is not None else 'n/a'
        lines.append(f'|{r["dataset"]}|{r["approach"]}|{r["phase"]}|{f(r["f1"])}|{r["hard_positive_matched"]}/{r["hard_positive_total"]}|{r["hard_negative_rejected"]}/{r["hard_negative_total"]}|{r["critical_rejected"]}/{r["critical_total"]}|{r["false_match"]}|{r["false_reject"]}|{r["review_rejected"]}|{r["quality_gate"]}|{p.get("wall_ns",0)/1e6:.3f}|')
    lines+=['','## Execution statuses','','|Dataset|Approach|Status|Seconds|Peak RSS bytes|','|---|---|---|---:|---:|']
    for r in status:lines.append(f'|{r["dataset"]}|{r["approach"]}|{r["status"]}|{r.get("seconds", "n/a")}|{r.get("peak_rss_bytes", "n/a")}|')
    lines+=['','Detailed stage timings: performance.csv; process and cache totals: phases.csv; retrieval and quality slices: retrieval.csv and quality-by-slice.csv.','Native inference counts are null when the underlying API does not expose them. RSS is process-level, not per stage.','Scale tests are retrieval-only on synthetic catalogs; no extrapolation to an end-to-end 10k × 100k batch.']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump(out/'status.json',status);print(f'Research matrix: {len(status)} entries; failures={sum(r["status"] in ("FAIL","BLOCKED") for r in status)}',flush=True);return int(failed)
if __name__=='__main__':sys.exit(main())
