#!/usr/bin/env python3
"""One no-sample compile matrix, many local runtime configurations.
Compiler requests and test records are loaded in separate phases.
"""
import argparse
import contextlib
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
from compile_intent import (canonical, cache_key, compile_one, config, dump, preflight, read, validate_request)

FIXTURES=Path('fixtures/v07')
# name -> (extractor, encoder, open comparator)
BACKENDS={
    'rust':('','',''),
    'model2vec':('','model2vec',''),
    'frida':('','frida',''),
    'gliner':('gliner','',''),
    'gliclass':('gliclass','',''),
    'cascade':('cascade','',''),
    'cascade-open':('cascade','','gliclass'),
    'model2vec-cascade-open':('cascade','model2vec','gliclass'),
    'frida-cascade-open':('cascade','frida','gliclass'),
}
PAIR_BACKENDS={'rust','gliner','gliclass','cascade','cascade-open'}
METRICS=('total','correct','unsafe_matches','suggested_correct','unsafe_suggestions','false_rejects',
         'hard_negative_total','hard_negative_rejected','hard_negative_review','hard_negative_false_match','positive_total','positive_matched','review_expected','review_correct','review_rejected','top_k')

class Tee:
    def __init__(self,*streams):self.streams=streams
    def write(self,s):
        for f in self.streams:f.write(s);f.flush()
        return len(s)
    def flush(self):
        for f in self.streams:f.flush()

class Ledger:
    def __init__(self,out):self.out=out;self.rows=[]
    def add(self,**row):
        self.rows.append(row);dump(self.out/'summary.json',self.rows)
        tmp=self.out/'status.tsv.tmp'
        with tmp.open('w',encoding='utf-8') as f:
            f.write('experiment\tstatus\tseconds\tlog\tquality\thard_negative_rejected\thard_negative_total\tcritical_rejected\tcritical_total\tfalse_matches\tfalse_rejects\n')
            for r in self.rows:
                values=[r['experiment'],r['status'],f'{r.get("seconds",0):.2f}',r.get('log',''),r.get('quality_status',''),r.get('hard_negative_rejected',''),r.get('hard_negative_total',''),r.get('critical_rejected',''),r.get('critical_total',''),r.get('unsafe_suggestions',''),r.get('false_rejects','')]
                f.write('\t'.join(map(str,values))+'\n')
        tmp.replace(self.out/'status.tsv')
        print(f'  {row["status"]} {row["experiment"]} ({row.get("seconds",0):.1f}s)',flush=True)
        if 'error' in row:print('  '+row['error'],flush=True)

def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''):h.update(data)
    return h.hexdigest()

def get_models():
    v4=Path(os.getenv('V4_ROOT','/app2/dwh/semantic-matching-v4'))/'models/static'
    return {
        'model2vec':Path(os.getenv('MODEL2VEC_DIR',str(v4 if (v4/'model.safetensors').is_file() else Path('models/static')))),
        'frida':Path(os.getenv('FRIDA_DIR','models/frida-onnx')),
        'gliner':Path(os.getenv('GLINER_DIR','models/gliner')),
        'gliclass':Path(os.getenv('GLICLASS_DIR','models/gliclass')),
    }

REQUIRED={
    'model2vec':('model.safetensors','tokenizer.json','config.json'),
    'frida':('model.onnx','tokenizer.json','matching-frida.json'),
    'gliner':('model.safetensors','encoder_config/config.json','config.json','tokenizer.json'),
    'gliclass':('model.safetensors','config.json','tokenizer.json'),
}
FEATURES={'model2vec':'static-model','frida':'onnx','gliner':'gliner','gliclass':'gliclass'}

def backend_models(backend):
    sem,enc,cmp=BACKENDS[backend];needed=set()
    if sem=='cascade':needed.update(('gliner','gliclass'))
    elif sem:needed.add(sem)
    if enc:needed.add(enc)
    if cmp:needed.add(cmp)
    return needed

def backend_availability(backend,models,features):
    problems=[]
    for m in sorted(backend_models(backend)):
        if FEATURES[m] not in features:problems.append(f'Cargo feature {FEATURES[m]} unavailable')
        for file in REQUIRED[m]:
            p=models[m]/file
            if not p.is_file() or not p.stat().st_size:problems.append(f'missing {p}')
    return '; '.join(problems)

def model_identity(path):
    # Hash all local files once per run, including model config/tokenizer and actual weights.
    files=sorted(p for p in path.rglob('*') if p.is_file())
    return hashlib.sha256(canonical([(str(p.relative_to(path)),sha_file(p)) for p in files])).hexdigest()

def runtime_env(backend,models,identities,pair_only=False):
    env={k:v for k,v in os.environ.items() if not k.startswith('COMPILER_') and k not in {'LLM_MODEL','ENCODER','ENCODER_ID','MODEL_DIR','SEMANTIC_BACKEND','OPEN_COMPARATOR','INTENT_PAIR_ONLY'}}
    sem,enc,cmp=BACKENDS[backend]
    env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
               GLINER_DIR=str(models['gliner']),GLICLASS_DIR=str(models['gliclass']),SEMANTIC_BACKEND=sem,OPEN_COMPARATOR=cmp,
               INTENT_PAIR_ONLY='1' if pair_only else '0',OMP_NUM_THREADS=os.getenv('THREADS','4'),RAYON_NUM_THREADS=os.getenv('THREADS','4'))
    if enc:env.update(ENCODER=enc,MODEL_DIR=str(models[enc]),ENCODER_ID=f'{enc}:{identities[enc]}')
    return env

def reference_holdout(out):
    rows=[]
    for i,r in enumerate(read('fixtures/v4-relations-reference.json')):
        if r['split']!='test':continue
        if r['label'] not in {'EQUIVALENT','CONFLICT','LEFT_BROADER','LEFT_NARROWER','OVERLAP','UNCERTAIN'}:raise ValueError('unsupported reference relation')
        expected={'EQUIVALENT':'match','CONFLICT':'reject'}.get(r['label'],'review')
        key=f'reference-{i}'
        rec=lambda side:{'id':key+'-'+side,'fields':{'text':{'type':'text','value':r[side]}}}
        rows.append({'group':key,'left':rec('left'),'right':rec('right'),'expected':expected,'contrast':r['label'],'reference_lang':r.get('lang')})
    p=out/'reference-binary-holdout.json';dump(p,rows);return p

def pair_language(row):
    def side(record):
        text=' '.join(str(v.get('value','')) for v in record['fields'].values())
        ru=bool(re.search(r'[А-Яа-яЁё]',text));en=bool(re.search(r'[A-Za-z]',text))
        return 'mixed' if ru and en else 'ru' if ru else 'en' if en else 'other'
    l,r=side(row['left']),side(row['right'])
    if {l,r}=={'ru','en'}:return 'cross_language'
    if l==r:return l
    return 'mixed' if 'mixed' in (l,r) else 'other'

def enrich(report,holdout):
    expected={(e['left']['id'],e['right']['id']):e for e in read(holdout)}
    seen=set();by={};by_language={};by_reference_language={};by_critical={}
    for r in report['rows']:
        k=(r['result']['left']['id'],r['result']['right']['id']);src=expected[k]
        if k in seen or r['expected']!=src['expected']:raise ValueError('runtime report has duplicate pair or changed expected decision')
        seen.add(k);r['language']=pair_language(src);r['contrast']=src['contrast'];r['reference_lang']=src.get('reference_lang');r['critical']=src.get('critical')
        pred=r['intent_assessment']['suggested_decision'];gold=r['expected']
        for mapping,group in ((by,src['contrast']),(by_language,r['language']),(by_reference_language,src.get('reference_lang')),(by_critical,src.get('critical'))):
            if group is None:continue
            v=mapping.setdefault(group,{'total':0,'correct':0,'reject_expected':0,'rejected':0,'reviewed_negatives':0,'unsafe_match':0,'false_reject':0})
            v['total']+=1;v['correct']+=pred==gold
            v['reject_expected']+=gold=='reject';v['rejected']+=gold=='reject' and pred=='reject'
            v['reviewed_negatives']+=gold=='reject' and pred=='review';v['unsafe_match']+=gold!='match' and pred=='match';v['false_reject']+=gold=='match' and pred=='reject'
    if seen!=set(expected):raise ValueError('incomplete runtime report')
    report['by_contrast']=by;report['by_language']=by_language;report['by_critical']=by_critical
    if by_reference_language:report['by_reference_language']=by_reference_language
    critical=by_critical.get('sales_vs_production',{})
    report['critical_total']=critical.get('reject_expected',0)
    report['critical_rejected']=critical.get('rejected',0)
    report['critical_reviewed']=critical.get('reviewed_negatives',0)
    return report

def quality(report):
    if report['unsafe_matches'] or report['unsafe_suggestions']:return 'UNSAFE'
    if report['false_rejects'] or report['review_rejected']:return 'FALSE_REJECTS'
    if report['critical_rejected']!=report['critical_total']:return 'CRITICAL_MISSED'
    n=report['hard_negative_total'];p=report['positive_total']
    if (n and report['hard_negative_rejected']/n<float(os.getenv('MIN_HARD_NEGATIVE_RECALL','0.90'))) or (p and report['positive_matched']/p<float(os.getenv('MIN_POSITIVE_RECALL','0.70'))):return 'LOW_COVERAGE'
    if report['review_correct']!=report['review_expected']:return 'REVIEW_MISSED'
    return 'PASS'

def execute(cli,plan,holdout,run_dir,backend,models,identities,cli_hash,pair_only):
    run_dir.mkdir(parents=True,exist_ok=True)
    env=runtime_env(backend,models,identities,pair_only)
    key=hashlib.sha256(canonical({'plan':sha_file(plan),'holdout':sha_file(holdout),'cli':cli_hash,'backend':backend,'models':{m:identities[m] for m in sorted(backend_models(backend))},'threads':env['RAYON_NUM_THREADS'],'pair_only':pair_only,'report_contract':3})).hexdigest()
    meta_file=run_dir/'runtime-meta.json';report_file=run_dir/'report.json'
    if os.getenv('RESUME','0')=='1' and meta_file.is_file() and report_file.is_file():
        try:
            meta=read(meta_file)
            if meta['key']==key and meta['report_sha256']==sha_file(report_file):return read(report_file),True
        except (ValueError,OSError,KeyError):pass
    # Invalidate stale outputs before an attempted rerun; only complete JSON is committed.
    for p in (meta_file,report_file):
        if p.exists():p.unlink()
    tmp=run_dir/'report.tmp';log=run_dir/'runtime.log'
    start=time.monotonic();stop=threading.Event()
    def heartbeat():
        while not stop.wait(30):print(f'  runtime active: {time.monotonic()-start:.0f}s',flush=True)
    thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
    try:
        with tmp.open('w',encoding='utf-8') as f,log.open('w',encoding='utf-8') as err:
            proc=subprocess.run([str(cli),'benchmark-intent',str(plan),str(holdout)],stdout=f,stderr=err,env=env,timeout=int(os.getenv('INTENT_RUNTIME_TIMEOUT','3600')))
        if proc.returncode:raise RuntimeError(f'Rust runtime exit {proc.returncode}: '+log.read_text(errors='replace')[-1500:])
        report=enrich(read(tmp),holdout);dump(report_file,report)
        dump(meta_file,{'key':key,'report_sha256':sha_file(report_file),'backend':backend,'models':{m:identities[m] for m in sorted(backend_models(backend))},'seconds':time.monotonic()-start})
        return report,False
    finally:
        stop.set();thread.join()
        if tmp.exists():tmp.unlink()

def selection(var,default,allowed):
    values=os.getenv(var,default).split()
    if not values or len(set(values))!=len(values) or any(v not in allowed for v in values):raise ValueError(f'invalid {var}; allowed: {" ".join(allowed)}')
    return values

def run(out,cli='target/release/matching-test-cli'):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True);cli=Path(cli).resolve();ledger=Ledger(out)
    if not cli.is_file():raise FileNotFoundError(f'missing Rust CLI {cli}')
    manifest=read(FIXTURES/'manifest.json');domains=selection('INTENT_DOMAINS',' '.join(d['id'] for d in manifest),[d['id'] for d in manifest]);manifest=[d for d in manifest if d['id'] in domains]
    offline=os.getenv('COMPILE_OFFLINE','0')=='1';replay=os.getenv('REPLAY_ONLY','0')=='1'
    modes=selection('COMPILE_MODES','expert' if offline else 'blind domain_only intent expert',['blind','domain_only','intent','expert'])
    if offline and any(m!='expert' for m in modes):raise ValueError('COMPILE_OFFLINE=1 only supports expert; use REPLAY_ONLY=1 for cached LLM plans')
    if replay and os.getenv('FORCE_RECOMPILE','0')=='1':raise ValueError('REPLAY_ONLY and FORCE_RECOMPILE are incompatible')
    for var,default in [('MIN_HARD_NEGATIVE_RECALL','0.90'),('MIN_POSITIVE_RECALL','0.70')]:
        if not 0<=float(os.getenv(var,default))<=1:raise ValueError(f'{var} must be between 0 and 1')
    backends=selection('INTENT_BACKENDS',' '.join(BACKENDS),list(BACKENDS));features=set(os.getenv('INTENT_BUILD_FEATURES','static-model,onnx,gliner,gliclass').split(','))
    models=get_models();cache=Path(os.getenv('INTENT_CACHE_DIR','results/intent-cache')).resolve();cli_hash=sha_file(cli)
    dump(out/'configuration.json',{'domains':domains,'modes':modes,'backends':backends,'compiler_input':'three descriptions and physical field names only','cli_sha256':cli_hash,'features':sorted(features),'reference':os.getenv('INTENT_REFERENCE','1')=='1','quality_gate':{'backend':os.getenv('INTENT_QUALITY_BACKEND','cascade-open'),'strict':os.getenv('INTENT_STRICT_QUALITY','1')=='1','min_hard_negative_recall':float(os.getenv('MIN_HARD_NEGATIVE_RECALL','0.90')),'min_positive_recall':float(os.getenv('MIN_POSITIVE_RECALL','0.70')),'critical_recall':1.0},'model_paths':{k:str(v) for k,v in models.items()}})
    # Build the compilation task list using ONLY description files. No test rows loaded yet.
    tasks=[]
    for d in manifest:
        for mode in modes:
            source=FIXTURES/('blind.json' if mode=='blind' else d['domain'] if mode=='domain_only' else d['intent'])
            req=validate_request(read(source));expert=read(FIXTURES/d['expert']) if mode=='expert' else None
            tasks.append((d,mode,req,expert))
    cfg=None;config_error=None;network_ok=False;network_checked=False
    if any(m!='expert' for _,m,_,_ in tasks):
        try:cfg=config()
        except (ValueError,OSError) as e:config_error=str(e)
    shared={};failed_shared={};plans={}
    print('=== COMPILE: no examples, no data access ===',flush=True)
    for d,mode,req,expert in tasks:
        name=f'{d["id"]}/{mode}/compile';folder=out/'plans'/d['id']/mode;folder.mkdir(parents=True,exist_ok=True)
        log=folder/'compile.log';start=time.monotonic();print(f'== {name}',flush=True)
        key=hashlib.sha256(canonical({'intent':req,'expert':expert})).hexdigest()
        try:
            with log.open('w',encoding='utf-8') as f,contextlib.redirect_stdout(Tee(sys.stdout,f)):
                if expert is None and config_error:raise ValueError(config_error)
                if key in failed_shared:raise RuntimeError('identical compile request already failed: '+failed_shared[key])
                if key in shared:
                    src,meta=shared[key];dump(folder/'intent.json',req)
                    for file in ('proposal.json','plan.json'):shutil.copyfile(src/file,folder/file)
                    meta={'source':'same_run','original':meta,'compile_seconds':0,'shared_from':str(src.relative_to(out))};dump(folder/'compile-meta.json',meta)
                    print('  reused identical request within this run',flush=True)
                else:
                    if expert is None:
                        key_cache=cache_key(req,cfg);cached=(cache/key_cache/'entry.json').is_file() and os.getenv('FORCE_RECOMPILE','0')!='1'
                        if not cached and not replay and not network_checked:
                            network_checked=True
                            try:preflight();network_ok=True
                            except urllib.error.HTTPError as e:
                                if e.code in (404,405):print('  /models unsupported; will attempt completion endpoint',flush=True);network_ok=True
                                else:print(f'  compiler preflight failed: {e}',flush=True)
                            except (OSError,ValueError) as e:print(f'  compiler preflight failed: {e}',flush=True)
                    _,meta=compile_one(req,folder,cli,cache,expert=expert,allow_network=network_ok and not replay)
                    shared[key]=(folder,meta)
                plans[(d['id'],mode)]=folder/'plan.json'
            ledger.add(experiment=name,status='OK',seconds=time.monotonic()-start,log=str(log.relative_to(out)),compile_source=meta['source'])
        except Exception as e:
            failed_shared[key]=str(e)
            with log.open('a',encoding='utf-8') as f:f.write(f'ERROR: {type(e).__name__}: {e}\n')
            ledger.add(experiment=name,status='FAIL',seconds=time.monotonic()-start,log=str(log.relative_to(out)),error=str(e))
    # Only after all compile tasks terminate do we open test records.
    print('=== EXECUTE: frozen plans, local lightweight models ===',flush=True)
    unavailable={b:backend_availability(b,models,features) for b in backends}
    identities={}
    for m in sorted(set().union(*(backend_models(b) for b in backends if not unavailable[b]))):
        print(f'  fingerprinting local {m} model',flush=True)
        try:identities[m]=model_identity(models[m])
        except OSError as e:
            for b in backends:
                if m in backend_models(b):unavailable[b]=f'cannot fingerprint {m}: {e}'
    ref=reference_holdout(out) if os.getenv('INTENT_REFERENCE','1')=='1' and 'economic' in domains else None
    matrix=[]
    for d,mode,_,_ in tasks:
        for b in backends:matrix.append((d['id'],mode,b,FIXTURES/d['holdout'],False))
        if d['id']=='economic' and ref is not None:
            for b in backends:
                if b in PAIR_BACKENDS:matrix.append((d['id'],mode,b,ref,True))
    for domain,mode,b,holdout,pair_only in matrix:
        scope='reference' if pair_only else 'contrasts';name=f'{domain}/{mode}/{scope}/{b}';run_dir=out/'runtime'/domain/mode/scope/b
        run_dir.mkdir(parents=True,exist_ok=True);log=run_dir/'runtime.log';start=time.monotonic();print(f'== {name}',flush=True)
        plan=plans.get((domain,mode))
        if plan is None or unavailable[b]:
            reason='compile failed' if plan is None else unavailable[b];log.write_text(reason+'\n')
            ledger.add(experiment=name,status='BLOCKED',seconds=0,log=str(log.relative_to(out)),error=reason);continue
        try:
            report,cached=execute(cli,plan,holdout,run_dir,b,models,identities,cli_hash,pair_only)
            metrics={k:report[k] for k in METRICS};metrics.update({k:v for k,v in report['retrieval'].items() if k!='rows'})
            metrics.update({k:report[k] for k in ('critical_total','critical_rejected','critical_reviewed')})
            q=quality(report)
            # Diagnostic baselines need not pass quality thresholds. The target intent/cascade-open run does.
            gate=not pair_only and mode=='intent' and b==os.getenv('INTENT_QUALITY_BACKEND','cascade-open') and os.getenv('INTENT_STRICT_QUALITY','1')=='1'
            status='UNSAFE' if q=='UNSAFE' else 'QUALITY_FAIL' if gate and q!='PASS' else 'OK'
            ledger.add(experiment=name,status=status,quality_status=q,quality_gate=gate,seconds=time.monotonic()-start,log=str(log.relative_to(out)),cached=cached,**metrics)
            print(f'  suggested {metrics["suggested_correct"]}/{metrics["total"]}; hard negatives rejected {metrics["hard_negative_rejected"]}/{metrics["hard_negative_total"]}; reviewed {metrics["hard_negative_review"]}; critical {metrics["critical_rejected"]}/{metrics["critical_total"]}; false matches {metrics["unsafe_suggestions"]}; false rejects {metrics["false_rejects"]}; quality={q}',flush=True)
        except Exception as e:
            with log.open('a',encoding='utf-8') as f:f.write(f'ERROR: {type(e).__name__}: {e}\n')
            ledger.add(experiment=name,status='FAIL',seconds=time.monotonic()-start,log=str(log.relative_to(out)),error=str(e))
    print(f'Intent results: {out}',flush=True)
    return int(any(r['status']!='OK' for r in ledger.rows))

def requested_features():
    backends=selection('INTENT_BACKENDS',' '.join(BACKENDS),list(BACKENDS))
    return ','.join(sorted({FEATURES[m] for b in backends for m in backend_models(b)}))

def main():
    p=argparse.ArgumentParser();p.add_argument('out',nargs='?');p.add_argument('--print-features',action='store_true');p.add_argument('--cli',default='target/release/matching-test-cli');a=p.parse_args()
    if a.print_features:print(requested_features());return 0
    if not a.out:p.error('out is required')
    return run(a.out,a.cli)
if __name__=='__main__':raise SystemExit(main())
