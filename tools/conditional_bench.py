#!/usr/bin/env python3
"""Experiment orchestration and reporting only. All inference/scoring/calibration is Rust."""
import argparse, collections, csv, json, math, os, subprocess, statistics, sys, time, signal
from pathlib import Path
from research_bench import ROOT, DOMAINS, contrast_rows, intent_for, lang, pairkey, metrics, reference, weight_identity
from compile_intent import dump, read

# Independent from the 0.8 teacher. These are human-authored evaluation fixtures, NOT
# examples sent to a compiler, a vector model's instruction, or a training corpus.
# Each pair has opposite outcomes under two conditions, including both languages and directions.
CONDITIONS = {
    'product':'The commodity or product itself, irrespective of the economic operation, region or language.',
    'operation':'The economic operation performed, irrespective of commodity, region or language.',
    'industry':'The explicitly named economic sector or industry (not the individual product or location).',
    'industry_inferred':'The broad industry to which the described business belongs, allowing inference from the described activity; disregard specific products and location.',
    'region':'The geographical region, irrespective of the enterprise activity or product.',
    'function':'The organizational function, irrespective of region or enterprise name.',
    'asset':'The underlying commodity of the financial instrument, irrespective of delivery date and instrument type.',
    'contract':'The same financial contract: underlying commodity, instrument type and delivery month/year must all agree.',
    'group':'The explicitly named corporate group, irrespective of subsidiary or region.',
    'entity':'The same legal entity or subsidiary, not merely the same corporate group.',
    'unit':'The measurement unit, irrespective of commodity or time period.',
    'period':'The reported time period, irrespective of commodity or measurement unit.',
}
# tuple: left, right, condition for MATCH, condition for REJECT, slice
CAL = [
 ('Перевозка щебня','Хранение щебня','product','operation','explicit'),
 ('Copper refining','Zinc refining','operation','product','explicit'),
 ('Сборка локомотивов','Locomotive repair','product','operation','explicit'),
 ('Wholesale of tea','Оптовая торговля кофе','operation','product','explicit'),
 ('Лесная промышленность, фанера, Карелия','Лесная промышленность, бумага, Коми','industry','region','explicit'),
 ('Textile industry, linen, York','Food industry, cheese, York','region','industry','explicit'),
 ('EUR/USD futures March 2031','EUR/USD futures April 2031','asset','contract','explicit'),
 ('Служба аудита, Тула','Служба аудита, Омск','function','region','explicit'),
 ('Логистика, Пермь','Procurement, Perm','region','function','explicit'),
 ('Alfa Group, Alfa Shipping Ltd','Alfa Group, Alfa Retail Ltd','group','entity','explicit'),
 ('Выпуск муки, т, 2032','Выпуск муки, кг, 2032','period','unit','explicit'),
 ('Glass production, tonnes, 2030','Glass production, tonnes, 2031','unit','period','explicit'),
]
TEST = [
 ('Продажа природного газа','Производство природного газа','product','operation','explicit'),
 ('Изготовление цемента','Изготовление кирпича','operation','product','explicit'),
 ('Electricity sales','Electricity generation','product','operation','explicit'),
 ('Nickel mining','Copper mining','operation','product','explicit'),
 ('Сбыт сжиженного газа','LNG production','product','operation','explicit'),
 ('Производство стекла','Paper manufacturing','operation','product','explicit'),
 ('Crude oil sales','Добыча нефти','product','operation','explicit'),
 ('Repair of compressors','Ремонт турбин','operation','product','explicit'),
 ('Нефтехимия, полиэтилен, Татарстан','Нефтехимия, полипропилен, Башкирия','industry','region','explicit'),
 ('Metallurgy, steel, Ohio','Food industry, dairy, Ohio','region','industry','explicit'),
 ('Автомобилестроение, грузовики, Самара','Automotive industry, buses, Detroit','industry','region','explicit'),
 ('Pharmaceutical industry, tablets, Moscow','Машиностроение, станки, Москва','region','industry','explicit'),
 ('Производство легковых автомобилей, Калуга','Сборка грузовых автомобилей, Ульяновск','industry_inferred','region','implicit'),
 ('Manufacture of cement, Leeds','Manufacture of bricks, Bristol','industry_inferred','region','implicit'),
 ('Производство текстильной пряжи, Иваново','Weaving cotton fabric, Manchester','industry_inferred','region','implicit'),
 ('Manufacture of medical drugs, Boston','Производство вакцин, Санкт-Петербург','industry_inferred','region','implicit'),
 ('Добыча угля, Кемерово','Производство тортов, Кемерово','region','industry_inferred','implicit'),
 ('Manufacture of cars, Paris','Software development, Paris','region','industry_inferred','implicit'),
 ('Производство молочной продукции, Казань','Aircraft manufacturing, Kazan','region','industry_inferred','implicit'),
 ('Railway equipment production, Tver','Производство мебели, Тверь','region','industry_inferred','implicit'),
 ('Brent futures Dec 2028','Brent futures Dec 2029','asset','contract','explicit'),
 ('Фьючерс на медь июнь 2033','Copper option June 2033','asset','contract','explicit'),
 ('Департамент закупок, Москва','Департамент закупок, Казань','function','region','explicit'),
 ('IT support, Denver','Accounting, Denver','region','function','explicit'),
 ('Служба безопасности, Псков','Security department, Novgorod','function','region','explicit'),
 ('Legal department, Tomsk','Отдел снабжения, Томск','region','function','explicit'),
 ('Газпром добыча Томск','Газпром трансгаз Томск','group','entity','explicit'),
 ('Orion Group / Orion Steel LLC','Orion Group / Orion Rail LLC','group','entity','explicit'),
 ('Поставка газа, м³, 2034','Поставка газа, тыс. м³, 2034','period','unit','explicit'),
 ('Oil supply, barrels, 2034','Oil supply, barrels, 2035','unit','period','explicit'),
]
# Ambiguity tests are not forced negatives. Validation groups disjoint from test groups.
AMBIG = {
 'validation': [('Сырьё','Copper refining','operation'),('Склад','Warehouse, Ufa','region'),('Futures on wheat','Wheat futures June 2032','contract'),('Альфа','Alfa Group / Alfa Shipping Ltd','entity')],
 'test': [('Газ','Natural gas production','operation'),('Департамент логистики','Logistics department, Irkutsk','region'),('Brent futures','Brent futures June 2037','contract'),('Продажа','Продажа бензина','product'),('Промышленность','Petrochemical industry','industry'),('Production, 2038','Production, tonnes, 2038','unit')]
}

def build_suite(include_reference=False):
    out=[]
    def add(split,group,domain,condition,left,right,expected,*,switch_id=None,critical='',slice='explicit'):
        out.append(dict(id=f'{split}-{len(out):05d}',group=group,split=split,domain=domain,condition=condition,left=left,right=right,expected=expected,lang=lang(left,right),switch_id=switch_id,critical=critical,slice=slice))
    for split,items in [('validation',CAL),('test',TEST)]:
        for i,(a,b,yes,no,slice) in enumerate(items):
            group=f'v09-{split}-switch-{i}'
            for key,label in [(yes,'match'),(no,'reject')]:
                add(split,group,'switch',CONDITIONS[key],a,b,label,switch_id=group,slice=slice)
        for i,(a,b,key) in enumerate(AMBIG[split]):add(split,f'v09-{split}-review-{i}','ambiguity',CONDITIONS[key],a,b,'review',slice='missing')
    # Previously repeatedly evaluated legacy set, NOT a new sealed test.
    for domain in DOMAINS:
        cond=intent_for(domain)['match_description']
        for r in contrast_rows(domain):add('test',r['group'],domain,cond,r['left'],r['right'],r['expected'],critical=r['critical'],slice='legacy')
    if include_reference:
        cond=intent_for('economic')['match_description']
        for r in reference()['test']:add('test','ref-'+r['group'],'reference',cond,r['left'],r['right'],r['expected'],slice='reference')
    validate(out)
    return {'version':1,'conditions':CONDITIONS,'cases':out}

def validate(rows):
    seen_groups={}; seen_pairs={}; seen_ids=set(); switches=collections.defaultdict(list)
    for r in rows:
        assert r['id'] not in seen_ids;seen_ids.add(r['id'])
        for k,seen in [(r['group'],seen_groups),(pairkey(r),seen_pairs)]:
            if k in seen and seen[k]!=r['split']:raise ValueError('partition overlap: '+str(k))
            seen[k]=r['split']
        if r['switch_id']:switches[r['switch_id']].append(r)
    for rs in switches.values():
        assert len(rs)==2 and len({pairkey(r) for r in rs})==1 and {r['expected'] for r in rs}=={'match','reject'} and len({r['condition'] for r in rs})==2
    for split in ('validation','test'):assert {r['expected'] for r in rows if r['split']==split}=={'match','reject','review'}

def switch_metrics(rows):
    gs=collections.defaultdict(list)
    for r in rows:
        if r['switch_id']:gs[r['switch_id']].append(r)
    gaps=[];correct=0;rank=0;ties=0
    for rs in gs.values():
        if len(rs)!=2:continue
        a=next(r for r in rs if r['expected']=='match');b=next(r for r in rs if r['expected']=='reject')
        d=a['score']-b['score'];gaps.append(d);rank+=d>1e-7;ties+=abs(d)<=1e-7;correct+=a['predicted']=='match' and b['predicted']=='reject'
    return dict(switch_groups=len(gaps),switch_rank_correct=rank,switch_rank_accuracy=rank/len(gaps) if gaps else None,switch_decision_correct=correct,switch_decision_accuracy=correct/len(gaps) if gaps else None,switch_ties=ties,mean_signed_gap=statistics.mean(gaps) if gaps else None)

def quality(rows):
    return {**metrics(rows),**switch_metrics(rows)}

def csvout(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--cli',type=Path,required=True);p.add_argument('--reference',action='store_true');args=p.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    suite=build_suite(args.reference);dump(out/'suite.json',suite)
    approaches=os.getenv('CONDITIONAL_APPROACHES','fuzzy,model2vec,frida,qwen-plain,qwen-instruct,case-sentence,case-condition,qwen-reranker').split(',')
    allowed={'fuzzy','model2vec','frida','qwen-plain','qwen-instruct','case-sentence','case-condition','qwen-reranker'}
    if len(set(approaches))!=len(approaches) or not set(approaches)<=allowed:raise ValueError('invalid or duplicate approach selection')
    allq=[];allp=[];status=[];predictions=[];bad=False
    model_specs={'model2vec':('MODEL2VEC_DIR',['model.safetensors','tokenizer.json','config.json']), 'frida':('FRIDA_DIR',['model.onnx','tokenizer.json','matching-frida.json']), 'embedding':('QWEN_EMBED_DIR',['model.onnx','tokenizer.json','model.onnx_data']), 'reranker':('QWEN_RERANKER_DIR',['model.onnx','tokenizer.json'])}
    modelinfo={}
    for name,(envkey,files) in model_specs.items():
        if not os.getenv(envkey):continue
        path=Path(os.environ[envkey]);missing=[f for f in files if not (path/f).is_file() or not (path/f).stat().st_size]
        if missing:modelinfo[name]={'status':'BLOCKED','path':str(path),'missing':missing};continue
        ident,size,entries=weight_identity(path);modelinfo[name]={'status':'OK','path':str(path.resolve()),'sha256':ident,'bytes':size,'files':entries,'source':(path/'source.txt').read_text().strip() if (path/'source.txt').exists() else None}
    dump(out/'model-identities.json',modelinfo)
    for method in approaches:
        dest=out/method;dest.mkdir();env=os.environ.copy();env.pop('ENCODER',None);env.pop('MODEL_DIR',None)
        if method in ('model2vec','frida'):env['ENCODER']=method;env['MODEL_DIR']=env['MODEL2VEC_DIR' if method=='model2vec' else 'FRIDA_DIR']
        print(f'=== {method} ===',flush=True);start=time.monotonic()
        try:
            required=method if method in ('model2vec','frida') else 'reranker' if method=='qwen-reranker' else 'embedding' if method!='fuzzy' else None
            if required and modelinfo.get(required,{}).get('status')!='OK':
                bad=True;status.append(dict(approach=method,status='BLOCKED',error=f'model unavailable: {required}',seconds=0));continue
            cmd=['/usr/bin/time','-v','-o',str(dest/'resources.txt'),str(args.cli.resolve()),'conditional',str(out/'suite.json'),method,str(dest)]
            with (dest/'stderr.log').open('w') as err,(dest/'summary.json').open('w') as stdout:
                with subprocess.Popen(cmd,env=env,stdout=stdout,stderr=err,start_new_session=True) as proc:
                    deadline=time.monotonic()+int(os.getenv('CONDITIONAL_TIMEOUT','7200'))
                    try:
                        while True:
                            remaining=deadline-time.monotonic()
                            if remaining<=0:raise TimeoutError('conditional subprocess timed out')
                            try:rc=proc.wait(timeout=min(15,remaining));break
                            except subprocess.TimeoutExpired:print(f'  {method}: active {time.monotonic()-start:.0f}s',flush=True)
                    except BaseException:
                        try:os.killpg(proc.pid,signal.SIGKILL)
                        except ProcessLookupError:pass
                        proc.wait();raise
            if rc:raise RuntimeError(f'CLI exit {rc}')
            s=read(dest/'summary.json');cold=read(dest/'cold.json');warm=read(dest/'warm.json')
            if len(cold)!=len(warm) or any(a['id']!=b['id'] or a['predicted']!=b['predicted'] or abs(a['score']-b['score'])>1e-7 for a,b in zip(cold,warm)):raise ValueError('cold/warm parity mismatch')
            predictions.extend(dict(approach=method,**r) for r in cold)
            # Ranking of the existing labelled contrast panels; not a full-catalog retrieval claim.
            panels=collections.defaultdict(list)
            for r in cold:
                if r['slice']=='legacy':panels[(r['domain'],r['group'],r['left'],r['condition'])].append(r)
            rankings=[]
            for key,rs in panels.items():
                if not any(r['expected']=='match' for r in rs):continue
                ordered=sorted(rs,key=lambda r:(-r['score'],r['id']))
                positive=[i+1 for i,r in enumerate(ordered) if r['expected']=='match']
                rankings.append(dict(domain=key[0],group=key[1],size=len(rs),first_positive=min(positive),hits_at_1=int(min(positive)==1),reciprocal_rank=1/min(positive)))
            csvout(dest/'panel-ranking.csv',rankings)
            sets={'all':cold}
            for key in ('domain','lang','slice'):
                for value in sorted({r[key] for r in cold}):sets[f'{key}:{value}']=[r for r in cold if r[key]==value]
            for name,rows in sets.items():allq.append(dict(approach=method,slice=name,**quality(rows)))
            resources={}
            for line in (dest/'resources.txt').read_text().splitlines():
                if ':' in line:
                    k,v=line.strip().rsplit(':',1);resources[k.strip()]=v.strip()
            for phase in s['phases']:
                lat=sorted(phase['latency_ns']);c=phase['counters'];allp.append(dict(approach=method,phase=phase['phase'],wall_ns=phase['wall_ns'],p50_ns=statistics.median(lat),p95_ns=lat[math.ceil(len(lat)*.95)-1],model_load_ns=s['model_load_ns'],validation_ns=s['validation_ns'],native_inference_calls=c['native_inference_calls'],cache_hits=c['cache_hits'],cache_misses=c['cache_misses'],cross_cache_hits=c['cross_cache_hits'],cross_cache_misses=c['cross_cache_misses'],cache_payload_bytes=phase['cache_vector_bytes'],process_peak_rss_kb=resources.get('Maximum resident set size (kbytes)'),process_user_seconds=resources.get('User time (seconds)'),process_system_seconds=resources.get('System time (seconds)')))
            status.append(dict(approach=method,status='OK',seconds=time.monotonic()-start))
        except Exception as e:
            bad=True;status.append(dict(approach=method,status='FAIL',error=str(e),seconds=time.monotonic()-start));print(f'{method}: {e}',file=sys.stderr,flush=True)
        finally:
            csvout(out/'quality.csv',allq);csvout(out/'performance.csv',allp);csvout(out/'status.csv',status)
            with (out/'predictions.jsonl').open('w') as f:
                for r in predictions:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    # Research gate, not production qualification: existing reused test and small new diagnostic.
    gate=[]
    for method in approaches:
        rows=[r for r in allq if r['approach']==method];by={r['slice']:r for r in rows}
        q=by.get('all');legacy=by.get('slice:legacy');sw=by.get('domain:switch')
        criteria={} if not (q and legacy and sw) else {'switch_rank_ge_90':sw['switch_rank_accuracy']>=.9,'switch_decision_ge_70':sw['switch_decision_accuracy']>=.7,'legacy_reject_ge_90':legacy['hard_negative_recall']>=.9,'legacy_match_ge_70':legacy['recall']>=.7,'no_false_match_or_reject':q['false_match']==0 and q['false_reject']==0 and q['review_rejected']==0,'critical_all_rejected':all(r['predicted']=='reject' for r in predictions if r['approach']==method and r['critical']=='sales_vs_production') and any(r['approach']==method and r['critical']=='sales_vs_production' for r in predictions)}
        gate.append(dict(approach=method,status='PASS_DIAGNOSTIC' if criteria and all(criteria.values()) else 'NOT_QUALIFIED' if criteria else 'BLOCKED',criteria=criteria))
    dump(out/'qualification.json',gate)
    report=['# Conditional matching 0.9 — P0 experiment','', 'No synthetic supervision, no teacher API. Calibration uses separate fixed diagnostic groups; global thresholds are not production policy. Legacy 117 is reused; new diagnostics are not a sealed external holdout.','', '| Approach | switch ranking | switch decisions | legacy reject | legacy match |', '|---|---:|---:|---:|---:|']
    def pct(v):return '—' if v is None else f'{v:.1%}'
    for method in approaches:
        by={r['slice']:r for r in allq if r['approach']==method};sw=by.get('domain:switch',{});leg=by.get('slice:legacy',{});report.append(f"| {method} | {pct(sw.get('switch_rank_accuracy'))} | {pct(sw.get('switch_decision_accuracy'))} | {pct(leg.get('hard_negative_recall'))} | {pct(leg.get('recall'))} |")
    report+=['','## Status','']+[f"- {r['approach']}: {r['status']} {r.get('error','')}" for r in status]
    (out/'report.md').write_text('\n'.join(report)+'\n');return int(bad)

if __name__=='__main__':sys.exit(main())
