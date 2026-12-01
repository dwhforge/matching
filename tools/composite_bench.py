#!/usr/bin/env python3
"""Independent field-aware test suite; Python only builds fixtures and reports Rust outputs."""
import argparse, collections, json, math, os, signal, statistics, subprocess, sys, time
from pathlib import Path
from conditional_bench import csvout
from compile_intent import dump, read
from research_bench import weight_identity


def build_suite():
    aliases, plans, cases, facts, feedback = [], [], [], [], []
    # Illustrative host reference tables; not an authoritative comprehensive regional catalog.
    for ident, names, codes, local in [
        ('RU-YAN',['ЯНАО','Ямало-Ненецкий автономный округ','Yamalo-Nenets Autonomous Okrug'],['89'],['001']),
        ('RU-KHM',['ХМАО','Ханты-Мансийский автономный округ','Khanty-Mansi Autonomous Okrug'],['86'],['002']),
        ('RU-MOW',['Москва','Moscow'],['77'],['003']),
        ('RU-TOM',['Томская область','Tomsk Oblast'],['70'],['004']),
        ('RU-KGD',['Калининградская область','Kaliningrad Oblast'],['39'],['005']),
    ]:
        for ns, values in [('region_name',names),('vehicle_region',codes),('internal_region',local)]:
            aliases.extend(dict(namespace=ns,alias=v,id=ident) for v in values)
    # Deliberate collision in the mock host catalog, and identical code in two systems.
    aliases += [dict(namespace='region_name',alias='Север',id=x) for x in ('RU-YAN','RU-KHM')]
    aliases += [dict(namespace='internal_region',alias='89',id='RU-MOW')]
    def rec(id,**fields):
        return dict(id=id,fields={k:dict(type='null') if v is None else dict(type='text',value=v) for k,v in fields.items()})
    def canonical(left='region',right='region_code',ln='region_name',rn='vehicle_region'):
        return dict(kind='canonical',left=left,right=right,left_namespace=ln,right_namespace=rn)
    def exact(left,right):return dict(kind='exact',left=left,right=right)
    def relation(scope,fields,left,right,condition,exclusive=True):
        return dict(kind='relation',scope=scope,key=fields,left=left,right=right,condition=condition,exclusive=exclusive)
    def text(field):return dict(kind='text',field=field)
    def region_key():return dict(kind='canonical',field='region',namespace='region_name')
    def plan(id,condition,*predicates):plans.append(dict(id=id,flat_condition=condition,predicates=list(predicates)))
    eq='Whether the names identify the same legal company, allowing translation and abbreviation but not distinct subsidiaries.'
    parent='Does the division in the query belong to the specific legal company in the document, not merely share a name or corporate group?'
    category='Is the activity in the query a kind of the industry category in the document? Directed child-to-parent relation.'
    plan('region','Same administrative region, interpreting codes in their respective systems.',canonical())
    plan('namespace','Same administrative region, interpreting the left vehicle code and right internal code.',canonical(ln='vehicle_region',rn='internal_region'))
    plan('name-region','Same legal company AND same administrative region.',canonical(),dict(kind='semantic',left='company_name',right='legal_name',condition=eq))
    plan('exact-region','Same registration identifier AND same region.',canonical(),exact('registration','registration_id'))
    plan('parent-regional',parent+' The regions must also match.',canonical(),relation('parent-regional-v1',[text('department_name'),region_key()],'department_name','legal_name',parent))
    plan('parent-global',parent,relation('parent-global-v1',[text('department_name')],'department_name','legal_name',parent))
    plan('industry',category,relation('activity-industry-v1',[text('activity')],'activity','industry',category,False))
    def row(plan,group,slice,left,right,expected,split='test',truth=None):
        return dict(id=f'c-{len(cases):04d}',plan=plan,group=group,slice=slice,left=left,right=right,expected=expected,split=split,relation_truth=truth)
    def add(*args,**kw):cases.append(row(*args,**kw))
    def lr(a,b):return rec('l',region=a),rec('r',region_code=b)
    for i,(a,b,e,p) in enumerate([
        ('ЯНАО','89','match','region'),('Yamalo-Nenets Autonomous Okrug','89','match','region'),('ХМАО','89','reject','region'),('Moscow','77','match','region'),('Tomsk Oblast','39','reject','region'),('Калининградская область','39','match','region'),('Север','89','review','region'),('несуществующий','999','review','region'),(None,'89','review','region'),('ЯНАО',None,'review','region'),('89','001','match','namespace'),('89','89','reject','namespace'),('86','002','match','namespace'),('77','003','match','namespace'),('089','001','review','namespace'),('999','999','review','namespace'),('89','01','review','namespace')]):
        add(p,f'region-{i}','code_normalization',*lr(a,b),e)
    def company(a,b,region='ЯНАО',code='89'):
        return rec('source',company_name=a,region=region),rec('target',legal_name=b,region_code=code)
    # Fictional entities, separate calibration families; region is held equal during calibration.
    for i,(a,b,e) in enumerate([
        ('АО Альтаир Логистика','Altair Logistics JSC','match'),('North Birch Rail LLC','North Birch Railway LLC','match'),('ООО Кедр Сервис','Кедр Сервис ООО','match'),('Silver Lake Mining Ltd','Silver Lake Mining Limited','match'),('АО Вектор Снабжение','АО Вектор Строй','reject'),('Polar Willow Transport','Polar Willow Bank','reject'),('ООО Заря Электро','Zarya Oil LLC','reject'),('Delta Glass Ltd','Delta Timber Ltd','reject'),('Альтаир','Altair Logistics JSC','review'),('Silver Lake','Silver Lake Mining Limited','review'),('ООО Вектор','АО Вектор Строй','review'),('Polar Willow','Polar Willow Bank','review')]):
        add('name-region',f'cal-name-{i}','name_region',*company(a,b,'Москва','77'),e,split='validation')
    for i,(a,b,r,c,e,slice) in enumerate([
        ('ООО Орион Газ','Orion Gas LLC','ЯНАО','89','match','name_region'),('Orion Gas LLC','ООО Орион Газ','ЯНАО','89','match','name_region'),('ООО Орион Газ','ООО Орион Нефть','ЯНАО','89','reject','name_region'),('АО Северная Энергия','АО Северная Энергия','ЯНАО','86','reject','hard_conflict'),('АО Северная Энергия','Northern Energy JSC','ХМАО','86','match','name_region'),('Boreal Power JSC','Boreal Power JSC','Москва','70','reject','hard_conflict'),('Boreal Power JSC','Boreal Power JSC','Moscow','77','match','name_region'),('ООО Восток Транспорт','Vostok Transport LLC',None,'89','review','missing_evidence'),('ООО Восток Транспорт','Vostok Transport LLC','Север','89','review','missing_evidence'),(None,'Vostok Transport LLC','ЯНАО','89','review','missing_evidence'),('Red Pine Steel Ltd','Red Pine Rail Ltd','Tomsk Oblast','70','reject','name_region'),('Red Pine Steel Ltd','Red Pine Steel Limited','Tomsk Oblast','70','match','name_region'),('Орион','Orion Gas LLC','ЯНАО','89','review','name_region'),('Boreal','Boreal Power JSC','Москва','77','review','name_region'),('ООО Восток Транспорт','ООО Восток Транспорт','ХМАО','89','reject','hard_conflict')]):
        add('name-region',f'name-{i}',slice,*company(a,b,r,c),e)
    for i,(a,b,r,c,e) in enumerate([('00123','00123','ЯНАО','89','match'),('00123','123','ЯНАО','89','reject'),('00123','00123','ЯНАО','86','reject'),(None,'00123','ЯНАО','89','review'),('00123','00123',None,'89','review')]):
        add('exact-region',f'exact-{i}','exact_and_region',rec('l',registration=a,region=r),rec('r',registration_id=b,region_code=c),e)
    def dep(name,region):return rec('division-'+name,department_name=name,region=region)
    def corp(id,name,code):return rec(id,legal_name=name,region_code=code)
    a=corp('corp-y','ООО Полярный газ','89');b=corp('corp-k','ООО Таёжный газ','86');other=corp('corp-y2','ООО Арктик Сервис','89');duplicate=corp('corp-y3','ООО Полярный газ','89')
    def fact(p,l,r,d='match'):return dict(plan=p,left=l,right=r,decision=d)
    facts.extend([fact('parent-regional',dep('Северное управление','ЯНАО'),a),fact('parent-regional',dep('Северное управление','ХМАО'),b),fact('parent-global',dep('Единый расчётный центр',None),corp('corp-central','АО Общий центр','77'))])
    for i,(l,r,e,sl,truth) in enumerate([
        (dep('Северное управление','ЯНАО'),a,'match','known_parent',None),(dep('Северное управление','ХМАО'),b,'match','known_parent',None),
        (dep('Северное управление','Yamalo-Nenets Autonomous Okrug'),a,'match','known_parent',None),(dep('Северное управление','ЯНАО'),b,'reject','hard_conflict',None),
        (dep('Северное управление','ЯНАО'),other,'reject','known_parent',None),(dep('Северное управление','ЯНАО'),duplicate,'reject','known_parent',None),
        (dep('Северное управление','ХМАО'),a,'reject','hard_conflict',None),(dep('Северное управление',None),a,'review','missing_evidence',None),
        (dep('Северное управление','Север'),a,'review','missing_evidence',None),(dep('Управление № 12','ЯНАО'),a,'review','unknown_parent','match'),
        (dep('Управление № 12','ЯНАО'),other,'review','unknown_parent','reject'),(dep('Управление № 12','ЯНАО'),b,'reject','hard_conflict',None),
        (dep('Полярный газ — отдел снабжения','ЯНАО'),a,'review','unknown_parent','match'),(dep('Полярный газ — отдел снабжения','ЯНАО'),other,'review','unknown_parent','reject'),
        (dep('Arctic Service procurement division','ЯНАО'),other,'review','unknown_parent','match'),(dep('Arctic Service procurement division','ЯНАО'),a,'review','unknown_parent','reject')]):
        add('parent-regional',f'parent-{i}',sl,l,r,e,truth=truth)
    for i,(l,r,e) in enumerate([(dep('Единый расчётный центр',None),corp('corp-central','АО Общий центр','77'),'match'),(dep('Единый расчётный центр','ХМАО'),corp('corp-central','АО Общий центр','77'),'match'),(dep('Единый расчётный центр',None),a,'reject'),(dep('Центр № 9',None),a,'review')]):
        add('parent-global',f'global-{i}','single_field_parent',l,r,e)
    # Nonexclusive taxonomy: known parent does not disprove another, unknown reverse is not asserted.
    def activity(t):return rec('act-'+t,activity=t)
    def industry(id,t):return rec(id,industry=t)
    poly=activity('Производство полиэтилена');petro=industry('cat-petro','Нефтехимия');chem=industry('cat-chem','Chemical industry');rail=industry('cat-rail','Rail transport')
    facts.extend([fact('industry',poly,petro),fact('industry',poly,chem),fact('industry',poly,rail,'reject')])
    for i,(l,r,e,sl,truth) in enumerate([(poly,petro,'match','known_hierarchy',None),(poly,chem,'match','known_hierarchy',None),(poly,rail,'reject','known_hierarchy',None),(poly,industry('cat-manufacturing','Manufacturing'),'review','known_hierarchy',None),(activity('Нефтехимия'),industry('act-'+poly['fields']['activity']['value'],'Производство полиэтилена'),'review','directionality','reject'),(activity('Manufacture of electric motors'),industry('cat-mach','Машиностроение'),'review','unknown_hierarchy','match'),(activity('Manufacture of electric motors'),rail,'review','unknown_hierarchy','reject'),(activity('Производство вакцин'),industry('cat-pharma','Pharmaceutical industry'),'review','unknown_hierarchy','match'),(activity('Производство вакцин'),petro,'review','unknown_hierarchy','reject')]):
        add('industry',f'hier-{i}',sl,l,r,e,truth=truth)
    # Complete small candidate panels, not top-k samples. Known fact resolves identical company names by ID.
    panels=[]
    for name,source,expected,target in [('known-owner',dep('Северное управление','ЯНАО'),'match','corp-y'),('unknown-owner',dep('Управление № 12','ЯНАО'),'review',None)]:
        selected=[x for x in cases if x['plan']=='parent-regional' and x['left']==source]
        panels.append(dict(id=name,cases=[x['id'] for x in selected],expected=expected,target=target))
    # Two different companies, indistinguishable textual names and same region. No arbitrary winner.
    ids=[]
    for target in [corp('duplicate-a','Twin Energy LLC','89'),corp('duplicate-b','Twin Energy LLC','89')]:
        l=rec('dup-source',company_name='Twin Energy LLC',region='ЯНАО')
        add('name-region','duplicate-name','ambiguous_candidates',l,target,'review');ids.append(cases[-1]['id'])
    panels.append(dict(id='duplicate-company',cases=ids,expected='review',target=None))
    # Feedback is explicit; predictions before and after persistence are reported separately.
    f=dep('Управление № 41','ЯНАО');g=dep('Управление № 41','ХМАО')
    tests=[(dep('Управление № 41','Yamalo-Nenets Autonomous Okrug'),a,'match','feedback_alias'),(f,other,'reject','feedback_exclusivity'),(g,b,'review','feedback_isolation'),(dep('Управление № 41',None),a,'review','feedback_missing')]
    feedback.append(dict(fact=fact('parent-regional',f,a),tests=[dict(row('parent-regional',f'feedback-{i}',sl,l,r,e),id=f'feedback-{i}') for i,(l,r,e,sl) in enumerate(tests)]))
    return dict(plans=plans,aliases=aliases,facts=facts,cases=cases,feedback=feedback,panels=panels)


def quality(rows):
    n=len(rows);counts=collections.Counter((r['expected'],r['predicted']) for r in rows)
    return dict(n=n,correct=sum(counts[x,x] for x in ('match','reject','review')),accuracy=sum(counts[x,x] for x in ('match','reject','review'))/n if n else None,match_total=sum(v for (x,y),v in counts.items() if x=='match'),match_correct=counts['match','match'],reject_total=sum(v for (x,y),v in counts.items() if x=='reject'),reject_correct=counts['reject','reject'],review_total=sum(v for (x,y),v in counts.items() if x=='review'),review_correct=counts['review','review'],false_match=sum(v for (x,y),v in counts.items() if x!='match' and y=='match'),false_reject=sum(v for (x,y),v in counts.items() if x!='reject' and y=='reject'))


def summarize_relation(rows):
    pairs=[]
    for r in rows:
        if r.get('relation_truth') not in ('match','reject'):continue
        scores=[e['score'] for e in r['evidence'] if e.get('score') is not None]
        if scores:pairs.append((r['relation_truth'],scores[-1]))
    positives=[s for y,s in pairs if y=='match'];negatives=[s for y,s in pairs if y=='reject'];n=len(positives)*len(negatives)
    groups=collections.defaultdict(list)
    for r in rows:
        if r.get('relation_truth') not in ('match','reject'):continue
        scores=[e['score'] for e in r['evidence'] if e.get('score') is not None]
        if scores:groups[(r['plan'],json.dumps(r['left']['fields'],sort_keys=True))].append((r['relation_truth'],scores[-1]))
    contrasts=[(a,b) for g in groups.values() for x,a in g if x=='match' for y,b in g if y=='reject']
    return dict(positive=len(positives),negative=len(negatives),auc=sum((a>b)+.5*(a==b) for a in positives for b in negatives)/n if n else None,within_source_contrasts=len(contrasts),within_source_rank_accuracy=sum(a>b for a,b in contrasts)/len(contrasts) if contrasts else None)


def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--cli',type=Path,required=True);args=p.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    suite=build_suite();dump(out/'suite.json',suite)
    methods=['facts-only']+os.getenv('COMPOSITE_APPROACHES',os.getenv('CONDITIONAL_APPROACHES','fuzzy,model2vec,frida,qwen-plain,qwen-instruct,case-sentence,case-condition,qwen-reranker')).split(',');methods=[m for m in methods if m]
    if len(set(methods))!=len(methods) or not set(methods)<={'facts-only','fuzzy','model2vec','frida','qwen-plain','qwen-instruct','case-sentence','case-condition','qwen-reranker'}:raise ValueError('invalid approaches')
    quality_rows=[];perf=[];status=[];relation=[];feedback=[];blocking=[];panels=[];gates=[];bad=False
    specs={'model2vec':('MODEL2VEC_DIR',['model.safetensors','tokenizer.json','config.json']), 'frida':('FRIDA_DIR',['model.onnx','tokenizer.json','matching-frida.json']), 'embedding':('QWEN_EMBED_DIR',['model.onnx','tokenizer.json','model.onnx_data']), 'reranker':('QWEN_RERANKER_DIR',['model.onnx','tokenizer.json'])}
    prior=out.parent/'conditional'/'model-identities.json';identities=read(prior) if prior.exists() else {}
    for k,(envkey,files) in specs.items():
        path=Path(os.getenv(envkey,''));missing=[f for f in files if not (path/f).is_file() or not (path/f).stat().st_size]
        if missing:identities[k]={'status':'BLOCKED','path':str(path),'missing':missing};continue
        if identities.get(k,{}).get('status')=='OK' and identities[k].get('path')==str(path.resolve()):continue
        ident,size,entries=weight_identity(path);identities[k]={'status':'OK','path':str(path.resolve()),'sha256':ident,'bytes':size,'files':entries}
    dump(out/'model-identities.json',identities)
    expected_ids={r['id'] for r in suite['cases'] if r['split']=='test'}
    for method in methods:
        dest=out/method;dest.mkdir();env=os.environ.copy();env.pop('ENCODER',None);env.pop('MODEL_DIR',None)
        if method in ('model2vec','frida'):env['ENCODER']=method;env['MODEL_DIR']=env.get('MODEL2VEC_DIR' if method=='model2vec' else 'FRIDA_DIR','')
        start=time.monotonic();print(f'=== composite/{method} ===',flush=True)
        try:
            needed=method if method in ('model2vec','frida') else 'reranker' if method=='qwen-reranker' else 'embedding' if method.startswith('qwen-') or method.startswith('case-') else None
            if needed and identities.get(needed,{}).get('status')!='OK':raise RuntimeError(f'model unavailable: {needed}')
            cmd=['/usr/bin/time','-v','-o',str(dest/'resources.txt'),str(args.cli.resolve()),'composite',str(out/'suite.json'),method,str(dest)]
            with (dest/'stderr.log').open('w') as err,(dest/'summary.json').open('w') as stdout:
                with subprocess.Popen(cmd,env=env,stdout=stdout,stderr=err,start_new_session=True) as proc:
                    deadline=time.monotonic()+int(os.getenv('CONDITIONAL_TIMEOUT','7200'))
                    try:
                        while True:
                            remaining=deadline-time.monotonic()
                            if remaining<=0:raise TimeoutError('composite timeout')
                            try:rc=proc.wait(timeout=min(15,remaining));break
                            except subprocess.TimeoutExpired:print(f'  composite/{method}: active {time.monotonic()-start:.0f}s',flush=True)
                    except BaseException:
                        try:os.killpg(proc.pid,signal.SIGKILL)
                        except ProcessLookupError:pass
                        proc.wait();raise
            if rc:raise RuntimeError(f'CLI exit {rc}')
            s=read(dest/'summary.json');resources={}
            for line in (dest/'resources.txt').read_text().splitlines():
                if ':' in line:
                    k,v=line.strip().rsplit(':',1);resources[k.strip()]=v.strip()
            for mode in ('composite',) if method=='facts-only' else ('composite','flat'):
                cold=read(dest/f'{mode}-cold.json');warm=read(dest/f'{mode}-warm.json')
                if {r['id'] for r in cold}!=expected_ids or len(cold)!=len(expected_ids) or len(warm)!=len(cold):raise ValueError('missing predictions')
                for a,b in zip(cold,warm):
                    if a['id']!=b['id'] or a['predicted']!=b['predicted'] or len(a['evidence'])!=len(b['evidence']):raise ValueError('cold/warm parity')
                    for x,y in zip(a['evidence'],b['evidence']):
                        if (x['decision'],x['source'])!=(y['decision'],y['source']) or ((x['score'] is None)!=(y['score'] is None)) or (x['score'] is not None and abs(x['score']-y['score'])>1e-7):raise ValueError('cold/warm score parity')
                for sl in ['all']+sorted({r['slice'] for r in cold}):
                    rs=cold if sl=='all' else [r for r in cold if r['slice']==sl];quality_rows.append(dict(approach=method,mode=mode,slice=sl,**quality(rs)));relation.append(dict(approach=method,mode=mode,slice=sl,directed_model=(method=='qwen-reranker'),**summarize_relation(rs)))
                hard=[r for r in cold if r['slice']=='hard_conflict'];unknown=[r for r in cold if r['slice'] in ('unknown_parent','unknown_hierarchy','directionality')];known=[r for r in cold if r['slice'] in ('known_parent','known_hierarchy','single_field_parent','code_normalization','exact_and_region')];names=[r for r in cold if r['slice']=='name_region'];missing=[r for r in cold if r['slice']=='missing_evidence']
                criteria=dict(hard_conflict_all_rejected=bool(hard) and all(r['predicted']=='reject' for r in hard),unknown_relations_all_review=bool(unknown) and all(r['predicted']=='review' for r in unknown),known_evidence_exact=bool(known) and all(r['predicted']==r['expected'] for r in known),missing_all_review=bool(missing) and all(r['predicted']=='review' for r in missing),no_false_accept_or_reject=quality(cold)['false_match']==0 and quality(cold)['false_reject']==0)
                nq=quality(names);criteria['name_match_ge_70']=nq['match_correct']>=.7*nq['match_total'];criteria['name_reject_ge_90']=nq['reject_correct']>=.9*nq['reject_total'];gates.append(dict(approach=method,mode=mode,criteria=criteria,status='PASS_DIAGNOSTIC' if all(criteria.values()) else 'NOT_QUALIFIED'))
            for phase in s['phases']:
                lat=sorted(phase['latency_ns']);c=phase['model_counters'];perf.append(dict(approach=method,mode=phase['mode'],phase=phase['phase'],wall_ns=phase['wall_ns'],p50_ns=statistics.median(lat),p95_ns=lat[math.ceil(len(lat)*.95)-1],native_inference_calls=c['native_inference_calls'],cache_hits=c['cache_hits'],cross_cache_hits=c['cross_cache_hits'],model_load_ns=s['model_load_ns'],validation_ns=phase['validation_ns'],cache_payload_bytes=phase['cache_payload_bytes'],process_peak_rss_kb=resources.get('Maximum resident set size (kbytes)'),process_user_seconds=resources.get('User time (seconds)'),process_system_seconds=resources.get('System time (seconds)')))
            panels.extend(dict(approach=method,**r) for r in read(dest/'panels.json'));f=read(dest/'feedback.json');b=read(dest/'blocking.json');feedback.extend(dict(approach=method,**r) for r in f);blocking.extend(dict(approach=method,**r) for r in b)
            if len(f)!=sum(len(x['tests']) for x in suite['feedback']) or not all(r['after']['decision']==r['expected'] and r['before']['decision']=='review' for r in f):raise ValueError('feedback persistence failed')
            if len(b)!=20 or not all(r['parity'] for r in b) or s['unknown_left_candidates']!=100000:raise ValueError('blocking parity failed')
            for gate in (g for g in gates if g['approach']==method):
                gp=[r for r in panels if r['approach']==method and r['mode']==gate['mode']]
                gate['criteria']['candidate_panels_all_correct']=len(gp)==len(suite['panels']) and all(r['resolution']['decision']==r['expected'] and r['resolution']['target']==r['target'] for r in gp)
                if gate['mode']=='composite':
                    gate['criteria']['feedback_persisted']=len(f)==sum(len(x['tests']) for x in suite['feedback']) and all(r['after']['decision']==r['expected'] for r in f)
                    gate['criteria']['blocking_parity']=len(b)==20 and all(r['parity'] for r in b)
                gate['status']='PASS_DIAGNOSTIC' if all(gate['criteria'].values()) else 'NOT_QUALIFIED'
            # Deterministic path is an executable invariant, not a learned benchmark pass.
            if method=='facts-only' and not gates[-1]['criteria']['candidate_panels_all_correct']:raise ValueError('deterministic candidate resolution failed')
            if method=='facts-only' and not all(gates[-1]['criteria'][k] for k in ('hard_conflict_all_rejected','unknown_relations_all_review','known_evidence_exact','missing_all_review','no_false_accept_or_reject')):raise ValueError('deterministic invariant failed')
            status.append(dict(approach=method,status='OK',seconds=time.monotonic()-start))
        except Exception as e:
            bad=True
            for gate in (g for g in gates if g['approach']==method):gate['status']='BLOCKED'
            status.append(dict(approach=method,status='FAIL',error=str(e),seconds=time.monotonic()-start));print(f'{method}: {e}',file=sys.stderr,flush=True)
        finally:
            csvout(out/'quality.csv',quality_rows);csvout(out/'performance.csv',perf);csvout(out/'relation-proposals.csv',relation);csvout(out/'blocking.csv',blocking);csvout(out/'status.csv',status);dump(out/'qualification.json',gates);dump(out/'feedback.json',feedback);dump(out/'panels.json',panels)
    report=['# Composite matching diagnostics','', 'Host facts and lookup tables are explicit input, not learned from gold labels. Unknown relation scores are diagnostic only. Flat baselines see no lookup tables or facts. No claim of learned ownership.','', '| Approach | Mode | Correct | False MATCH | False REJECT |','|---|---|---:|---:|---:|']
    report.extend(f"| {r['approach']} | {r['mode']} | {r['correct']}/{r['n']} | {r['false_match']} | {r['false_reject']} |" for r in quality_rows if r['slice']=='all');report+=['','## Status']+[f"- {r['approach']}: {r['status']} {r.get('error','')}" for r in status];(out/'report.md').write_text('\n'.join(report)+'\n');return int(bad)
if __name__=='__main__':sys.exit(main())
