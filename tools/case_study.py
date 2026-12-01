#!/usr/bin/env python3
"""Controlled CASE study through the public Rust API; no runtime external LLM.
All panels are diagnostic, not a sealed holdout. Do not fit thresholds on them.
"""
import argparse, copy, csv, json, os, sys
from pathlib import Path
from assisted_fixtures import group, rec, query, sem
from assisted_bench import compile_group, snapshot_for, rust, metrics, table, block, compile_modes
from compile_intent import dump
from research_bench import weight_identity


def build_groups():
    # Each panel has only one winner for each condition. No universally correct
    # full-identity candidate can hide failure to follow a changed instruction.
    panels = [
        ('gas', 'Продажа природного газа', 'Natural gas production', 'Oil sales'),
        ('power', 'Electricity generation', 'Продажа электроэнергии', 'Heat generation'),
        ('copper', 'Copper purchasing', 'Продажа меди', 'Zinc purchasing'),
        ('wood', 'Переработка древесины', 'Транспортировка древесины', 'Переработка металла'),
        ('grain', 'Продажа пшеницы', 'Производство пшеницы', 'Продажа ячменя'),
        ('cement', 'Cement transport', 'Cement production', 'Brick transport'),
    ]
    for key, left, product, operation in panels:
        right=[rec('product',label=product),rec('operation',label=operation)]
        for aspect, criterion, alternate in [
            ('product','Same product or object, ignore operation','Compare only the object of activity, irrespective of action'),
            ('operation','Same economic operation, ignore product or object','Compare only the action performed, irrespective of the object')]:
            other='operation' if aspect=='product' else 'product'
            g=group(f'switch-{key}-{aspect}', 'Economic activity label', 'Economic activity labels',criterion,['item'],['label'],[sem(['item'],['label'],criterion)],right,[query(rec('left',item=left),[aspect],[other])])
            g['family']=key;g['aspect']=aspect
            g['variants']={'joint':g['control'],'paraphrase':dict(rules=[sem(['item'],['label'],alternate)],as_of_field=None)}
            yield g
    # The same input records are used for all capacity ablations. Each query
    # has a near-identical but materially different candidate and a translated
    # or differently formatted correct candidate. No material is inferred.
    rows=[
        ('tip-en','Plastic pipette tip 100 µL','Пластиковый наконечник для пипетки 100 мкл','Plastic pipette tip 1000 µL','Plastic pipette tip'),
        ('tube-ru','Стеклянная пробирка 15 мл','Glass test tube 0.015 L','Стеклянная пробирка 50 мл','Стеклянная пробирка'),
        ('bottle-en','Glass bottle 0.1 L','Стеклянная бутылка 100 мл','Glass bottle 1 L','Glass bottle 100–200 mL'),
        ('tube-en','Polypropylene centrifuge tube 1 mL','Полипропиленовая центрифужная пробирка 1000 мкл','Polypropylene centrifuge tube 10 mL','Polypropylene centrifuge tube about 1 mL'),
        ('syringe-ru','Пластиковый шприц 2,5 мл','Plastic syringe 2500 µL','Пластиковый шприц 25 мл','Пластиковый шприц 2.5 mg'),
        ('tip-ru','Пластиковый наконечник для пипетки 0,1 мл','Plastic pipette tip 100 μL','Пластиковый наконечник для пипетки 1 мл','Пластиковый наконечник для пипетки 100 мкл и 200 мкл'),
    ]
    # Include exact original regression, explicitly no evidence of left material.
    right=[rec(i,label=t) for i,t in [('gold','Пластиковый наконечник 100 мкл'),('wrong','Pipette tip 1000 µL'),('other','Pipette tip 200 µL')]]
    g=group('capacity-original','Laboratory consumable descriptions','Bilingual catalog of laboratory consumables','Same consumable type, material and capacity; ignore translation and formatting.',['item'],['label'],[sem(['item'],['label'],'Same consumable type, material and capacity')],right,[query(rec('q',item='Pipette tip 100 µL'),['gold'],['wrong','other'])]);g['note']='Gold is the preferred capacity-compatible proposal, not proof of material identity (LEFT material missing).'
    yield variants(g,'volume')
    for key,left,gold,wrong,unknown in rows:
        right=[rec('gold',label=gold),rec('wrong',label=wrong),rec('unknown',label=unknown)]
        g=group('capacity-'+key,'Laboratory consumable labels containing at most one intended capacity','Bilingual consumable catalog labels','Same consumable type, material and exact volume capacity. Ignore translation, formatting and equivalent units; missing or ambiguous capacity needs review.',['item'],['label'],[sem(['item'],['label'],'Same consumable type, material and capacity')],right,[query(rec('q',item=left),['gold'],['wrong'])]);g['review_ids']=['unknown'];yield variants(g,'volume')
        # A genuine counterfactual with IDENTICAL LEFT and RIGHT records:
        # wrong capacity/same type versus same capacity/different type.
        alternate={'tip-en':'Glass flask 100 µL','tube-ru':'Plastic syringe 15 mL','bottle-en':'Plastic syringe 100 mL','tube-en':'Glass bottle 1 mL','syringe-ru':'Glass bottle 2.5 mL','tip-ru':'Glass flask 100 µL'}[key]
        r=[rec('product',label=alternate),rec('operation',label=wrong)]
        for aspect,criterion in [('product','Same volume capacity only, ignore consumable type and material'),('operation','Same consumable type and material, ignore volume capacity')]:
            other='operation' if aspect=='product' else 'product'
            h=group(f'switch-volume-{key}-{aspect}','Laboratory consumable labels','Bilingual consumable catalog labels',criterion,['item'],['label'],[sem(['item'],['label'],criterion)],r,[query(rec('q',item=left),[aspect],[other])]);h['family']='volume-'+key;h['aspect']=aspect;h['variants']={'joint':h['control']}
            if aspect=='product':h['variants']['quantity']=dict(rules=[dict(kind='quantity',left='item',right='label',dimension='volume')],as_of_field=None)
            yield h
    for key,dim,left,gold,wrong,unknown in [
        ('mass','mass','Calibration weight 250 mg','Калибровочная гиря 0,25 г','Calibration weight 2500 mg','Calibration weight 250–500 mg'),
        ('length','length','Steel rod 10 cm','Стальной стержень 100 мм','Steel rod 100 cm','Steel rod 10 x 20 cm')]:
        g=group('quantity-'+key,'Object labels with one intended '+dim,'Bilingual object labels','Match same object type and exact '+dim+'; ignore translation and equivalent units.',['item'],['label'],[sem(['item'],['label'],'Same object type and '+dim)],[rec('gold',label=gold),rec('wrong',label=wrong),rec('unknown',label=unknown)],[query(rec('q',item=left),['gold'],['wrong'])]);g['review_ids']=['unknown'];yield variants(g,dim)


def variants(g, dim):
    semantic=lambda c:sem(['item'],['label'],c)
    aspects=['Same consumable type','Same material','Same volume capacity'] if dim=='volume' else ['Same object type','Same '+dim]
    g['variants']={
        'joint':g['control'],
        'split':dict(rules=[semantic(c) for c in aspects],as_of_field=None),
        'quantity':dict(rules=[semantic(c) for c in aspects[:-1]]+[dict(kind='quantity',left='item',right='label',dimension=dim)],as_of_field=None),
    }
    # Isolated capacity-only task is a diagnostic subtest, not a replacement
    # for full identity: all displayed gold/wrong quantities differ as labeled.
    g['variants']['aspect-only']=dict(rules=[semantic(aspects[-1])],as_of_field=None)
    return g


def methods(variant, offline):
    base=['jw-with-constraints','fuzzy']
    if offline:return base
    if variant=='joint':return base+['fuzzy-qwen-plain','fuzzy-qwen-instruct','fuzzy-case','fuzzy-case-condition','fuzzy-reranker']
    if variant=='split':return ['fuzzy-case','fuzzy-case-min','fuzzy-reranker']
    if variant=='quantity':return base+['fuzzy-case','fuzzy-case-min']
    return ['fuzzy-qwen-instruct','fuzzy-case','fuzzy-case-condition']


def check_result(result, suite):
    if result.get('llm_calls')!=0:raise ValueError('runtime LLM calls must be zero')
    expected={q['left']['id']:q for q in suite['queries']}
    rows=result['predictions']
    if len(rows)!=len(expected) or {r['left']['id'] for r in rows}!=set(expected):raise ValueError('missing or duplicate query result')
    universe={r['id'] for r in suite['right']}
    for row in rows:
        ids=[r['right_id'] for r in row['retrieval']['shortlist']];ranked=[r['right_id'] for r in row['ranking']['candidates']]
        if row['expected_ids']!=expected[row['left']['id']]['expected_ids'] or row['dangerous_ids']!=expected[row['left']['id']]['dangerous_ids']:raise ValueError('ground truth mismatch')
        if len(ids)!=len(set(ids)) or set(ids)!=set(ranked) or len(ranked)!=len(ids) or not set(ids)<=universe:raise ValueError('invalid candidate contract')
        if row['retrieval']['compatible']!=len(ids):raise ValueError('controlled panel must score every compatible candidate')
        if [r['rank'] for r in row['ranking']['candidates']]!=list(range(1,len(ranked)+1)):raise ValueError('non-contiguous ranks')
        if any(len(c['evidence'])!=len(suite['plan']['proposal']['rules']) for c in row['ranking']['candidates']):raise ValueError('missing rule evidence')


def panel_report(g, d, result_map, errors):
    lines=[f'# CASE study — {g["id"]}', '## Цель','Проверить, меняет ли контекст оценку нужного аспекта и устраняет ли декомпозиция или типизированный оператор опасные ложные предложения. Диагностический набор, не production holdout.',g.get('note',''), '## Исходные данные и ожидаемые результаты',block(g['request']),table(['RIGHT ID','Fields'],[(r['id'],r['fields']) for r in g['right']]),table(['LEFT','Fields','Preferred IDs','Dangerous IDs','Unresolved IDs'],[(q['left']['id'],q['left']['fields'],q['expected_ids'],q['dangerous_ids'],g.get('review_ids',[])) for q in g['queries']]),'## Сравнение методов','Все совместимые кандидаты помещаются в TOP-30. При сравнении декомпозиции shortlist не меняется; quantity может удалить только подтверждённый конфликт. CASE score = (cosine + 1)/2. Mean и Minimum — агрегаторы, не вероятности. Синтетический контрольный план не является результатом LLM.']
    lines.append(table(['Plan','Method','Hits@1','Recall@30','Dangerous top1','Green errors','Ranking ms'],[(v,m,x['hits1'],x['retrieved'],x['dangerous_top1'],x['green_wrong'],round(x['ranking_ms'],3)) for (v,m),r in result_map.items() for x in [metrics(r)]]))
    for v in sorted(g['variants'].keys() | {'llm'}):
        if (d/v/'plan.json').is_file():
            lines.extend([f'## Исполняемый план: {v}',block(json.loads((d/v/'plan.json').read_text())),block(json.loads((d/v/'compile-meta.json').read_text()))])
    for (v,m),r in result_map.items():
        lines.extend([f'## {v} / {m}',f'[Plan]({v}/plan.json) · [Compile metadata]({v}/compile-meta.json) · [Raw results]({v}/{m}.json)',block({k:x for k,x in r.items() if k not in ('predictions','resources')}),table(['LEFT','RIGHT','Rank','Score','Evidence'],[(q['left']['id'],c['right_id'],c['rank'],c['score'],c['evidence']) for q in r['predictions'] for c in q['ranking']['candidates']]),table(['LEFT','Hard-excluded RIGHT IDs','Corridor','Reason'],[(q['left']['id'],sorted({x['id'] for x in g['right']}-{c['right_id'] for c in q['retrieval']['shortlist']}),q['ranking']['corridor'],q['ranking']['reason']) for q in r['predictions']])])
    lines.extend(['## Интерпретация','Низкий score не является доказательством несовпадения. Отсутствие объёма или материала не доказывает эквивалентность. Даже успешный quantity-gate не гарантирует полное совпадение изделия. Нельзя использовать эти результаты для настройки и независимой проверки одного и того же порога.', '## Ошибки / BLOCKED',block(errors)])
    (d/'report.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')


def switch_metrics(groups, results):
    rows=[]
    for family in sorted({g['family'] for g in groups if 'family' in g}):
        for variant in ('joint','paraphrase','llm'):
            a=results.get((f'switch-{family}-product',variant),{});b=results.get((f'switch-{family}-operation',variant),{})
            for method in sorted(a.keys()&b.keys()):
                def scores(x):return {c['right_id']:c['score'] for c in x[method]['predictions'][0]['ranking']['candidates']}
                p,o=scores(a),scores(b)
                # Strict ranking, not tie-breaking by candidate id.
                if not {'product','operation'}<=p.keys() or not {'product','operation'}<=o.keys():
                    rows.append(dict(family=family,variant=variant,method=method,status='INCOMPLETE',product_gap=None,operation_gap=None,strict_switch=False));continue
                pg=p['product']-p['operation'];og=o['operation']-o['product']
                rows.append(dict(family=family,variant=variant,method=method,status='OK',product_gap=pg,operation_gap=og,strict_switch=pg>0 and og>0))
    return rows


def main():
    ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);ap.add_argument('--cli',type=Path,required=True);ap.add_argument('--offline',action='store_true');a=ap.parse_args()
    out=a.out;out.mkdir(parents=True,exist_ok=True);cli=a.cli.resolve()
    if os.getenv('ASSISTED_LLM_RANK')=='1':raise ValueError('runtime LLM ranking disabled')
    modes=compile_modes();gs=list(build_groups());statuses=[];all_results={};links=[];summary=[]
    identities={}
    if not a.offline:
        for name,var in [('embedding','QWEN_EMBED_DIR'),('reranker','QWEN_RERANKER_DIR')]:
            p=Path(os.getenv(var) or '/nonexistent')
            if p.is_dir():
                sha,size,files=weight_identity(p);identities[name]=dict(sha256=sha,bytes=size,files=files)
            else:identities[name]={'status':'NOT_CONFIGURED'}
    dump(out/'model-identities.json',identities)
    for g in gs:
        d=out/g['id'];d.mkdir();dump(d/'fixture.json',g);results={};errors={}
        variants=copy.deepcopy(g['variants'])
        if 'llm' in modes:variants['llm']=g['control']
        for v,proposal in variants.items():
            vd=d/v;vd.mkdir();control=copy.deepcopy(g);control['control']=proposal
            try:
                plan=compile_group(control,vd,cli,'llm' if v=='llm' else 'control')
                suite=dict(plan=plan,right=g['right'],queries=g['queries'],snapshot=snapshot_for(control,plan),scale=0);dump(vd/'suite.json',suite)
                chosen=methods('joint' if v=='llm' else v,a.offline)
                for m in chosen:
                    print(f'{g["id"]}/{v}/{m}',flush=True)
                    try:
                        resource=vd/f'{m}-resources.txt';r=rust(cli,['assisted',vd/'suite.json',m],resources=resource)
                        check_result(r,suite);r['resources']=resource.read_text() if resource.exists() else None;dump(vd/f'{m}.json',r);results[v,m]=r;all_results.setdefault((g['id'],v),{})[m]=r;summary.append(dict(group=g['id'],variant=v,method=m,**metrics(r)));statuses.append(dict(group=g['id'],variant=v,method=m,status='OK'))
                    except Exception as e:errors[v+'/'+m]=str(e);statuses.append(dict(group=g['id'],variant=v,method=m,status='FAILED'))
            except Exception as e:errors[v+'/compile']=str(e);statuses.append(dict(group=g['id'],variant=v,method='compile',status='BLOCKED'))
        panel_report(g,d,results,errors);links.append(f'- [{g["id"]}]({g["id"]}/report.md)')
    switches=switch_metrics(gs,all_results);dump(out/'switches.json',switches);dump(out/'status.json',statuses);dump(out/'metrics.json',summary)
    if summary:
        with (out/'metrics.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    failed=[s for s in statuses if s['status']!='OK'];dump(out/'qualification.json',dict(status='NOT_QUALIFIED',reason='Diagnostic CASE ablation, no independent holdout',failed=failed,offline=a.offline,compile_modes=modes))
    switch_summary=[]
    for v,m in sorted({(r['variant'],r['method']) for r in switches}):
        selected=[r for r in switches if r['variant']==v and r['method']==m];expected_families={g['family'] for g in gs if 'family' in g and (v=='llm' or v in g['variants'])};switch_summary.append((v,m,sum(r['strict_switch'] for r in selected),sum(r['status']=='OK' for r in selected),len(expected_families)))
    capacity_ids={g['id'] for g in gs if g['id'].startswith(('capacity-','quantity-'))}
    capacity_summary=[]
    for v,m in sorted({(r['variant'],r['method']) for r in summary if r['group'] in capacity_ids}):
        selected=[r for r in summary if r['group'] in capacity_ids and r['variant']==v and r['method']==m]
        capacity_summary.append((v,m,len(selected),len(capacity_ids),sum(r['hits1'] for r in selected),sum(r['dangerous_top1'] for r in selected),sum(r['green_wrong'] for r in selected),round(sum(r['ranking_ms'] for r in selected),3)))
    # Paraphrase stability: same data and meaning, compare actual winners and gaps.
    stable=[]
    for g in gs:
        aa=all_results.get((g['id'],'joint'),{});bb=all_results.get((g['id'],'paraphrase'),{})
        for m in sorted(aa.keys()&bb.keys()):
            arow=aa[m]['predictions'][0]['ranking']['candidates'];brow=bb[m]['predictions'][0]['ranking']['candidates'];stable.append((g['id'],m,arow[0]['right_id'] if arow else None,brow[0]['right_id'] if brow else None))
    (out/'README.md').write_text('# CASE controlled ablations\n\nСтрогий switch: оба противоположных аспекта меняют порядок двух конкурентов в правильном направлении. В volume-панелях product означает совпадение объёма, operation — совпадение типа и материала; это технические ID кандидатов. Равенство score не считается успехом. Missing groups are not silently counted as success.\n\n'+table(['Variant','Method','Strict switches','Completed families','Expected families'],switch_summary)+'\n## Quantity / capacity ablation\n'+table(['Plan','Method','Completed groups','Expected groups','Hits@1','Dangerous top1','Green errors','Ranking ms'],capacity_summary)+'\n## Paraphrase stability\n'+table(['Group','Method','Original top1','Paraphrase top1'],stable)+'\n## Reports\n'+'\n'.join(links)+'\n\n[Metrics](metrics.csv) · [Status](status.json) · [Model identities](model-identities.json) · [Qualification](qualification.json)\n',encoding='utf-8')
    return int(bool(failed))

if __name__=='__main__':sys.exit(main())
