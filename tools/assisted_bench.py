#!/usr/bin/env python3
"""Run public API against full candidate panels. Compiler sees metadata only."""
import argparse,copy,csv,hashlib,json,os,subprocess,sys,time,statistics
from pathlib import Path
from assisted_fixtures import groups
from compile_intent import config,propose,dump,validate_request,canonical
from research_bench import weight_identity
PROMPT='''Compile an executable assisted matching plan from three task descriptions, physical field names and optional catalog metadata ONLY. Never enumerate domain values, generate examples, or invent facts. Return a JSON object with exactly rules and as_of_field (string LEFT date field or null). Rules are an AND of required aspects. Each rule is one of:
{"kind":"exact","left":"physical field","right":"physical field"} for dedicated typed literal fields;
{"kind":"canonical","left":"field","right":"field","left_namespace":"registered namespace","right_namespace":"registered namespace"} for aliases across registered code/name catalogs;
{"kind":"structural","left":"field","right":"field","short_year_century":2000 or null} ONLY if full literal identifier identity is required with case/whitespace and month/year spelling normalization. Unknown literal token substitutions at aligned positions conflict; no translation or arbitrary abbreviations. Use a century only when explicitly specified by the user;
{"kind":"semantic","left":["field"],"right":["field"],"condition":"meaningful comparison instruction"} for contextual similarity, implicit attributes or translation;
{"kind":"relation","left":["field"],"right":["field"],"condition":"directed relationship LEFT to RIGHT","exclusive":true or false} for ownership, affiliation or classification. Use registered host facts, never invent them.
All physical field names and namespace IDs must exist in the request. Use the temporal field when the task requires historical matching. Do not treat unknown data as conflict. Do not use exact or structural on open natural-language names requiring semantic comparison. Include every mandatory aspect; do not repeat equivalent rules. No arbitrary code, examples, data, dictionaries, thresholds or extra keys. Output JSON only.'''
def validate(req):
    if set(req)!={'intent','catalogs'}:raise ValueError('invalid compile request')
    validate_request(req['intent'])
    if any(set(c)!={'namespace','description'} for c in req['catalogs']):raise ValueError('metadata only')
    return req

def rust(cli,args,timeout=3600,resources=None):
    env={k:v for k,v in os.environ.items() if not k.startswith('COMPILER_')}
    if len(args)==3 and args[0]=='assisted' and str(args[2]).endswith('-llm'):
        if os.getenv('ASSISTED_LLM_RANK')!='1': raise ValueError('explicit synthetic-data LLM opt-in required')
        env.update({k:v for k,v in os.environ.items() if k.startswith('COMPILER_')})
        env['ASSISTED_LLM_SCRIPT']=str(Path(__file__).with_name('host_llm_rank.py').resolve())
    cmd=[str(cli),*map(str,args)]
    if resources is not None and Path("/usr/bin/time").is_file():cmd=["/usr/bin/time","-v","-o",str(resources),*cmd]
    p=subprocess.run(cmd,env=env,text=True,capture_output=True,timeout=timeout)
    if p.returncode:raise RuntimeError(p.stderr[-5000:] or f'exit {p.returncode}')
    return json.loads(p.stdout)

def compile_group(g,out,cli,mode):
    req=validate(copy.deepcopy(g['request']));dump(out/'request.json',req)
    if mode=='control':p=g['control'];model='expert-control';meta={'source':'expert-control','not_llm':True}
    elif mode=='llm':
        cfg=config();key=hashlib.sha256(canonical({'prompt':PROMPT,'request':req,'config':cfg})).hexdigest();cache=Path(os.getenv('ASSISTED_CACHE','results/assisted-compiler-cache'))/f'{key}.json'
        if cache.exists() and os.getenv('FORCE_RECOMPILE')!='1':
            cached=json.loads(cache.read_text());p=cached['proposal'];model=cached['model'];meta={'source':'cached_llm','key':key,'original':cached['meta']}
        else:
            p,model,api=propose(req,cfg,out,prompt=PROMPT,validator=validate);meta={'source':'llm','key':key,**api}
    else:raise ValueError(f'unsupported compile mode: {mode}')
    dump(out/'proposal.json',p);plan=rust(cli,['compile-assisted',out/'request.json',out/'proposal.json',model],60);dump(out/'plan.json',plan);dump(out/'compile-meta.json',meta)
    if mode=='llm' and meta['source']=='llm':dump(cache,{'proposal':p,'model':model,'meta':meta})
    return plan

def snapshot_for(g,plan):
    snapshot=copy.deepcopy(g['snapshot'])
    for f in snapshot['facts']:
        original=g['control']['rules'][f['rule']]
        candidates=[i for i,r in enumerate(plan['proposal']['rules']) if r['kind']=='relation' and r['left']==original['left'] and r['right']==original['right'] and r['exclusive']==original['exclusive']]
        if len(candidates)!=1:raise ValueError('compiler omitted or changed the relation binding for host facts; no unsafe fact remapping')
        f['rule']=candidates[0]
    return snapshot

def metrics(result):
    rows=result['predictions'];positive=[r for r in rows if r['expected_ids']];green=[r for r in rows if r['ranking']['corridor']=='green'];red=[r for r in rows if r['ranking']['corridor']=='red'];
    def rank(r):return next((i for i,x in enumerate(r['ranking']['candidates'],1) if x['right_id'] in r['expected_ids']),None)
    def found(r):return any(x['right_id'] in r['expected_ids'] for x in r['retrieval']['shortlist'])
    retrieved=[r for r in positive if found(r)];first=lambda r:rank(r)==1
    wrong_green=sum(not first(r) or len(r['expected_ids'])!=1 for r in green)
    return dict(queries=len(rows),positive_queries=len(positive),unique_gold_queries=sum(len(r['expected_ids'])==1 for r in rows),retrieved=len(retrieved),retrieval_recall=len(retrieved)/len(positive) if positive else None,hits1=sum(first(r) for r in positive),hits5=sum(rank(r) is not None and rank(r)<=5 for r in positive),hits1_given_retrieval=sum(first(r) for r in retrieved)/len(retrieved) if retrieved else None,mrr=sum(1/rank(r) if rank(r) else 0 for r in positive)/len(positive) if positive else None,green=len(green),green_correct=len(green)-wrong_green,green_wrong=wrong_green,green_precision=(len(green)-wrong_green)/len(green) if green else None,red=len(red),red_with_proposal=sum(bool(r['ranking']['candidates']) for r in red),red_correct_first=sum(first(r) for r in red),yellow=sum(r['ranking']['corridor']=='yellow' for r in rows),no_candidates=sum(r['ranking']['corridor']=='no_candidates' for r in rows),dangerous_top1=sum(bool(r['ranking']['candidates']) and r['ranking']['candidates'][0]['right_id'] in r['dangerous_ids'] for r in rows),dangerous_green=sum(bool(r['ranking']['candidates']) and r['ranking']['candidates'][0]['right_id'] in r['dangerous_ids'] for r in green),right_total=max((r['retrieval']['right_total'] for r in rows),default=0),retrieval_ms=sum(r['retrieval_ns'] for r in rows)/1e6,llm_calls=result.get('llm_calls',0),llm_applied=sum(r['ranking'].get('enhancement')=='applied' for r in rows),llm_failed=sum(r['ranking'].get('enhancement') in ('provider_failed','invalid_response') for r in rows),ranking_ms=sum(r['ranking_ns'] for r in rows)/1e6,index_build_ms=result['index_build_ns']/1e6,model_load_ms=result['model_load_ns']/1e6)

def esc(x):
    if x is None:return '—'
    if isinstance(x,(list,dict)):x=json.dumps(x,ensure_ascii=False,sort_keys=True)
    return str(x).replace('|','\\|').replace('\n',' ')
def table(headers,rows):return '\n'.join(['| '+' | '.join(map(esc,headers))+' |','| '+' | '.join(['---']*len(headers))+' |',*['| '+' | '.join(map(esc,row))+' |' for row in rows]])+'\n'
def block(x):return '```json\n'+json.dumps(x,ensure_ascii=False,indent=2)+'\n```\n'
def report(g,out,results,errors,mode):
    lines=[f'# {g["id"]} — {mode}','## Цель и гипотеза',g['request']['intent']['match_description'],'Проверяем попадание правильного ID в shortlist, затем позицию после ранжирования. Контрольный набор синтетический, не закрытый holdout. Ни одна рекомендация не записывает KeyMap.','## Входы и ожидаемые результаты',block(g['request']), 'RIGHT (полный набор исходных записей до масштабирования):',table(['ID','Fields'],[(r['id'],r['fields']) for r in g['right']]),f'Масштаб: {g["scale"] or len(g["right"])} RIGHT. При scale Rust добавляет `Synthetic reference object {{i:06}} / Каталожная позиция {{i:06}}` до указанного размера; это диагностические distractors, не реальные бизнес-данные.',table(['LEFT ID','Fields','Gold IDs','Dangerous IDs'],[(q['left']['id'],q['left']['fields'],q['expected_ids'],q['dangerous_ids']) for q in g['queries']]),'## Справочники и факты',block(g['snapshot']),'## Правило и трансформации']
    if (out/'plan.json').exists():lines.extend([block(json.loads((out/'plan.json').read_text())),block(json.loads((out/'compile-meta.json').read_text())), 'SHA-256 suite: '+hashlib.sha256((out/'suite.json').read_bytes()).hexdigest() if (out/'suite.json').exists() else 'Suite not executed.'])
    else:lines.append('BLOCKED: план не скомпилирован.')
    lines+=['Точные значения типизированы; каталог использует case/space normalization, интервалы [from,to); Structural нормализует календарный синтаксис, сохраняет прочие literal tokens; конфликт обязательного правила исключает пару; неизвестное сохраняет её. Retrieval — полный перебор acquired RIGHT, lexical trigram Jaccard, опционально FRIDA cosine и RRF (k=60), детерминированные доказательства приоритетны. Ranking — среднее свидетельств по обязательным правилам; CASE cosine преобразуется (s+1)/2; reranker — собственный score, направленный для отношений. Green только при полном наборе и единственном полностью детерминированно подтверждённом кандидате. Score не вероятность.','Optional GLiNER: open-span extraction with confidence >= 0.7; GLiClass: existing bidirectional comparator, equivalent=1, conflict=0, uncertain=0.5; no inferred relation fact; missing/multiple spans=0.5. These are optional ablations. [Model identities](../../model-identities.json).','LLM enhancement is opt-in on synthetic fixtures only. Local scores are retained; the host provides a bounded request and model label. Combined score = (1-weight)*local_score + weight*LLM score. Failures preserve original ranks. LLM cannot add candidates or promote to Green. See enhancement status per row and llm_calls/applied/failed.','## Результаты']
    ms=[(a,metrics(r)) for a,r in results.items()];keys=['queries','positive_queries','retrieved','hits1','hits5','hits1_given_retrieval','mrr','green','green_wrong','red','red_with_proposal','dangerous_top1','dangerous_green','right_total','index_build_ms','retrieval_ms','ranking_ms','llm_calls','llm_applied','llm_failed'];lines.append(table(['Метод',*keys],[(a,*[m[k] for k in keys]) for a,m in ms]))
    if 'fuzzy' in results:
        base=metrics(results['fuzzy']);lines+=['## Добавочная ценность относительно deterministic + fuzzy',table(['Метод','Δ retrieved','Δ Hits@1','Δ dangerous top1','Δ retrieval ms','Δ ranking ms'],[(a,m['retrieved']-base['retrieved'],m['hits1']-base['hits1'],m['dangerous_top1']-base['dangerous_top1'],round(m['retrieval_ms']-base['retrieval_ms'],3),round(m['ranking_ms']-base['ranking_ms'],3)) for a,m in ms])]
    for a in ('fuzzy-llm','frida-reranker-llm'):
        if a in results and a[:-4] in results:
            m=metrics(results[a]);base=metrics(results[a[:-4]]);lines+=['## LLM ablation: '+a+' vs '+a[:-4],table(['Metric','Local','Enhanced'],[(k,base[k],m[k]) for k in ('retrieved','hits1','hits5','dangerous_top1','green_wrong','ranking_ms','llm_calls','llm_applied','llm_failed')])]
    if 'jw-with-constraints' in results:
        base=metrics(results['jw-with-constraints']);lines+=['## Jaro–Winkler ablation (same constraints)', 'This is a Rust Jaro–Winkler comparison with the same catalog/structural gates, not a reproduction of the DWHQ DuckDB pipeline.',table(['Method','Δ Hits@1','Δ retrieved','Δ dangerous top1'],[(a,m['hits1']-base['hits1'],m['retrieved']-base['retrieved'],m['dangerous_top1']-base['dangerous_top1']) for a,m in ms])]
    for a,r in results.items():
        lines+=['## '+a,block({k:v for k,v in r.items() if k!='predictions'}),table(['LEFT ID','Expected','Retrieved IDs','Top 5 ranked (ID,score)','Corridor','LLM enhancement','Reason','Miss stage'],[(x['left']['id'],x['expected_ids'],[y['right_id'] for y in x['retrieval']['shortlist']],[(y['right_id'],round(y['score'],5)) for y in x['ranking']['candidates'][:5]],x['ranking']['corridor'],x['ranking'].get('enhancement','not_reported'),x['ranking']['reason'],'no gold / ambiguous' if not x['expected_ids'] else 'retrieval' if not any(y['right_id'] in x['expected_ids'] for y in x['retrieval']['shortlist']) else 'ranking' if not x['ranking']['candidates'] or x['ranking']['candidates'][0]['right_id'] not in x['expected_ids'] else 'none') for x in r['predictions']]),f'Полный evidence и scores: [{a}.json]({a}.json).']
        evidence_rows=[]
        for row in r['predictions']:
            for c in row['ranking']['candidates'][:3]:
                explanations=[dict(rule=e['rule'],source=e['source'],decision=e['decision'],score=e.get('score'),**(e.get('detail') or {})) for e in c.get('evidence',[])]
                evidence_rows.append((row['left']['id'],c.get('rank'),c['right_id'],c.get('local_score'),c.get('score'),explanations,c.get('llm_evidence')))
        if evidence_rows: lines+=['### Evidence — первые три кандидата',table(['LEFT','Rank','RIGHT','Local score','Final score','Rules and evidence','Unverified LLM evidence'],evidence_rows)]
    lines+=['## Ограничения и выводы','Отдельно проверять опасные TOP-1, green errors и случаи пропуска на retrieval. Дубли с несколькими gold IDs не считаются однозначным green. Неизвестные факты не подтверждаются моделью. Малый синтетический набор не даёт production precision. Никакой calibration по этим результатам не выполняется.']
    if errors:lines+=['## Ошибки / BLOCKED',block(errors)]
    (out/'report.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    return ms

def compile_modes():
    mode=os.getenv('ASSISTED_COMPILE_MODE','control')
    if mode=='control':return ['control']
    if mode in ('both','control,llm'):return ['control','llm']
    raise ValueError('ASSISTED_COMPILE_MODE must be control or both (control is mandatory)')

def with_llm_approaches(approaches):
    if os.getenv('ASSISTED_LLM_RANK')!='1':
        if any(a.endswith('-llm') for a in approaches): raise ValueError('explicit synthetic-data LLM opt-in required')
        return approaches
    return list(dict.fromkeys(approaches+[a+'-llm' for a in ('fuzzy','frida-reranker') if a in approaches]))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);ap.add_argument('--cli',type=Path,required=True);a=ap.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=True);cli=a.cli.resolve();modes=compile_modes()
    approaches=with_llm_approaches(os.getenv('ASSISTED_APPROACHES','deterministic,fuzzy,jw-with-constraints,frida,frida-case,frida-reranker').split(','));scale_approaches=os.getenv('ASSISTED_SCALE_APPROACHES','deterministic,fuzzy,jw-with-constraints,frida').split(',');all_metrics=[];statuses=[];links=[]
    modelinfo={}
    for name,var in [('frida','FRIDA_DIR'),('case','QWEN_EMBED_DIR'),('reranker','QWEN_RERANKER_DIR'),('gliner','GLINER_DIR'),('gliclass','GLICLASS_DIR')]:
        path=Path(os.getenv(var) or '/nonexistent')
        if path.is_dir():
            ident,size,files=weight_identity(path);modelinfo[name]={'sha256':ident,'bytes':size,'files':files,'path':str(path.resolve())}
        else:modelinfo[name]={'status':'NOT_CONFIGURED'}
    dump(out/'model-identities.json',modelinfo)
    if os.getenv('ASSISTED_LLM_RANK')=='1':
        from host_llm_rank import PROMPT as ranking_prompt
        (out/'llm-ranking-prompt.txt').write_text(ranking_prompt,encoding='utf-8')
    for g in groups():
        for mode in modes:
            d=out/g['id']/mode;d.mkdir(parents=True,exist_ok=True);results={};errors={};dump(d/'fixture.json',g);(d/'compiler-prompt.txt').write_text(PROMPT,encoding='utf-8')
            try:
                plan=compile_group(g,d,cli,mode);suite=dict(plan=plan,right=g['right'],queries=g['queries'],snapshot=snapshot_for(g,plan),scale=g['scale']);dump(d/'suite.json',suite)
                methods=scale_approaches if g['scale'] else approaches
                for method in methods:
                    print(f'{g["id"]}/{mode}/{method}',flush=True)
                    try:
                        result=rust(cli,['assisted',d/'suite.json',method],resources=d/f'{method}-resources.txt');resource_path=d/f'{method}-resources.txt';result['resources']=resource_path.read_text() if resource_path.exists() else None;dump(d/f'{method}.json',result);results[method]=result; failures=metrics(result)['llm_failed']; statuses.append(dict(group=g['id'],mode=mode,approach=method,status='DEGRADED' if failures else 'OK'));
                        if failures: errors[method]=f'{failures} LLM provider failures/invalid responses; local results retained'
                    except Exception as e:errors[method]=str(e);statuses.append(dict(group=g['id'],mode=mode,approach=method,status='FAILED'))
            except Exception as e:errors['compile']=str(e);statuses.append(dict(group=g['id'],mode=mode,approach='compile',status='BLOCKED'))
            for method,m in report(g,d,results,errors,mode):all_metrics.append(dict(group=g['id'],mode=mode,approach=method,**m))
            links.append(f'- [{g["id"]} / {mode}]({g["id"]}/{mode}/report.md)')
    dump(out/'metrics.json',all_metrics);dump(out/'status.json',statuses)
    if all_metrics:
        with (out/'metrics.csv').open('w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=list(all_metrics[0]));w.writeheader();w.writerows(all_metrics)
    blocked=[x for x in statuses if x['status']!='OK'];qualification={'status':'NOT_QUALIFIED','reason':'Diagnostic data only; independent holdout, calibrated corridors and full research gates not yet complete.','llm_compiler_requested':'llm' in modes,'llm_ranking_requested':os.getenv('ASSISTED_LLM_RANK')=='1','failed_or_blocked':blocked,'approaches':approaches,'scale_approaches':scale_approaches};dump(out/'qualification.json',qualification)
    (out/'README.md').write_text('# Assisted matching — 0.10\n\n'+qualification['reason']+'\n\n'+('LLM compiler requested.\n' if 'llm' in modes else 'LLM compiler not run; expert control only.\n')+'\n'+'\n'.join(links)+'\n\n[Metrics](metrics.csv) · [Status](status.json) · [Model identities](model-identities.json) · [Qualification](qualification.json)\n',encoding='utf-8')
    return int(bool(blocked))
if __name__=='__main__':sys.exit(main())
