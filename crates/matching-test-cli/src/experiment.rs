//! Test host: orchestration and measurement only; all matching and learning are library calls.
use super::*;
use serde::Deserialize;
use serde_json::{json,Value};
use std::collections::{BTreeMap,BTreeSet};

type Semantic = CachedSemanticProvider<Box<dyn SemanticProvider>>;
fn semantic() -> Result<Option<Semantic>> {
    let backend = std::env::var("SEMANTIC_BACKEND").unwrap_or_default();
    let model: Option<Box<dyn SemanticProvider>> = match backend.as_str() {
        "" => None,
        #[cfg(feature="gliner")]
        "gliner" => Some(Box::new(models::Gliner::open(Path::new(&std::env::var("GLINER_DIR")?))?)),
        #[cfg(feature="gliclass")]
        "gliclass" => Some(Box::new(models::Gliclass::open(Path::new(&std::env::var("GLICLASS_DIR")?))?)),
        #[cfg(all(feature="gliner",feature="gliclass"))]
        "cascade" => Some(Box::new(models::SemanticCascade::open(Path::new(&std::env::var("GLINER_DIR")?),Path::new(&std::env::var("GLICLASS_DIR")?))?)),
        _ => bail!("unsupported semantic backend or missing Cargo feature: {backend}"),
    };
    Ok(model.map(|m|CachedSemanticProvider::new(m,4096)))
}
#[derive(Deserialize)]
struct Manifest {
    context: Option<String>,
    context_request: Option<String>,
    stages: Vec<Stage>,
    holdout: String,
    #[serde(default)] strict: bool,
    #[serde(default)] retrieval: bool,
}
#[derive(Deserialize)]
struct Stage { feedback: String, validation: Option<String>, config: String }
fn write(out: &Path,name:&str,value:&impl serde::Serialize)->Result<()> {
    fs::write(out.join(name),serde_json::to_vec_pretty(value)?)?; Ok(())
}
fn language(e:&Example)->&'static str {
    // Schema field identifiers are deliberately excluded from language counting.
    let values: String=e.left.fields.values().chain(e.right.fields.values()).filter_map(|v|v.text()).collect::<Vec<_>>().join(" ");
    let ru=values.chars().any(|c|('А'..='я').contains(&c)||c=='ё'||c=='Ё');
    let en=values.chars().any(|c|c.is_ascii_alphabetic());
    match (ru,en) {(true,true)=>"mixed",(true,false)=>"ru",(false,true)=>"en",_=>"other"}
}
fn measure(state:&MappingState,checks:&[Example],model:&mut Option<Semantic>)->Result<Value> {
    let mut rows=Vec::new(); let mut counts:BTreeMap<&str,[usize;5]>=BTreeMap::new();
    let mut correct=0; let mut suggested=0; let mut model_suggested=0; let mut unsafe_matches=0; let mut unsafe_suggestions=0; let mut resolved=0; let mut resolved_correct=0;
    for e in checks {
        let r=state.evaluate(&e.left,&e.right,model.as_mut().map(|p|p as &mut dyn SemanticProvider))?;
        anyhow::ensure!(!r.override_applied,"holdout contaminated by exact decision memory");
        let candidate=r.suggested_decision();
        model_suggested+=(r.model_assessment.as_ref().map(|m|m.suggested_decision).unwrap_or(r.decision)==e.expected) as usize;
        let ok=(r.decision==e.expected) as usize;
        let proposal_ok=(candidate==e.expected) as usize;
        let unsafe_match=(r.decision==Decision::Match&&e.expected!=Decision::Match) as usize;
        correct+=ok; suggested+=proposal_ok; unsafe_matches+=unsafe_match;
        unsafe_suggestions+=(candidate==Decision::Match&&e.expected!=Decision::Match) as usize;
        resolved+=(r.decision!=Decision::Review) as usize;
        resolved_correct+=(r.decision!=Decision::Review&&r.decision==e.expected) as usize;
        let m=counts.entry(language(e)).or_default(); m[0]+=1;m[1]+=ok;m[2]+=proposal_ok;m[3]+=unsafe_match;m[4]+=(r.decision==Decision::Review) as usize;
        rows.push(json!({"group":e.group,"language":language(e),"expected":e.expected,"result":r}));
    }
    let by_language:BTreeMap<_,_>=counts.into_iter().map(|(k,v)|(k,json!({"total":v[0],"correct":v[1],"suggested_correct":v[2],"unsafe_matches":v[3],"reviews":v[4]}))).collect();
    Ok(json!({"total":checks.len(),"correct":correct,"suggested_correct":suggested,"model_suggested_correct":model_suggested,"unsafe_matches":unsafe_matches,"unsafe_suggestions":unsafe_suggestions,"coverage":resolved as f64/checks.len().max(1) as f64,"selective_accuracy":if resolved>0{Some(resolved_correct as f64/resolved as f64)}else{None},"by_language":by_language,"rows":rows}))
}
fn retrieval(state:&MappingState, checks:&[Example],encoder:&mut Option<Box<dyn Embedder>>,id:&str,sem:&mut Option<Semantic>)->Result<Value>{
    let mut left=BTreeMap::new();let mut right=BTreeMap::new();let mut expected:BTreeMap<String,BTreeSet<String>>=BTreeMap::new();
    for e in checks {left.insert(e.left.id.clone(),e.left.clone());right.insert(e.right.id.clone(),e.right.clone());if e.expected==Decision::Match {expected.entry(e.left.id.clone()).or_default().insert(e.right.id.clone());}}
    let index=CandidateIndex::build(right.into_values().collect(),encoder.as_mut().map(|m|(id,m.as_mut() as &mut dyn Embedder)))?;
    let mut rows=Vec::new();let(mut hit1,mut hit5,mut total)=(0,0,0);let mut rr=0.;
    for (key,l) in left {let Some(targets)=expected.get(&key) else {continue};let c=index.search(state,&l,5,encoder.as_mut().map(|m|(id,m.as_mut() as &mut dyn Embedder)),sem.as_mut().map(|m|m as &mut dyn SemanticProvider))?;
        total+=1;rr+=c.iter().position(|x|targets.contains(&x.result.right.id)).map(|i|1./(i+1) as f64).unwrap_or(0.);hit1+=c.first().is_some_and(|x|targets.contains(&x.result.right.id)) as usize;hit5+=c.iter().take(5).any(|x|targets.contains(&x.result.right.id)) as usize;rows.push(json!({"left":l,"expected":targets,"candidates":c}));}
    Ok(json!({"queries":total,"hits_at_1":hit1,"hits_at_5":hit5,"mrr_retrieved":rr/total.max(1) as f64,"rows":rows}))
}
fn overlap(a:&Example,b:&Example)->bool {a.group==b.group||(a.left.fields==b.left.fields&&a.right.fields==b.right.fields)||(a.left.fields==b.right.fields&&a.right.fields==b.left.fields)}
pub fn run(manifest:&str,output:&str)->Result<()> {
    let m:Manifest=read(manifest)?;let out=Path::new(output);fs::create_dir_all(out)?;
    let holdout:Vec<Example>=read(&m.holdout)?;anyhow::ensure!(!holdout.is_empty(),"empty holdout");
    let mut knowledge=commands::provider()?;
    let ctx=match (m.context,m.context_request) {
        (Some(p),None)=>read(&p)?,
        (None,Some(p))=>{let req:ContextRequest=read(&p)?;compile_context(knowledge.as_mut().context("context compilation requires LLM_MODEL")?.as_mut(),&req)?},
        _=>bail!("exactly one context or context_request required"),
    };
    write(out,"context.json",&ctx)?;
    let mut state=MappingState::new(ctx)?;
    let mut enc=commands::encoder()?;let id=std::env::var("ENCODER_ID").or_else(|_|std::env::var("ENCODER")).unwrap_or_default();
    let mut sem=semantic()?;
    let before=measure(&state,&holdout,&mut sem)?;write(out,"before.json",&before)?;
    if m.retrieval {write(out,"retrieval-before.json",&retrieval(&state,&holdout,&mut enc,&id,&mut sem)?)?;}
    let mut activated=false;
    let mut provider_errors=Vec::new();
    for (i,stage) in m.stages.iter().enumerate(){
        let feedback:Vec<Example>=read(&stage.feedback)?;let validation:Vec<Example>=match &stage.validation {Some(p)=>read(p)?,None=>vec![]};
        anyhow::ensure!(!feedback.iter().chain(&validation).any(|x|holdout.iter().any(|h|overlap(x,h))),"holdout group or pair leaked into feedback/validation");
        state.record_batch(feedback)?;
        let mut cfg:LearningConfig=read(&stage.config)?;
        if let Some(pc)=&mut cfg.projection {pc.encoder_id=id.clone();}
        let report=state.retrain(&cfg,&validation,LearningServices{knowledge:knowledge.as_mut().map(|x|x.as_mut() as &mut dyn KnowledgeProvider),semantic:sem.as_mut().map(|x|x as &mut dyn SemanticProvider),encoder:enc.as_mut().map(|x|x.as_mut() as &mut dyn Embedder)})?;
        activated|=report.status=="activated";
        provider_errors.extend(report.provider_errors.iter().cloned());
        write(out,&format!("stage-{}-training.json",i+1),&report)?;
        write(out,&format!("stage-{}-holdout.json",i+1),&measure(&state,&holdout,&mut sem)?)?;
    }
    if m.retrieval {write(out,"retrieval-after.json",&retrieval(&state,&holdout,&mut enc,&id,&mut sem)?)?;if let Some(model)=enc.as_mut(){write(out,"projection-holdout.json",&state.check_projection(&id,&holdout,model.as_mut())?)?;}}
    let online=measure(&state,&holdout,&mut sem)?;write(out,"online.json",&online)?;
    let stats=sem.as_ref().map(|s|s.stats());
    let offline_before=measure(&state,&holdout,&mut None)?;
    write(out,"state.json",&state)?;drop(knowledge);drop(sem);drop(enc);
    let reloaded:MappingState=serde_json::from_slice(&fs::read(out.join("state.json"))?)?;
    let offline=measure(&reloaded,&holdout,&mut None)?;write(out,"offline.json",&offline)?;
    anyhow::ensure!(offline==offline_before,"save/reload changed offline predictions");
    if activated {let mut previous=reloaded.clone();previous.rollback()?;write(out,"rollback.json",&measure(&previous,&holdout,&mut None)?)?;}
    let perfect=offline["correct"].as_u64()==Some(holdout.len() as u64);
    write(out,"summary.json",&json!({"execution":if provider_errors.is_empty(){"completed"}else{"degraded"},"provider_errors":provider_errors,"strict":m.strict,"quality_perfect":perfect,"before_correct":before["correct"],"offline_correct":offline["correct"],"online_suggested_correct":online["suggested_correct"],"total":holdout.len(),"unsafe_matches":offline["unsafe_matches"],"unsafe_suggestions":online["unsafe_suggestions"],"coverage":offline["coverage"],"selective_accuracy":offline["selective_accuracy"],"activated":activated,"save_reload":true,"semantic_cache_calls_hits":stats}))?;
    anyhow::ensure!(provider_errors.is_empty(),"knowledge inference failed; deterministic results preserved");
    anyhow::ensure!(!m.strict||perfect,"strict holdout regression");Ok(())
}

/// Independent diagnostic against the retained v4 relation corpus. The economic
/// context is intentionally not expanded using test labels or test vocabulary.
pub fn reference(path:&str)->Result<()> { reference_with_plan(path,None) }
pub fn reference_with_plan(path:&str,plan:Option<&str>)->Result<()> {
    #[derive(Deserialize)]
    struct Row {left:String,right:String,label:String,lang:String,split:String}
    let rows:Vec<Row>=read(path)?;
    let ctx:MatchingContext=if let Some(p)=plan {let p:CompiledPlan=read(p)?;p.validate()?;p.context}else{read("fixtures/economic.json")?};
    let state=MappingState::new(ctx)?;
    let mut sem=semantic()?;
    let mut counts:BTreeMap<String,[usize;2]>=BTreeMap::new();
    let mut suggested=0;let mut unsafe_matches=0;let mut details=vec![];
    let mut excluded:BTreeMap<String,usize>=BTreeMap::new();
    let mut total=0;let mut correct=0;
    for (i,row) in rows.into_iter().enumerate().filter(|(_,r)|r.split=="test") {
        let expected=match row.label.as_str(){"EQUIVALENT"=>Relation::Equivalent,"LEFT_NARROWER"=>Relation::LeftNarrower,"LEFT_BROADER"=>Relation::LeftBroader,"OVERLAP"=>Relation::Overlap,"CONFLICT"=>Relation::Conflict,"UNCERTAIN"=>Relation::Uncertain,_=>{*excluded.entry(row.label).or_default()+=1;continue;}};
        let record=|side:&str,text:String|Record{id:format!("{i}-{side}"),fields:BTreeMap::from([("text".into(),FieldValue::Text(text))])};
        let result=state.evaluate(&record("l",row.left),&record("r",row.right),sem.as_mut().map(|p|p as &mut dyn SemanticProvider))?;
        let proposal=result.model_assessment.as_ref().map(|m|m.relation).unwrap_or(result.relation);
        suggested+=(proposal==expected) as usize;unsafe_matches+=(result.decision==Decision::Match&&expected!=Relation::Equivalent) as usize;
        details.push(json!({"expected":expected,"language":row.lang,"result":result}));
        let ok=(result.relation==expected) as usize;total+=1;correct+=ok;
        for key in [format!("label:{}",row.label),format!("language:{}",row.lang)] {let c=counts.entry(key).or_default();c[0]+=1;c[1]+=ok;}
    }
    print(&json!({"scope":"v4 test split, relation classification; simulation only", "total":total,"correct":correct,"model_relation_correct":suggested,"unsafe_matches":unsafe_matches,"rows":details,"excluded_unsupported_labels":excluded,"counts_total_correct":counts}))
}

/// Synthetic scale probe of the real CandidateIndex (not a claim of linguistic quality).
pub fn scale(size:usize,queries:usize)->Result<()> {
    use std::time::Instant;
    anyhow::ensure!(size>0&&queries>0&&size<=1_000_000&&queries<=10_000,"invalid scale parameters");
    let ctx:MatchingContext=serde_json::from_value(json!({"description":"synthetic scale probe","semantic":{"id":"scale","dimensions":[{"id":"code","kind":"exact","policy":"equal","required":true}]},"left":[{"name":"code"},{"name":"name"}],"right":[{"name":"code"},{"name":"name"}],"bindings":[{"dimension":"code","left":["code"],"right":["code"]}]}))?;
    let state=MappingState::new(ctx)?;
    let record=|i:usize,side:&str|Record{id:format!("{side}-{i}"),fields:BTreeMap::from([("code".into(),FieldValue::Integer(i as i64)),("name".into(),FieldValue::Text(format!("{} {i}",if i%2==0{"Natural gas delivery"}else{"Поставка природного газа"})))])};
    let mut enc=commands::encoder()?;
    let id=std::env::var("ENCODER_ID").or_else(|_|std::env::var("ENCODER")).unwrap_or_default();
    let records=(0..size).map(|i|record(i,"right")).collect();
    let start=Instant::now();let index=CandidateIndex::build(records,enc.as_mut().map(|m|(id.as_str(),m.as_mut() as &mut dyn Embedder)))?;let build_ms=start.elapsed().as_secs_f64()*1000.;
    let mut durations=Vec::new();let mut hit1=0;let mut hit5=0;
    for j in 0..queries {let i=((j as u64*7919)%size as u64) as usize;let q=record(i,"left");let expected=format!("right-{i}");let start=Instant::now();let candidates=index.search(&state,&q,5,enc.as_mut().map(|m|(id.as_str(),m.as_mut() as &mut dyn Embedder)),None)?;durations.push(start.elapsed().as_secs_f64()*1000.);hit1+=candidates.first().is_some_and(|c|c.result.right.id==expected) as usize;hit5+=candidates.iter().take(5).any(|c|c.result.right.id==expected) as usize;}
    durations.sort_by(f64::total_cmp);
    let pct=|p:f64|durations[((p*durations.len() as f64).ceil() as usize).saturating_sub(1).min(durations.len()-1)];
    let peak=fs::read_to_string("/proc/self/status").ok().and_then(|s|s.lines().find(|l|l.starts_with("VmHWM:")).and_then(|l|l.split_whitespace().nth(1)).and_then(|v|v.parse::<u64>().ok()));
    print(&json!({"scope":"synthetic exact-code records; full-scan CandidateIndex","size":size,"queries":queries,"encoder":id,"build_ms":build_ms,"query_p50_ms":pct(0.50),"query_p95_ms":pct(0.95),"hits_at_1":hit1,"hits_at_5":hit5,"process_peak_rss_kib":peak}))
}

/// Explicitly counterfactual evaluation: an unapproved plan is never activated for production.
pub fn benchmark_plan(plan:&str, holdout:&str)->Result<()> {
    let plan:CompiledPlan=read(plan)?;
    plan.validate()?;
    let state=MappingState::new(plan.context)?;
    let checks:Vec<Example>=read(holdout)?;
    anyhow::ensure!(!checks.is_empty(),"empty holdout");
    let mut sem=semantic()?;
    let mut result=measure(&state,&checks,&mut sem)?;
    result["simulation_only"]=json!(true);
    print(&result)
}

/// Intent evaluation is a counterfactual only. No approved state is written.
pub fn benchmark_intent(plan_path:&str,holdout:&str)->Result<()> {
    let plan:IntentPlan=read(plan_path)?;plan.validate()?;
    let state=MappingState::new(plan.compiled.context.clone())?;
    let checks:Vec<Example>=read(holdout)?;anyhow::ensure!(!checks.is_empty(),"empty holdout");
    let mut sem=semantic()?;
    let mut comparator:Option<Box<dyn AttributeComparator>>=match std::env::var("OPEN_COMPARATOR").unwrap_or_default().as_str(){
        ""=>None,
        #[cfg(feature="gliclass")]
        "gliclass"=>Some(Box::new(models::Gliclass::open(Path::new(&std::env::var("GLICLASS_DIR")?))?)),
        x=>bail!("unsupported open comparator {x}"),
    };
    let mut rows=vec![];
    let mut counts:BTreeMap<String,BTreeMap<String,usize>>=BTreeMap::new();
    let mut assessments:BTreeMap<(String,String),Decision>=BTreeMap::new();
    for e in &checks {
        let (r,a)=plan.evaluate(&state,&e.left,&e.right,sem.as_mut().map(|p|p as &mut dyn SemanticProvider),comparator.as_mut().map(|x|x.as_mut() as &mut dyn AttributeComparator))?;
        let m=counts.entry(format!("{:?}",e.expected).to_lowercase()).or_default();
        *m.entry("total".into()).or_default()+=1;
        *m.entry(format!("{:?}",a.suggested_decision).to_lowercase()).or_default()+=1;
        assessments.insert((e.left.id.clone(),e.right.id.clone()),a.suggested_decision);
        rows.push(json!({"group":e.group,"language":language(e),"expected":e.expected,"result":r,"intent_assessment":a}));
    }
    // Independently exercise candidate selection and ranking, with hard negatives in the pool.
    let mut enc=commands::encoder()?;let id=std::env::var("ENCODER_ID").or_else(|_|std::env::var("ENCODER")).unwrap_or_default();
    let mut retrieval_rows=vec![];
    let mut hit1=0;let mut hitk=0;let mut eligible=0;let mut false_top=0;
    let groups:BTreeSet<_>=if std::env::var("INTENT_PAIR_ONLY").ok().as_deref()==Some("1"){BTreeSet::new()}else{checks.iter().map(|e|e.group.clone()).collect()};
    for group in groups {
        let members=checks.iter().filter(|e|e.group==group).collect::<Vec<_>>();
        let left=&members[0].left;
        anyhow::ensure!(members.iter().all(|e|&e.left==left),"group contains multiple left records");
        let right=members.iter().map(|e|(e.right.id.clone(),e.right.clone())).collect::<BTreeMap<_,_>>();
        let expected=members.iter().filter(|e|e.expected==Decision::Match).map(|e|e.right.id.clone()).collect::<BTreeSet<_>>();
        let negative=members.iter().filter(|e|e.expected==Decision::Reject).map(|e|e.right.id.clone()).collect::<BTreeSet<_>>();
        let index=CandidateIndex::build(right.into_values().collect(),enc.as_mut().map(|m|(id.as_str(),m.as_mut() as &mut dyn Embedder)))?;
        // Use the pair assessments for reranking only after the retrieval stage has selected candidates.
        let mut candidates=index.search(&state,left,plan.top_k,enc.as_mut().map(|m|(id.as_str(),m.as_mut() as &mut dyn Embedder)),None)?;
        let rank=|c:&Candidate| match assessments.get(&(left.id.clone(),c.result.right.id.clone())) {Some(Decision::Match)=>0,Some(Decision::Reject)=>2,_=>1};
        candidates.sort_by(|a,b|rank(a).cmp(&rank(b)).then(b.score.total_cmp(&a.score)).then(a.result.right.id.cmp(&b.result.right.id)));
        // A rejected candidate is excluded; REVIEW is still visible to the reviewer.
        let retained=candidates.iter().filter(|c|rank(c)!=2).collect::<Vec<_>>();
        if !expected.is_empty(){eligible+=1;hit1+=retained.first().is_some_and(|c|expected.contains(&c.result.right.id)) as usize;hitk+=retained.iter().any(|c|expected.contains(&c.result.right.id)) as usize;}
        false_top+=retained.first().is_some_and(|c|negative.contains(&c.result.right.id)) as usize;
        retrieval_rows.push(json!({"group":group,"expected":expected,"negative":negative,"candidates":candidates.iter().map(|c|json!({"id":c.result.right.id,"score":c.score,"suggested":assessments.get(&(left.id.clone(),c.result.right.id.clone())),"filtered":rank(c)==2})).collect::<Vec<_>>()}));
    }
    let count=|expected:&str,decision:&str|counts.get(expected).and_then(|x|x.get(decision)).copied().unwrap_or(0);
    let correct=count("match","match")+count("reject","reject")+count("review","review");
    let unsafe_suggestions=count("reject","match")+count("review","match");
    let false_reject=count("match","reject");
    let raw_correct=rows.iter().filter(|r|r["expected"]==r["result"]["decision"]).count();
    let raw_unsafe=rows.iter().filter(|r|r["expected"]!="match"&&r["result"]["decision"]=="match").count();
    print(&json!({"simulation_only":true,"total":checks.len(),"correct":raw_correct,"unsafe_matches":raw_unsafe,"suggested_correct":correct,"unsafe_suggestions":unsafe_suggestions,"false_rejects":false_reject,"hard_negative_total":count("reject","total"),"hard_negative_rejected":count("reject","reject"),"hard_negative_review":count("reject","review"),"hard_negative_false_match":count("reject","match"),"review_expected":count("review","total"),"review_correct":count("review","review"),"review_rejected":count("review","reject"),"positive_total":count("match","total"),"positive_matched":count("match","match"),"confusion":counts,"top_k":plan.top_k,"retrieval":{"queries_with_positive":eligible,"hits_at_1_after_filter":hit1,"hits_at_k_after_filter":hitk,"negative_top1_after_filter":false_top,"rows":retrieval_rows},"rows":rows}))
}
