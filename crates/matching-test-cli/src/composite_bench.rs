//! Field-aware diagnostics; fixture labels are never supplied to the matcher at inference.
use super::*;
use serde::{Deserialize,Serialize};
use serde_json::json;
use std::{collections::{BTreeMap,BTreeSet},time::Instant};
#[derive(Clone,Deserialize,Serialize)]
struct Pair {id:String, group:String, split:String, slice:String, plan:String, left:Record, right:Record, expected:Decision, #[serde(default)] relation_truth:Option<Decision>}
#[derive(Deserialize)]
struct AliasRow {namespace:String,alias:String,id:String}
#[derive(Deserialize)]
struct Fact {plan:String,left:Record,right:Record,decision:Decision}
#[derive(Deserialize)]
struct Feedback {fact:Fact, tests:Vec<Pair>}
#[derive(Deserialize)]
struct Panel {id:String,cases:Vec<String>,expected:Decision,target:Option<String>}
#[derive(Deserialize)]
struct Suite {plans:Vec<CompositePlan>,aliases:Vec<AliasRow>,facts:Vec<Fact>,cases:Vec<Pair>,feedback:Vec<Feedback>,panels:Vec<Panel>}
fn ns(t:Instant)->u64{t.elapsed().as_nanos() as u64}
fn save<T:Serialize>(out:&Path,name:&str,value:&T)->Result<()>{fs::write(out.join(name),serde_json::to_vec_pretty(value)?)?;Ok(())}
fn valid(s:&Suite,plans:&BTreeMap<String,&CompositePlan>)->Result<()> {
    anyhow::ensure!(plans.len()==s.plans.len(),"duplicate plan");for p in plans.values(){p.validate()?;}
    let mut ids=BTreeSet::new();let mut groups=BTreeMap::new();let mut keys=BTreeMap::new();
    for p in &s.cases {anyhow::ensure!(ids.insert(&p.id)&&plans.contains_key(&p.plan)&&matches!(p.split.as_str(),"validation"|"test"),"invalid case");if let Some(old)=groups.insert(&p.group,&p.split){anyhow::ensure!(old==&p.split,"group leakage");}let key=serde_json::to_string(&(&p.plan,&p.left.fields,&p.right.fields))?;if let Some(old)=keys.insert(key,&p.split){anyhow::ensure!(old==&p.split,"pair leakage");}}
    for f in s.facts.iter().chain(s.feedback.iter().map(|x|&x.fact)){anyhow::ensure!(plans.contains_key(&f.plan),"invalid fact plan");}
    for f in &s.feedback{for p in &f.tests{anyhow::ensure!(ids.insert(&p.id)&&plans.contains_key(&p.plan),"invalid feedback case");}}
    Ok(())
}
#[cfg(feature="onnx")]
fn raw_score(scorer:&mut Option<conditional_bench::Scorer>,a:&str,b:&str,c:&str,directed:bool)->Result<Option<f64>> {scorer.as_mut().map(|s|s.score_text(a,b,c,directed)).transpose()}
#[cfg(feature="onnx")]
fn evaluate(p:&Pair,plan:&CompositePlan,catalog:&CanonicalCatalog,store:&RelationStore,scorer:&mut Option<conditional_bench::Scorer>,thresholds:&ConditionalThresholds,flat:bool)->Result<CompositeResult>{
    if flat {let directed=plan.predicates.iter().any(|x|matches!(x,CompositePredicate::Relation{..}));let (a,b)=(p.left.retrieval_text(),p.right.retrieval_text());let s=if a.trim().is_empty()||b.trim().is_empty(){None}else{raw_score(scorer,&a,&b,&plan.flat_condition,directed)?};let d=s.map(|x|thresholds.decide(x)).unwrap_or(Decision::Review);return Ok(CompositeResult{decision:d,evidence:vec![CompositeEvidence{predicate:0,decision:d,source:"flat_score".into(),score:s}]});}
    plan.evaluate(&p.left,&p.right,catalog,store,thresholds,|a,b,c,d|raw_score(scorer,a,b,c,d))
}
#[cfg(feature="onnx")]
fn calibrate(s:&Suite,plans:&BTreeMap<String,&CompositePlan>,scorer:&mut Option<conditional_bench::Scorer>,flat:bool)->Result<ConditionalThresholds>{
    let mut rows=vec![];
    // Validation contains separate name-equivalence examples, including both classes and review.
    // Do not calibrate on known relation facts or region mismatches: those are hard evidence.
    for p in s.cases.iter().filter(|p|p.split=="validation") {
        let plan=plans[&p.plan];
        if flat {if let Some(x)=raw_score(scorer,&p.left.retrieval_text(),&p.right.retrieval_text(),&plan.flat_condition,false)?{rows.push((x,p.expected));}}
        else if let Some(CompositePredicate::Semantic{left,right,condition})=plan.predicates.iter().find(|x|matches!(x,CompositePredicate::Semantic{..})) {
            if let (Some(a),Some(b))=(p.left.fields.get(left).and_then(FieldValue::text),p.right.fields.get(right).and_then(FieldValue::text)){if let Some(x)=raw_score(scorer,&a,&b,condition,false)?{rows.push((x,p.expected));}}
        }
    }
    ConditionalThresholds::fit(&rows)
}
#[cfg(feature="onnx")]
pub fn run(suite:&str,approach:&str,out:&str)->Result<()> {
    let s:Suite=read(suite)?;let out=Path::new(out);fs::create_dir_all(out)?;
    let plans:BTreeMap<_,_>=s.plans.iter().map(|p|(p.id.clone(),p)).collect();valid(&s,&plans)?;
    let mut catalog=CanonicalCatalog::default();for a in &s.aliases{catalog.insert(&a.namespace,&a.alias,&a.id)?;}
    let mut store=RelationStore::default();for f in &s.facts{plans[&f.plan].confirm_relation(&f.left,&f.right,&catalog,&mut store,f.decision,"host_fact")?;}
    let start=Instant::now();let mut scorer=if approach=="facts-only"{None}else{Some(conditional_bench::load(approach)?)};let load_ns=ns(start);
    let mut phases=vec![];let mut panels=vec![];
    for flat in [false,true]{if flat&&scorer.is_none(){continue;}let mode=if flat{"flat"}else{"composite"};
        if let Some(m)=&mut scorer{m.reset(true);}let start=Instant::now();let thresholds=calibrate(&s,&plans,&mut scorer,flat)?;let validation_ns=ns(start);let validation_counters=scorer.as_ref().map(|m|m.counters()).unwrap_or_default();save(out,&format!("{mode}-thresholds.json"),&thresholds)?;
        for phase in ["cold","warm"]{if let Some(m)=&mut scorer{m.reset(phase=="cold");}let start=Instant::now();let mut predictions=vec![];let mut latency=vec![];let mut counters=PerformanceCounters::default();
            for p in s.cases.iter().filter(|p|p.split=="test"){let t=Instant::now();let r=evaluate(p,plans[&p.plan],&catalog,&store,&mut scorer,&thresholds,flat)?;latency.push(ns(t));counters.record("pair_evaluation",1,t,true);for e in &r.evidence{let k=counters.stages.entry(format!("evidence_{}",e.source)).or_default();k.calls+=1;k.items+=1;}let mut v=serde_json::to_value(p)?;v["predicted"]=json!(r.decision);v["evidence"]=json!(r.evidence);predictions.push(v);}
            let wall_ns=ns(start);save(out,&format!("{mode}-{phase}.json"),&predictions)?;
            if phase=="cold" {for panel in &s.panels {let mut candidates=vec![];for id in &panel.cases{let row=predictions.iter().find(|p|p["id"].as_str()==Some(id.as_str())).context("missing panel case")?;let target=row["right"]["id"].as_str().context("invalid target id")?.to_owned();let decision:Decision=serde_json::from_value(row["predicted"].clone())?;candidates.push((target,decision));}let resolution=resolve_composite_candidates(&candidates)?;panels.push(json!({"mode":mode,"id":panel.id,"expected":panel.expected,"target":panel.target,"resolution":resolution,"candidates":candidates}));}}
            phases.push(json!({"mode":mode,"phase":phase,"wall_ns":wall_ns,"latency_ns":latency,"counters":counters,"model_counters":scorer.as_ref().map(|m|m.counters()).unwrap_or_default(),"cache_payload_bytes":scorer.as_ref().map(|m|m.vector_bytes()).unwrap_or(0),"validation_ns":validation_ns,"validation_counters":validation_counters}));
        }
    }
    // Confirmations are separate from held-out pair evaluation. Never update from gold test labels.
    let mut feedback=vec![];let mut state=store.clone();
    for f in &s.feedback {let mut before=vec![];for p in &f.tests{before.push(evaluate(p,plans[&p.plan],&catalog,&state,&mut None,&Default::default(),false)?);}
        let t=Instant::now();let x=&f.fact;plans[&x.plan].confirm_relation(&x.left,&x.right,&catalog,&mut state,x.decision,"user_feedback")?;
        let bytes=serde_json::to_vec_pretty(&state)?;fs::write(out.join("feedback-state.json"),&bytes)?;state=serde_json::from_slice(&fs::read(out.join("feedback-state.json"))?)?;
        let update_ns=ns(t);for (p,b) in f.tests.iter().zip(before){let a=evaluate(p,plans[&p.plan],&catalog,&state,&mut None,&Default::default(),false)?;feedback.push(json!({"id":p.id,"slice":p.slice,"expected":p.expected,"before":b,"after":a,"update_and_reload_ns":update_ns}));}
    }
    save(out,"feedback.json",&feedback)?;save(out,"panels.json",&panels)?;
    // Scale check: deterministic region blocking, 100k rows, unresolved rows retained.
    let size=100_000usize;let mut cat=CanonicalCatalog::default();for i in 0..100{cat.insert("scale_left",&format!("Region {i}"),&i.to_string())?;cat.insert("scale_right",&format!("{i:03}"),&i.to_string())?;}
    let make=|id:String,v:String|Record{id,fields:BTreeMap::from([("region".into(),FieldValue::Text(v))])};
    let right=(0..size).map(|i|make(i.to_string(),if i%1000==0{"unknown".into()}else{format!("{:03}",i%100)})).collect::<Vec<_>>();
    let t=Instant::now();let index=CanonicalBlockIndex::build(&right,"region","scale_right",&cat);let build_ns=ns(t);let mut scale=vec![];
    for i in 0..20 {let left=make(i.to_string(),format!("Region {i}"));let t=Instant::now();let got=index.candidates(&left,"region","scale_left",&cat);let latency_ns=ns(t);let expected=(0..size).filter(|j|*j%1000==0||*j%100==i).collect::<Vec<_>>();anyhow::ensure!(got==expected,"blocking lost candidate");scale.push(json!({"query":i,"catalog_size":size,"candidates":got.len(),"latency_ns":latency_ns,"build_ns":build_ns,"parity":true}));}
    let all=index.candidates(&make("unknown".into(),"unknown".into()),"region","scale_left",&cat);anyhow::ensure!(all.len()==size,"unresolved left lost candidates");save(out,"blocking.json",&scale)?;
    print(&json!({"approach":approach,"model_load_ns":load_ns,"phases":phases,"feedback_count":feedback.len(),"unknown_left_candidates":all.len()}))
}
#[cfg(not(feature="onnx"))]
pub fn run(_: &str,_:&str,_:&str)->Result<()>{bail!("composite benchmark requires onnx feature")}
