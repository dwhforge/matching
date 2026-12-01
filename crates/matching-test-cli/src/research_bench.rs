use super::*;
use serde::Deserialize;
use serde_json::{json,Value};
use std::{collections::{BTreeSet,BTreeMap},time::Instant};
#[derive(Clone,Deserialize)]
struct Case { #[serde(flatten)] pair:PairInput, group:String, #[serde(default)] domain:String, #[serde(default)] contrast:String, #[serde(default)] critical:String, #[serde(default)] lang:String }
#[derive(Deserialize)]
struct Dataset { intent_id:String, train:Vec<Case>, validation:Vec<Case>, feedback:Vec<Case>, tests:std::collections::BTreeMap<String,Vec<Case>> }
fn pairs(rows:&[Case])->Vec<PairInput>{rows.iter().map(|r|r.pair.clone()).collect()}
fn measure(m:&mut PairMatcher,rows:&[Case],out:&Path,name:&str)->Result<Value>{
    m.reset_counters();let start=Instant::now();let p=pairs(rows);let features=m.prepare(&p)?;let mut preds=vec![];let mut latencies=vec![];
    for (r,f) in rows.iter().zip(&features){let t=Instant::now();let s=m.score(f)?;let d=m.decide(s);latencies.push(t.elapsed().as_nanos() as u64);preds.push(json!({"group":r.group,"domain":r.domain,"contrast":r.contrast,"critical":r.critical,"lang":r.lang,"left":r.pair.left,"right":r.pair.right,"expected":r.pair.expected,"predicted":d,"scores":s}));}
    let wall=start.elapsed().as_nanos() as u64;let counters=m.snapshot();fs::write(out.join(format!("{name}.json")),serde_json::to_vec(&preds)?)?;
    Ok(json!({"phase":name,"wall_ns":wall,"pairs":rows.len(),"counters":counters,"score_decision_latency_ns":latencies,"cache_vector_bytes":m.cache_vector_bytes(),"predictions":format!("{name}.json")}))
}
fn fit_cal(m:&mut PairMatcher,train:&[Case],val:&[Case],epochs:usize)->Result<Value>{m.reset_counters();let start=Instant::now();if !matches!(m.state.approach,PairApproach::Fuzzy|PairApproach::Cosine|PairApproach::CrossEncoder){let p=pairs(train);let f=m.prepare(&p)?;m.fit(&p,&f,epochs)?;}let v=pairs(val);let vf=m.prepare(&v)?;m.calibrate(&v,&vf)?;Ok(json!({"wall_ns":start.elapsed().as_nanos() as u64,"counters":m.snapshot(),"train_pairs":if matches!(m.state.approach,PairApproach::Fuzzy|PairApproach::Cosine|PairApproach::CrossEncoder){0}else{train.len()},"calibration_pairs":val.len(),"thresholds":m.state.thresholds}))}
pub fn run(dataset:&str,approach:&str,out:&str)->Result<()> {
    let d:Dataset=read(dataset)?;let out=Path::new(out);fs::create_dir_all(out)?;
    let a:PairApproach=serde_json::from_value(json!(approach))?;let t=Instant::now();let enc=commands::encoder()?;let load_ns=t.elapsed().as_nanos() as u64;
    let id=std::env::var("ENCODER_ID").ok();let mut m=PairMatcher::new(a,d.intent_id,id,enc)?;
    let cross_load_ns:Option<u64>=if a==PairApproach::CrossEncoder{
        #[cfg(feature="onnx")] {let t=Instant::now();let model=models::MmarcoCrossEncoder::open(Path::new(&std::env::var("CROSS_DIR")?),std::env::var("THREADS").unwrap_or_else(|_|"4".into()).parse()?)?;m.attach_cross(std::env::var("CROSS_ID")?,Box::new(model))?;Some(t.elapsed().as_nanos() as u64)}
        #[cfg(not(feature="onnx"))] {bail!("cross encoder requires onnx feature")}
    }else{None};
    // Explicit partition isolation: group and unordered exact pair disjoint across training, validation, feedback and tests.
    let mut groups=BTreeSet::new();let mut keys=BTreeSet::new();for rows in [&d.train,&d.validation,&d.feedback].into_iter().chain(d.tests.values()){
        let gs=rows.iter().map(|r|r.group.as_str()).collect::<BTreeSet<_>>();let ks=rows.iter().map(|r|{let a=normalized(&r.pair.left);let b=normalized(&r.pair.right);if a<=b{(a,b)}else{(b,a)}}).collect::<BTreeSet<_>>();
        anyhow::ensure!(groups.is_disjoint(&gs)&&keys.is_disjoint(&ks),"partition overlap; see prepared dataset");groups.extend(gs);keys.extend(ks);
    }
    let epochs=std::env::var("RESEARCH_EPOCHS").unwrap_or_else(|_|"30".into()).parse()?;
    let mut phases=vec![];let fit=fit_cal(&mut m,&d.train,&d.validation,epochs)?;
    fs::write(out.join("state.json"),serde_json::to_vec_pretty(&m.state)?)?;
    for (name,rows) in &d.tests{eprintln!("  {name}: {} pairs",rows.len());m.clear_cache();phases.push(measure(&mut m,rows,out,&format!("{name}-cold"))?);phases.push(measure(&mut m,rows,out,&format!("{name}-warm"))?);}
    let state:PairModelState=read(out.join("state.json").to_str().context("path")?)?;m.restore(state)?;
    if let Some(rows)=d.tests.values().next(){let original:Vec<Value>=read(out.join(format!("{}-warm.json",d.tests.keys().next().unwrap())).to_str().context("path")?)?;let verify=measure(&mut m,rows,out,"reload")?;let restored:Vec<Value>=read(out.join("reload.json").to_str().context("path")?)?;anyhow::ensure!(original.len()==restored.len()&&original.iter().zip(&restored).all(|(a,b)|a["predicted"]==b["predicted"]&&["matching","rejecting"].iter().all(|k|(a["scores"][*k].as_f64().unwrap_or(-1.)-b["scores"][*k].as_f64().unwrap_or(-2.)).abs()<1e-9)),"reloaded prediction mismatch");phases.push(verify);}
    let mut retrieval=vec![];for (name,rows) in &d.tests{if name!="reference"&&name!="adapt_test"{retrieval.push(retrieve(&mut m,rows,name)?);}}
    let mut curve=vec![];if !matches!(a,PairApproach::Fuzzy|PairApproach::Cosine|PairApproach::CrossEncoder){if let Some(rows)=d.tests.get("adapt_test"){
        let budgets=[0,10,25,50,100,250,500];for n in budgets{if n>d.feedback.len(){continue} eprintln!("  feedback {n}");let mut training=d.train.clone();training.extend(d.feedback.iter().take(n).cloned());let learning=fit_cal(&mut m,&training,&d.validation,epochs)?;let phase=measure(&mut m,rows,out,&format!("feedback-{n}"))?;curve.push(json!({"feedback":n,"learning":learning,"evaluation":phase}));}
    }}
    print(&json!({"approach":a,"model_load_ns":load_ns,"cross_load_ns":cross_load_ns,"fit":fit,"phases":phases,"learning_curve":curve,"retrieval":retrieval,"state_size_bytes":fs::metadata(out.join("state.json"))?.len()}))
}

fn retrieve(m:&mut PairMatcher,rows:&[Case],name:&str)->Result<Value>{
    let right:Vec<_>=rows.iter().map(|r|r.pair.right.clone()).collect::<BTreeSet<_>>().into_iter().collect();let ids:BTreeMap<_,_>=right.iter().enumerate().map(|(i,t)|(t.clone(),i)).collect();
    let mut queries:BTreeMap<String,BTreeSet<usize>>=BTreeMap::new();for r in rows{if r.pair.expected==Decision::Match{queries.entry(r.pair.left.clone()).or_default().insert(ids[&r.pair.right]);}}
    m.clear_cache();m.reset_counters();let start=Instant::now();let index=ResearchIndex::build(m,right)?;let build_ns=start.elapsed().as_nanos() as u64;let build=m.snapshot();m.reset_counters();let start=Instant::now();let mut raw_latencies=vec![];let mut ranked_latencies=vec![];let mut results=vec![];
    for (left,targets) in &queries{let t=Instant::now();let raw=index.search(m,left,30,false)?;raw_latencies.push(t.elapsed().as_nanos() as u64);results.push(json!({"left":left,"targets":targets,"raw":raw}));}
    let raw_ns=start.elapsed().as_nanos() as u64;let raw_counters=m.snapshot();m.reset_counters();let start=Instant::now();
    for ((left,_),r) in queries.iter().zip(&mut results){let t=Instant::now();let ranked=index.search(m,left,30,true)?;ranked_latencies.push(t.elapsed().as_nanos() as u64);r["ranked"]=json!(ranked);}
    Ok(json!({"phase":format!("retrieval-{name}"),"build_ns":build_ns,"build_counters":build,"raw_ns":raw_ns,"raw_counters":raw_counters,"wall_ns":start.elapsed().as_nanos() as u64,"counters":m.snapshot(),"index_payload_bytes":index.payload_bytes(),"queries":results,"raw_latency_ns":raw_latencies,"ranked_latency_ns":ranked_latencies}))
}
pub fn scale(size:usize,queries:usize)->Result<()>{
    anyhow::ensure!(size>0&&queries>0,"invalid scale");let t=Instant::now();let enc=commands::encoder()?;let load_ns=t.elapsed().as_nanos() as u64;let a=if enc.is_some(){PairApproach::Cosine}else{PairApproach::Fuzzy};let mut m=PairMatcher::new(a,"synthetic-scale".into(),std::env::var("ENCODER_ID").ok(),enc)?;
    let right=(0..size).map(|i|format!("Synthetic catalog item {:08} category {} region {}",i,(i*73)%997,(i*31)%127)).collect::<Vec<_>>();let t=Instant::now();let index=ResearchIndex::build(&mut m,right.clone())?;let build_ns=t.elapsed().as_nanos() as u64;let build=m.snapshot();m.reset_counters();let t=Instant::now();let mut lat=vec![];let mut hits=0;let mut lex=0;let mut dense=0;let mut postings=0;
    for q in 0..queries{let i=q.wrapping_mul(7919)%size;let start=Instant::now();let query=format!("{} query",right[i]);let result=index.search(&mut m,&query,30,false)?;lat.push(start.elapsed().as_nanos() as u64);hits+=result.candidates.iter().any(|x|x.index==i) as usize;lex+=result.lexical_scored;dense+=result.dense_scored;postings+=result.postings_visited;}
    print(&json!({"size":size,"queries":queries,"load_ns":load_ns,"build_ns":build_ns,"build_counters":build,"search_wall_ns":t.elapsed().as_nanos() as u64,"search_counters":m.snapshot(),"latency_ns":lat,"hits_at_30":hits,"lexical_scored":lex,"dense_scored":dense,"postings_visited":postings,"index_payload_bytes":index.payload_bytes()}))
}
