use super::*;
use serde::{Deserialize,Serialize};
use serde_json::json;
use std::{collections::{BTreeMap,BTreeSet},time::Instant};

#[derive(Clone,Deserialize,Serialize)]
struct Case {id:String,group:String,split:String,domain:String,condition:String,left:String,right:String,expected:Decision,lang:String,#[serde(default)] switch_id:Option<String>,#[serde(default)] critical:String,#[serde(default)] slice:String}
#[derive(Deserialize)]
struct Suite {cases:Vec<Case>}
fn ns(t:Instant)->u64{t.elapsed().as_nanos() as u64}

#[cfg(feature="onnx")]
pub(crate) enum Scorer { Vector(ConditionalEncoder,ConditionalMethod), Reranker(models::QwenConditionalReranker,BTreeMap<(String,String,String,bool),f64>,PerformanceCounters), Lexical(PerformanceCounters) }
#[cfg(feature="onnx")]
impl Scorer {
    fn score(&mut self,r:&Case)->Result<f64>{self.score_text(&r.left,&r.right,&r.condition,false)}
    pub(crate) fn score_text(&mut self,left:&str,right:&str,condition:&str,directed:bool)->Result<f64>{match self {
        Self::Vector(m,method)=>m.score(*method,left,right,condition),
        Self::Lexical(c)=>{let t=Instant::now();let s=fuzzy(left,right) as f64;c.record("fuzzy",1,t,true);Ok(s)},
        Self::Reranker(m,cache,c)=>{let k=(condition.to_owned(),left.to_owned(),right.to_owned(),directed);let t=Instant::now();if let Some(&s)=cache.get(&k){c.cross_cache_hits+=1;c.record("pair_cache_lookup",1,t,true);return Ok(s)}c.cross_cache_misses+=1;c.record("pair_cache_lookup",1,t,true);let t=Instant::now();let n=m.native_inference_calls();let b=if directed{m.score_directed(left,right,condition)}else{m.score(left,right,condition).and_then(|x|m.score(right,left,condition).map(|y|x.min(y)))};*c.native_inference_calls.get_or_insert(0)+=m.native_inference_calls()-n;c.record(if directed{"reranker_directed"}else{"reranker_bidirectional"},1,t,b.is_ok());let s=b?;if cache.len()>=20000{cache.clear();}cache.insert(k,s);Ok(s)}
    }}
    pub(crate) fn counters(&self)->PerformanceCounters{match self{Self::Vector(m,_)=>m.counters.clone(),Self::Reranker(_,_,c)|Self::Lexical(c)=>c.clone()}}
    pub(crate) fn reset(&mut self,clear:bool){match self{Self::Vector(m,_)=>{if clear{m.clear_cache()}m.reset_counters();},Self::Reranker(_,cache,c)=>{if clear{cache.clear()}*c=PerformanceCounters::default();c.native_inference_calls=Some(0)},Self::Lexical(c)=>*c=PerformanceCounters::default()}}
    pub(crate) fn vector_bytes(&self)->usize{match self{Self::Vector(m,_)=>m.cache_bytes(),Self::Reranker(_,m,_)=>m.len()*8,Self::Lexical(_)=>0}}
}
#[cfg(feature="onnx")]
pub(crate) fn load(approach:&str)->Result<Scorer>{
    let threads=std::env::var("THREADS").unwrap_or_else(|_|"4".into()).parse()?;
    Ok(match approach {
        "fuzzy"=>Scorer::Lexical(Default::default()),
        "model2vec"|"frida"=>{let enc=commands::encoder()?.context("baseline encoder not configured")?;Scorer::Vector(ConditionalEncoder::new(enc,20000)?,ConditionalMethod::Plain)},
        "qwen-reranker"=>Scorer::Reranker(models::QwenConditionalReranker::open(Path::new(&std::env::var("QWEN_RERANKER_DIR")?),threads)?,BTreeMap::new(),Default::default()),
        "qwen-plain"|"qwen-instruct"|"case-sentence"|"case-condition"=>{let method=match approach{"qwen-plain"=>ConditionalMethod::Plain,"qwen-instruct"=>ConditionalMethod::Instruction,"case-sentence"=>ConditionalMethod::CaseSentence,_=>ConditionalMethod::CaseCondition};Scorer::Vector(ConditionalEncoder::new(Box::new(models::QwenRawEmbedding::open(Path::new(&std::env::var("QWEN_EMBED_DIR")?),threads)?),20000)?,method)},
        _=>bail!("unknown conditional approach {approach}")
    })
}
#[cfg(feature="onnx")]
pub fn run(suite:&str,approach:&str,out:&str)->Result<()> {
    let suite:Suite=read(suite)?;let out=Path::new(out);fs::create_dir_all(out)?;
    let mut groups=BTreeMap::new();let mut pairs=BTreeMap::new();let mut ids=BTreeSet::new();
    for r in &suite.cases{anyhow::ensure!(matches!(r.split.as_str(),"validation"|"test")&&ids.insert(&r.id),"invalid split or duplicate id");if let Some(old)=groups.insert(&r.group,&r.split){anyhow::ensure!(old==&r.split,"group leakage")}let mut key=[normalized(&r.left),normalized(&r.right)];key.sort();if let Some(old)=pairs.insert(key,&r.split){anyhow::ensure!(old==&r.split,"pair leakage")}}
    let start=Instant::now();
    let mut scorer=load(approach)?;
    let load_ns=ns(start);
    let mut validation=vec![];let t=Instant::now();scorer.reset(true);
    for r in suite.cases.iter().filter(|r|r.split=="validation"){validation.push((scorer.score(r)?,r.expected));}
    let thresholds=ConditionalThresholds::fit(&validation)?;let validation_ns=ns(t);let validation_counters=scorer.counters();
    fs::write(out.join("thresholds.json"),serde_json::to_vec_pretty(&thresholds)?)?;
    let mut phases=vec![];
    for phase in ["cold","warm"]{scorer.reset(phase=="cold");let start=Instant::now();let mut predictions=vec![];let mut latency=vec![];
        for (i,r) in suite.cases.iter().filter(|r|r.split=="test").enumerate(){if i%25==0{eprintln!("{approach}/{phase}: {i}");}let t=Instant::now();let score=scorer.score(r)?;let predicted=thresholds.decide(score);latency.push(ns(t));let mut v=serde_json::to_value(r)?;v["score"]=json!(score);v["predicted"]=json!(predicted);predictions.push(v);}
        let wall_ns=ns(start);let counters=scorer.counters();fs::write(out.join(format!("{phase}.json")),serde_json::to_vec(&predictions)?)?;phases.push(json!({"phase":phase,"wall_ns":wall_ns,"pairs":predictions.len(),"latency_ns":latency,"counters":counters,"cache_vector_bytes":scorer.vector_bytes()}));
    }
    print(&json!({"approach":approach,"model_load_ns":load_ns,"validation_ns":validation_ns,"validation_count":validation.len(),"validation_counters":validation_counters,"thresholds":thresholds,"phases":phases}))
}
#[cfg(not(feature="onnx"))]
pub fn run(_: &str,_:&str,_:&str)->Result<()>{bail!("conditional benchmark requires onnx feature")}
