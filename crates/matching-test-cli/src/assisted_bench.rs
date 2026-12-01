use super::*;
use serde::Deserialize;
use serde_json::json;
use std::time::Instant;
use std::{io::Write,process::{Command,Stdio}};
struct BenchHostLlm { model:String, script:String }
impl LlmProvider for BenchHostLlm {
    fn identity(&self)->&str{&self.model}
    fn rank(&mut self,req:&LlmRankRequest)->Result<LlmRankResponse>{
        let payload=serde_json::to_vec(req)?;
        let mut child=Command::new("python3").arg(&self.script).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn()?;
        let written=child.stdin.take().ok_or_else(||anyhow::anyhow!("missing child stdin"))?.write_all(&payload);
        if let Err(e)=written{let _=child.kill();let _=child.wait();return Err(e.into())}
        let out=child.wait_with_output()?;anyhow::ensure!(out.status.success()&&out.stdout.len()<=1_048_576,"host LLM failure");
        Ok(serde_json::from_slice(&out.stdout)?)
    }
}
fn rank_with(matcher:&PreparedMatcher,shortlist:&Shortlist<'_>,options:SearchOptions,scorer:Option<&mut dyn ContextScorer>,session:&mut LlmEnhancementSession,provider:&mut Option<BenchHostLlm>)->Result<RankingResult>{
    match provider.as_mut(){Some(p)=>matcher.rank_enhanced(shortlist,options,scorer,session,Some(p)),None=>matcher.rank(shortlist,options,scorer)}
}
#[derive(Deserialize)]
struct Query {left:Record,expected_ids:Vec<String>,#[serde(default)] dangerous_ids:Vec<String>}
#[derive(Deserialize)]
struct Suite {plan:AssistedPlan,right:Vec<Record>,snapshot:ReferenceSnapshot,queries:Vec<Query>,#[serde(default)] scale:usize}
fn ns(t:Instant)->u64{t.elapsed().as_nanos() as u64}
pub fn run(path:&str,approach:&str)->Result<()>{
    let mut s:Suite=read(path)?;
    let requested=approach;
    let enhanced=approach.ends_with("-llm");
    let approach=approach.strip_suffix("-llm").unwrap_or(approach);
    let mut provider=if enhanced {
        anyhow::ensure!(std::env::var("ASSISTED_LLM_RANK").ok().as_deref()==Some("1"),"explicit synthetic LLM opt-in required");
        Some(BenchHostLlm{model:std::env::var("COMPILER_MODEL")?,script:std::env::var("ASSISTED_LLM_SCRIPT")?})
    }else{None};
    let policy=LlmEnhancementPolicy{allow_record_disclosure:enhanced,max_calls:if enhanced{std::env::var("ASSISTED_LLM_MAX_CALLS").unwrap_or_else(|_|"20".into()).parse()?}else{0},..Default::default()};
    let mut session=LlmEnhancementSession::new(policy)?;
    // Scale fixture expands nonmatching distinct IDs and unknown literal codes, not copies of gold.
    if s.scale>0 {anyhow::ensure!(s.right.len()<=s.scale,"scale smaller than fixture");let f=s.plan.request.intent.right_schema[0].name.clone();let gold=std::mem::take(&mut s.right);for i in gold.len()..s.scale{let mut fields=std::collections::BTreeMap::new();fields.insert(f.clone(),FieldValue::Text(format!("Synthetic reference object {i:06} / Каталожная позиция {i:06}")));s.right.push(Record{id:format!("scale-{i:06}"),fields});}s.right.extend(gold);}
    anyhow::ensure!(matches!(approach,"deterministic"|"fuzzy"|"jw-with-constraints"|"frida"|"frida-case"|"frida-reranker"|"frida-gliner"|"frida-gliclass"|"frida-gliner-gliclass"),"unknown assisted approach");
    let options=SearchOptions{use_lexical:approach!="deterministic",jaro_winkler:approach=="jw-with-constraints",..Default::default()};
    let start=Instant::now();
    #[cfg(feature="onnx")]
    let mut encoder:Option<Box<dyn Embedder>>=if approach.starts_with("frida"){Some(Box::new(models::Frida::open(Path::new(&std::env::var("FRIDA_DIR")?),std::env::var("THREADS").unwrap_or_else(|_|"4".into()).parse()?)?))}else{None};
    #[cfg(not(feature="onnx"))]
    let mut encoder:Option<Box<dyn Embedder>>={anyhow::ensure!(!approach.starts_with("frida"),"onnx required");None};
    #[cfg(feature="onnx")]
    let mut scorer=match approach{"frida-case"=>Some(conditional_bench::load("case-sentence")?),"frida-reranker"=>Some(conditional_bench::load("qwen-reranker")?),_=>None};
    let mut attribute_scorer=load_attributes(approach)?;
    let model_load_ns=ns(start);let start=Instant::now();
    let enc=encoder.as_mut().map(|m|("frida",m.as_mut() as &mut dyn Embedder));let matcher=PreparedMatcher::prepare(s.plan,s.right,s.snapshot,enc)?;let build_ns=ns(start);
    let mut rows=vec![];for q in s.queries{let start=Instant::now();let enc=encoder.as_mut().map(|m|("frida",m.as_mut() as &mut dyn Embedder));let retrieved=matcher.retrieve(&q.left,options,enc)?;let retrieval_ns=ns(start);let start=Instant::now();
        #[cfg(feature="onnx")]
        let ranked=if let Some(m)=scorer.as_mut(){let mut adapter=|l:&str,r:&str,c:&str,d:bool|{let x=m.score_text(l,r,c,d)?;Ok(if approach=="frida-case" {(x+1.)/2.}else{x})};rank_with(&matcher,&retrieved,options,Some(&mut adapter),&mut session,&mut provider)?}else if let Some(m)=attribute_scorer.as_mut(){rank_with(&matcher,&retrieved,options,Some(m),&mut session,&mut provider)?}else{rank_with(&matcher,&retrieved,options,None,&mut session,&mut provider)?};
        #[cfg(not(feature="onnx"))]
        let ranked=rank_with(&matcher,&retrieved,options,None,&mut session,&mut provider)?;
        let ranking_ns=ns(start);rows.push(json!({"left":q.left,"expected_ids":q.expected_ids,"dangerous_ids":q.dangerous_ids,"retrieval":retrieved.result(),"ranking":ranked,"retrieval_ns":retrieval_ns,"ranking_ns":ranking_ns}));
    }
    #[cfg(feature="onnx")]let counters=scorer.as_ref().map(|m|m.counters());
    #[cfg(not(feature="onnx"))]let counters:Option<PerformanceCounters>=None;
    print(&json!({"approach":requested,"options":options,"llm_calls":session.calls(),"llm_model":provider.as_ref().map(|p|&p.model),"llm_weight":if enhanced{Some(policy.weight)}else{None},"llm_max_calls":policy.max_calls,"llm_max_candidates":policy.max_candidates,"llm_max_request_bytes":policy.max_request_bytes,"model_load_ns":model_load_ns,"index_build_ns":build_ns,"retrieval_native_calls":encoder.as_ref().and_then(|m|m.native_inference_calls()),"ranking_counters":counters,"predictions":rows}))
}

fn load_attributes(approach:&str)->Result<Option<ExtractedAttributeScorer>>{
    if !matches!(approach,"frida-gliner"|"frida-gliclass"|"frida-gliner-gliclass"){return Ok(None)}
    let extract=matches!(approach,"frida-gliner"|"frida-gliner-gliclass");let classify=matches!(approach,"frida-gliclass"|"frida-gliner-gliclass");
    #[cfg(feature="gliner")]let extractor:Option<Box<dyn SemanticProvider>>=if extract{Some(Box::new(CachedSemanticProvider::new(models::Gliner::open(Path::new(&std::env::var("GLINER_DIR")?))?,20000)))}else{None};
    #[cfg(not(feature="gliner"))]let extractor:Option<Box<dyn SemanticProvider>>={anyhow::ensure!(!extract,"GLiNER feature required");None};
    #[cfg(feature="gliclass")]let comparator:Option<Box<dyn AttributeComparator>>=if classify{Some(Box::new(models::Gliclass::open(Path::new(&std::env::var("GLICLASS_DIR")?))?))}else{None};
    #[cfg(not(feature="gliclass"))]let comparator:Option<Box<dyn AttributeComparator>>={anyhow::ensure!(!classify,"GLiClass feature required");None};
    Ok(Some(ExtractedAttributeScorer{extractor,comparator,min_confidence:0.7}))
}
