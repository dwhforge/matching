use super::*;
use serde::Deserialize;
use serde_json::json;
use std::time::Instant;
#[derive(Deserialize)]
struct Query {left:Record,expected_ids:Vec<String>,#[serde(default)] dangerous_ids:Vec<String>}
#[derive(Deserialize)]
struct Suite {plan:AssistedPlan,right:Vec<Record>,snapshot:ReferenceSnapshot,queries:Vec<Query>,#[serde(default)] scale:usize}
fn ns(t:Instant)->u64{t.elapsed().as_nanos() as u64}
pub fn run(path:&str,approach:&str)->Result<()>{
    let mut s:Suite=read(path)?;
    // Compile-time LLM only. Runtime must not dispatch external calls.
    anyhow::ensure!(!approach.ends_with("-llm"),"runtime LLM ranking is disabled; compile the plan once instead");
    // Scale fixture expands nonmatching distinct IDs and unknown literal codes, not copies of gold.
    if s.scale>0 {anyhow::ensure!(s.right.len()<=s.scale,"scale smaller than fixture");let f=s.plan.request.intent.right_schema[0].name.clone();let gold=std::mem::take(&mut s.right);for i in gold.len()..s.scale{let mut fields=std::collections::BTreeMap::new();fields.insert(f.clone(),FieldValue::Text(format!("Synthetic reference object {i:06} / Каталожная позиция {i:06}")));s.right.push(Record{id:format!("scale-{i:06}"),fields});}s.right.extend(gold);}
    anyhow::ensure!(matches!(approach,"deterministic"|"fuzzy"|"jw-with-constraints"|"frida"|"frida-case"|"frida-reranker"|"frida-gliner"|"frida-gliclass"|"frida-gliner-gliclass"|"fuzzy-case"|"fuzzy-case-min"|"fuzzy-case-condition"|"fuzzy-qwen-instruct"|"fuzzy-qwen-plain"|"fuzzy-reranker"),"unknown assisted approach");
    let options=SearchOptions{use_lexical:approach!="deterministic",jaro_winkler:approach=="jw-with-constraints",aggregation:if approach=="fuzzy-case-min"{RankAggregation::Minimum}else{RankAggregation::Mean},..Default::default()};
    let start=Instant::now();
    #[cfg(feature="onnx")]
    let mut encoder:Option<Box<dyn Embedder>>=if approach.starts_with("frida"){Some(Box::new(models::Frida::open(Path::new(&std::env::var("FRIDA_DIR")?),std::env::var("THREADS").unwrap_or_else(|_|"4".into()).parse()?)?))}else{None};
    #[cfg(not(feature="onnx"))]
    let mut encoder:Option<Box<dyn Embedder>>={anyhow::ensure!(matches!(approach,"deterministic"|"fuzzy"|"jw-with-constraints"),"onnx required");None};
    #[cfg(feature="onnx")]
    let mut scorer=match approach{"frida-case"|"fuzzy-case"|"fuzzy-case-min"=>Some(conditional_bench::load("case-sentence")?),"fuzzy-case-condition"=>Some(conditional_bench::load("case-condition")?),"fuzzy-qwen-instruct"=>Some(conditional_bench::load("qwen-instruct")?),"fuzzy-qwen-plain"=>Some(conditional_bench::load("qwen-plain")?),"frida-reranker"|"fuzzy-reranker"=>Some(conditional_bench::load("qwen-reranker")?),_=>None};
    let mut attribute_scorer=load_attributes(approach)?;
    let model_load_ns=ns(start);let start=Instant::now();
    let enc=encoder.as_mut().map(|m|("frida",m.as_mut() as &mut dyn Embedder));let matcher=PreparedMatcher::prepare(s.plan,s.right,s.snapshot,enc)?;let build_ns=ns(start);
    let mut rows=vec![];for q in s.queries{let start=Instant::now();let enc=encoder.as_mut().map(|m|("frida",m.as_mut() as &mut dyn Embedder));let retrieved=matcher.retrieve(&q.left,options,enc)?;let retrieval_ns=ns(start);let start=Instant::now();
        #[cfg(feature="onnx")]
        let ranked=if let Some(m)=scorer.as_mut(){let mut adapter=|l:&str,r:&str,c:&str,d:bool|{let x=m.score_text(l,r,c,d)?;Ok(if matches!(approach,"frida-reranker"|"fuzzy-reranker"){x}else{(x+1.)/2.})};matcher.rank(&retrieved,options,Some(&mut adapter))?}else if let Some(m)=attribute_scorer.as_mut(){matcher.rank(&retrieved,options,Some(m))?}else{matcher.rank(&retrieved,options,None)?};
        #[cfg(not(feature="onnx"))]
        let ranked=matcher.rank(&retrieved,options,None)?;
        let ranking_ns=ns(start);rows.push(json!({"left":q.left,"expected_ids":q.expected_ids,"dangerous_ids":q.dangerous_ids,"retrieval":retrieved.result(),"ranking":ranked,"retrieval_ns":retrieval_ns,"ranking_ns":ranking_ns}));
    }
    #[cfg(feature="onnx")]let counters=scorer.as_ref().map(|m|m.counters());
    #[cfg(not(feature="onnx"))]let counters:Option<PerformanceCounters>=None;
    print(&json!({"approach":approach,"options":options,"llm_calls":0,"model_load_ns":model_load_ns,"index_build_ns":build_ns,"retrieval_native_calls":encoder.as_ref().and_then(|m|m.native_inference_calls()),"ranking_counters":counters,"predictions":rows}))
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
