use super::*;
#[derive(serde::Deserialize)]struct Suite{context:MatchingContext,checks:Vec<Example>}
pub fn suite(path:&str)->Result<()> {let cases:Vec<Suite>=read(path)?;let mut rows=vec![];let mut correct=0;for c in cases{let s=MappingState::new(c.context)?;for e in c.checks{let r=s.evaluate(&e.left,&e.right,None)?;correct+=(r.decision==e.expected) as usize;rows.push(serde_json::json!({"group":e.group,"expected":e.expected,"result":r}));}}print(&serde_json::json!({"correct":correct,"total":rows.len(),"rows":rows}))?;anyhow::ensure!(correct==rows.len(),"structured suite failed");Ok(())}
pub fn check(a:&[String])->Result<()> {let s:MappingState=read(&a[1])?;let checks:Vec<Example>=read(&a[2])?;let mut rows=vec![];let mut correct=0;for e in checks{let r=s.evaluate_raw(&e.left,&e.right)?;correct+=(r.decision==e.expected) as usize;rows.push(serde_json::json!({"expected":e.expected,"result":r}));}print(&serde_json::json!({"correct":correct,"total":rows.len(),"rows":rows}))}
#[cfg(feature="llm")]
fn llm(path:&str)->Result<LocalLlm>{LocalLlm::open(Path::new(path),std::env::var("THREADS").unwrap_or_else(|_|"4".into()).parse()?,std::env::var("LLM_CONTEXT").unwrap_or_else(|_|"16384".into()).parse()?,std::env::var("LLM_MAX_OUTPUT").unwrap_or_else(|_|"2048".into()).parse()?,std::env::var("THINKING_PREFILL").ok().as_deref()==Some("1"))}
#[cfg(feature="llm")]
pub fn context(a:&[String])->Result<()> {let req:ContextRequest=read(&a[1])?;let mut model=isolated_llm(&a[2])?;print(&compile_context(&mut model,&req)?)}

pub fn save(path:&str,s:&MappingState)->Result<()> {let tmp=format!("{path}.{}.tmp",std::process::id());fs::write(&tmp,serde_json::to_vec_pretty(s)?)?;fs::rename(tmp,path)?;Ok(())}
pub(crate) fn encoder()->Result<Option<Box<dyn Embedder>>>{match std::env::var("ENCODER").ok().as_deref(){None=>Ok(None),
#[cfg(feature="static-model")] Some("model2vec")=>Ok(Some(Box::new(models::Model2Vec::open(Path::new(&std::env::var("MODEL_DIR")?))?))),
#[cfg(feature="onnx")] Some("frida")=>Ok(Some(Box::new(models::Frida::open(Path::new(&std::env::var("MODEL_DIR")?),std::env::var("THREADS").unwrap_or_else(|_|"4".into()).parse()?)?))),
_=>bail!("unsupported encoder or missing cargo feature")}}
pub(crate) fn provider()->Result<Option<Box<dyn KnowledgeProvider>>>{if let Ok(path)=std::env::var("LLM_MODEL"){#[cfg(feature="llm")] {return Ok(Some(Box::new(isolated_llm(&path)?)));} #[cfg(not(feature="llm"))] {let _=path;bail!("rebuild with llm feature");}}Ok(None)}
pub fn learn(a:&[String])->Result<()> {let ctx:MatchingContext=read(&a[1])?;let mut s=if Path::new(&a[2]).exists(){let s:MappingState=read(&a[2])?;anyhow::ensure!(s.context()==&ctx,"context changed");s}else{MappingState::new(ctx)?};for f in read::<Vec<Example>>(&a[3])?{s.record(f)?;}let v:Vec<Example>=read(&a[4])?;let mut cfg:LearningConfig=read(&a[5])?;if let Some(pc)=&mut cfg.projection { if let Ok(id)=std::env::var("ENCODER_ID").or_else(|_|std::env::var("ENCODER")){pc.encoder_id=id;} }let mut enc=if cfg.projection.is_some(){encoder()?}else{None};let mut knowledge=provider()?;let e=enc.as_mut().map(|m|m.as_mut() as &mut dyn Embedder);let k=knowledge.as_mut().map(|m|m.as_mut() as &mut dyn KnowledgeProvider);let report=s.retrain(&cfg,&v,LearningServices { knowledge:k, semantic:None, encoder:e })?;save(&a[2],&s)?;print(&report)}
pub fn search(a:&[String])->Result<()> {let s:MappingState=read(&a[1])?;let left:Vec<Record>=read(&a[2])?;let right:Vec<Record>=read(&a[3])?;let k=a[4].parse()?;let mut enc=encoder()?;let id=std::env::var("ENCODER_ID").or_else(|_|std::env::var("ENCODER")).unwrap_or_default();let index=CandidateIndex::build(right,enc.as_mut().map(|m|(id.as_str(),m.as_mut() as &mut dyn Embedder)))?;let mut rows=vec![];for l in &left{let e=enc.as_mut().map(|m|(id.as_str(),m.as_mut() as &mut dyn Embedder));rows.push(serde_json::json!({"left":l,"candidates":index.search(&s,l,k,e,None)?}));}print(&rows)}

/// Read-only independent ranking measurement.
pub fn projection_check(a: &[String]) -> Result<()> {
    let state: MappingState = read(&a[1])?;
    let examples: Vec<Example> = read(&a[2])?;
    let mut model = encoder()?.context("projection-check requires ENCODER and MODEL_DIR")?;
    let id = std::env::var("ENCODER_ID").or_else(|_| std::env::var("ENCODER"))?;
    print(&state.check_projection(&id, &examples, model.as_mut())?)
}

#[cfg(feature="llm")]
fn isolated_llm(path:&str)->Result<IsolatedKnowledgeProvider>{
    let seconds=std::env::var("LLM_WORKER_TIMEOUT").unwrap_or_else(|_|"300".into()).parse()?;
    IsolatedKnowledgeProvider::new(std::env::current_exe()?,vec!["llm-worker".into(),path.into()],std::time::Duration::from_secs(seconds))
}
#[cfg(feature="llm")]
pub fn llm_worker(path:&str)->Result<()> {
    let mut model=llm(path)?;
    serve_knowledge_request(&mut model,std::io::stdin().lock(),std::io::stdout().lock())
}
