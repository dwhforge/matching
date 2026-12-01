//! Compact pair matcher. Retrieval and classification are distinct; no inference server required.
//! The classifier is mapping-local. Scores are not probabilities of correctness unless calibrated.
use crate::{fuzzy, normalized, Decision, Embedder};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::{collections::{BTreeMap, BTreeSet}, time::Instant};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StageCounter {
    pub calls: u64,
    pub items: u64,
    pub elapsed_ns: u64,
    pub errors: u64,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PerformanceCounters {
    pub stages: BTreeMap<String, StageCounter>,
    pub cache_hits: u64,
    pub cache_misses: u64,
    /// Only populated by an encoder that exposes the actual underlying inference count.
    pub native_inference_calls: Option<u64>,
    pub cross_cache_hits: u64,
    pub cross_cache_misses: u64,
}
impl PerformanceCounters {
    pub fn record(&mut self, stage: &str, items: usize, start: Instant, ok: bool) {
        let s = self.stages.entry(stage.into()).or_default();
        s.calls += 1; s.items += items as u64;
        s.elapsed_ns = s.elapsed_ns.saturating_add(start.elapsed().as_nanos().min(u64::MAX as u128) as u64);
        s.errors += (!ok) as u64;
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all="snake_case")]
pub enum PairApproach { Fuzzy, Cosine, Logistic, Mlp, Metric, CrossEncoder }
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PairInput { pub left: String, pub right: String, pub expected: Decision }
#[derive(Clone, Debug)]
pub struct PairFeatures { lexical: f64, cosine: Option<f64>, vector: Vec<f64>, delta: Vec<f64>, cross: Option<f64> }
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct PairScores { pub matching: f64, pub rejecting: f64 }
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct PairThresholds { pub matching: Option<f64>, pub rejecting: Option<f64> }
impl PairThresholds {
    pub fn decide(&self, s: PairScores) -> Decision {
        match (self.matching.is_some_and(|t|s.matching>=t), self.rejecting.is_some_and(|t|s.rejecting>=t)) {
            (true,false)=>Decision::Match, (false,true)=>Decision::Reject, _=>Decision::Review,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PairModelState {
    pub version: u32,
    pub approach: PairApproach,
    pub encoder_id: Option<String>,
    #[serde(default)] pub cross_id: Option<String>,
    pub intent_id: String,
    pub thresholds: PairThresholds,
    weights: Vec<f64>,
    hidden: Vec<f64>,
    dimension: usize,
}
fn dot(a:&[f64],b:&[f64])->f64 { a.iter().zip(b).map(|(x,y)|x*y).sum() }
fn class(d:Decision)->usize { match d {Decision::Match=>0,Decision::Reject=>1,Decision::Review=>2} }
fn softmax(x:[f64;3])->[f64;3] { let max=x.iter().copied().fold(f64::NEG_INFINITY,f64::max); let a=x.map(|v|(v-max).exp()); let sum=a.iter().sum::<f64>(); a.map(|v|v/sum) }
fn numeric(s:&str)->BTreeSet<String> { s.split(|c:char|!c.is_ascii_digit()).filter(|s|!s.is_empty()).map(str::to_owned).collect() }
fn unit(row:Vec<f32>)->Result<Vec<f32>> { ensure!(!row.is_empty()&&row.iter().all(|x|x.is_finite()),"invalid embedding"); let n=row.iter().map(|x|(*x as f64).powi(2)).sum::<f64>().sqrt(); Ok(if n>0. {row.iter().map(|x|(*x as f64/n) as f32).collect()} else {row}) }
const H:usize=16;
/// Session-local cache and counters; separate instances for independent mappings.
pub trait PairScorer { fn score_pair(&mut self,left:&str,right:&str)->Result<f64>; }
pub struct PairMatcher {
    pub state: PairModelState,
    encoder: Option<Box<dyn Embedder>>,
    cross: Option<Box<dyn PairScorer>>,
    cross_cache: BTreeMap<(String,String),f64>,
    cache: BTreeMap<String,Vec<f32>>,
    pub counters: PerformanceCounters,
}
impl PairMatcher {
    pub fn new(approach:PairApproach, intent_id:String, encoder_id:Option<String>, encoder:Option<Box<dyn Embedder>>)->Result<Self> {
        ensure!(encoder_id.is_some()==encoder.is_some(),"encoder identity required");
        ensure!(!matches!(approach,PairApproach::Cosine|PairApproach::Metric)||encoder.is_some(),"embedding model required");
        Ok(Self{state:PairModelState{version:1,approach,encoder_id,cross_id:None,intent_id,thresholds:PairThresholds::default(),weights:vec![],hidden:vec![],dimension:0},encoder,cross:None,cross_cache:BTreeMap::new(),cache:BTreeMap::new(),counters:PerformanceCounters::default()})
    }
    pub fn restore(&mut self,state:PairModelState)->Result<()> {
        ensure!(state.version==1&&state.approach==self.state.approach&&state.encoder_id==self.state.encoder_id&&state.intent_id==self.state.intent_id&&state.cross_id==self.state.cross_id,"state identity mismatch");
        ensure!(state.dimension<=100000&&state.weights.iter().chain(&state.hidden).all(|x|x.is_finite()),"invalid model state");
        ensure!([state.thresholds.matching,state.thresholds.rejecting].into_iter().flatten().all(|x|x.is_finite()&&(0.0..=1.0).contains(&x)),"invalid thresholds");
        let d=state.dimension;
        ensure!(match state.approach {PairApproach::Fuzzy|PairApproach::Cosine|PairApproach::CrossEncoder=>state.weights.is_empty()&&state.hidden.is_empty(),PairApproach::Logistic=>d>0&&state.weights.len()==3*(d+1)&&state.hidden.is_empty(),PairApproach::Mlp=>d>0&&state.weights.len()==3*(H+1)&&state.hidden.len()==H*(d+1),PairApproach::Metric=>d>0&&state.weights.len()==d&&state.hidden.is_empty()&&state.weights.iter().all(|w|*w>=0.)},"invalid state shape");
        self.state=state;Ok(())
    }
    pub fn snapshot(&self)->PerformanceCounters {self.counters.clone()}
    pub fn reset_counters(&mut self){self.counters=PerformanceCounters::default();}
    pub fn clear_cache(&mut self){self.cache.clear();self.cross_cache.clear();}
    pub fn attach_cross(&mut self,id:String,model:Box<dyn PairScorer>)->Result<()>{ensure!(self.state.approach==PairApproach::CrossEncoder&&!id.is_empty(),"cross encoder identity required");self.state.cross_id=Some(id);self.cross=Some(model);self.cross_cache.clear();self.state.thresholds=PairThresholds::default();Ok(())}
    pub fn cache_vector_bytes(&self)->usize { self.cache.values().map(|v|v.len()*std::mem::size_of::<f32>()).sum() }
    /// Batch only unique uncached texts. API batch calls and native forward passes are distinct.
    pub fn warm(&mut self,texts:&[String])->Result<()> {
        let Some(model)=self.encoder.as_mut() else {return Ok(())};
        if model.native_inference_calls().is_some(){self.counters.native_inference_calls.get_or_insert(0);}
        let start=Instant::now();let mut missing=BTreeSet::new();
        for t in texts {if self.cache.contains_key(t)||!missing.insert(t.clone()){self.counters.cache_hits+=1;}else{self.counters.cache_misses+=1;}}
        self.counters.record("embedding_cache_lookup",texts.len(),start,true);
        let missing:Vec<_>=missing.into_iter().collect();
        for batch in missing.chunks(128){
            let start=Instant::now();let before=model.native_inference_calls();let result=model.encode(batch);let after=model.native_inference_calls();
            self.counters.record("encoder_api",batch.len(),start,result.is_ok());
            if let (Some(a),Some(b))=(before,after){*self.counters.native_inference_calls.get_or_insert(0)+=b.saturating_sub(a);}
            let rows=result?;ensure!(rows.len()==batch.len(),"invalid encoder count");
            let start=Instant::now();for (t,row) in batch.iter().zip(rows){let row=unit(row)?;ensure!(self.cache.values().next().is_none_or(|v|v.len()==row.len()),"encoder dimension changed");self.cache.insert(t.clone(),row);}
            self.counters.record("embedding_normalize_store",batch.len(),start,true);
        }Ok(())
    }
    fn features_cached(&self,left:&str,right:&str)->Result<PairFeatures>{
        let lexical=fuzzy(left,right) as f64;let l=normalized(left);let r=normalized(right);
        let a:BTreeSet<_>=l.split_whitespace().collect();let b:BTreeSet<_>=r.split_whitespace().collect();
        let n=numeric(left);let m=numeric(right);
        let mut vector=vec![lexical,a.intersection(&b).count() as f64/a.union(&b).count().max(1) as f64,if l==r&&!l.is_empty(){1.}else{0.},if !n.is_empty()&&!m.is_empty()&&n!=m{1.}else{0.},l.chars().count().min(r.chars().count()) as f64/l.chars().count().max(r.chars().count()).max(1) as f64];
        let mut delta=vec![];let mut cosine=None;
        if self.encoder.is_some(){let x=self.cache.get(left).ok_or_else(||anyhow::anyhow!("missing left embedding"))?;let y=self.cache.get(right).ok_or_else(||anyhow::anyhow!("missing right embedding"))?;
            let nx=x.iter().map(|v|(*v as f64).powi(2)).sum::<f64>();let ny=y.iter().map(|v|(*v as f64).powi(2)).sum::<f64>();
            if nx>0.&&ny>0.{cosine=Some(x.iter().zip(y).map(|(a,b)|*a as f64* *b as f64).sum::<f64>().clamp(-1.,1.));}
            vector.push(cosine.unwrap_or(0.));vector.push(if cosine.is_some(){1.}else{0.});
            for (a,b) in x.iter().zip(y){let a=*a as f64;let b=*b as f64;delta.push((a-b).powi(2));vector.push((a-b).abs());vector.push(a*b);}
        }Ok(PairFeatures{lexical,cosine,vector,delta,cross:None})
    }
    pub fn prepare(&mut self, pairs:&[PairInput])->Result<Vec<PairFeatures>>{
        let texts=pairs.iter().flat_map(|p|[p.left.clone(),p.right.clone()]).collect::<Vec<_>>();self.warm(&texts)?;
        let mut result=Vec::with_capacity(pairs.len());for p in pairs{let start=Instant::now();let f=self.features_cached(&p.left,&p.right);self.counters.record("pair_features",1,start,f.is_ok());let mut f=f?;if self.state.approach==PairApproach::CrossEncoder{f.cross=Some(self.cross_score(&p.left,&p.right)?);}result.push(f);}Ok(result)
    }
    fn cross_score(&mut self,left:&str,right:&str)->Result<f64>{
        let key=if left<=right{(left.to_owned(),right.to_owned())}else{(right.to_owned(),left.to_owned())};let t=Instant::now();let cached=self.cross_cache.get(&key).copied();self.counters.record("cross_cache_lookup",1,t,true);
        if let Some(s)=cached{self.counters.cross_cache_hits+=1;return Ok(s)}self.counters.cross_cache_misses+=1;
        let model=self.cross.as_mut().ok_or_else(||anyhow::anyhow!("cross encoder not attached"))?;
        let t=Instant::now();let a=model.score_pair(left,right);self.counters.record("cross_pair_api",1,t,a.is_ok());let a=a?;
        let b=if left==right{a}else{let t=Instant::now();let b=model.score_pair(right,left);self.counters.record("cross_pair_api",1,t,b.is_ok());b?};
        let s=(a+b)/2.;ensure!(s.is_finite()&&(0.0..=1.0).contains(&s),"invalid cross score");self.cross_cache.insert(key,s);Ok(s)
    }
    fn logits(&self,f:&PairFeatures)->Result<([f64;3],Vec<f64>)>{let d=self.state.dimension;ensure!(d==f.vector.len()&&d>0,"untrained classifier or feature shape mismatch");
        let mut x=f.vector.clone();x.push(1.);let h=if self.state.approach==PairApproach::Mlp{let mut h=self.state.hidden.chunks_exact(d+1).map(|w|dot(w,&x).tanh()).collect::<Vec<_>>();h.push(1.);h}else{x};
        ensure!(self.state.weights.len()==3*h.len(),"classifier shape mismatch");Ok((softmax(std::array::from_fn(|i|dot(&self.state.weights[i*h.len()..(i+1)*h.len()],&h))),h))}
    /// Deterministic full replay fit; feedback is appended by host, not mixed with evaluation.
    pub fn fit(&mut self, pairs:&[PairInput], features:&[PairFeatures], epochs:usize)->Result<()> {
        ensure!(pairs.len()==features.len()&&!pairs.is_empty()&&epochs>0,"invalid training set");
        if matches!(self.state.approach,PairApproach::Fuzzy|PairApproach::Cosine|PairApproach::CrossEncoder){return Ok(())}
        let start=Instant::now();self.state.thresholds=PairThresholds::default();
        if self.state.approach==PairApproach::Metric{
            let d=features[0].delta.len();ensure!(d>0&&features.iter().all(|f|f.delta.len()==d),"metric feature mismatch");
            self.state.dimension=d;self.state.weights=vec![1.;d];self.state.hidden.clear();
            // Diagonal PSD metric, pairwise contrastive hinge on squared distance, with shrinkage.
            for _ in 0..epochs {for (p,f) in pairs.iter().zip(features){if p.expected==Decision::Review||f.cosine.is_none(){continue}let dist=dot(&self.state.weights,&f.delta);let sign=if p.expected==Decision::Match{1.}else if dist<1.{-1.}else{0.};for (w,x) in self.state.weights.iter_mut().zip(&f.delta){*w=(*w-0.05*(sign*x+0.001*(*w-1.))).clamp(0.01,10.);}}}
        }else{
            let d=features[0].vector.len();ensure!(d>0&&features.iter().all(|f|f.vector.len()==d),"classifier feature mismatch");self.state.dimension=d;
            let mlp=self.state.approach==PairApproach::Mlp;let width=if mlp{H+1}else{d+1};self.state.weights=vec![0.;3*width];
            self.state.hidden=if mlp{(0..H*(d+1)).map(|i|((i as f64+1.)*1.618).sin()*0.1/(d as f64).sqrt()).collect()}else{vec![]};
            let mut counts=[0usize;3];for p in pairs{counts[class(p.expected)]+=1;}ensure!(counts[0]>0&&counts[1]>0,"need positive and negative supervision");
            for epoch in 0..epochs {let lr=0.05/(1.+epoch as f64*0.1);for (p,f) in pairs.iter().zip(features){let(prob,h)=self.logits(f)?;let target=class(p.expected);let weight=(pairs.len() as f64/(3.*counts[target] as f64)).min(5.);let err:[f64;3]=std::array::from_fn(|i|weight*(prob[i]-if i==target{1.}else{0.}));
                if mlp{let mut x=f.vector.clone();x.push(1.);for j in 0..H{let grad=(0..3).map(|i|err[i]*self.state.weights[i*width+j]).sum::<f64>()*(1.-h[j]*h[j]);for k in 0..x.len(){let w=&mut self.state.hidden[j*x.len()+k];*w-=lr*(grad*x[k]+0.001* *w);}}}
                for i in 0..3{for j in 0..width{let w=&mut self.state.weights[i*width+j];*w-=lr*(err[i]*h[j]+0.001* *w);}}
            }}
        }
        self.counters.record("fit",pairs.len()*epochs,start,true);Ok(())
    }
    pub fn score(&mut self,f:&PairFeatures)->Result<PairScores>{let start=Instant::now();let result=(||{let s=match self.state.approach{
        PairApproach::Fuzzy=>PairScores{matching:f.lexical,rejecting:1.-f.lexical},
        PairApproach::Cosine=>{let s=f.cosine.map(|v|(1.+v)/2.);PairScores{matching:s.unwrap_or(0.),rejecting:s.map(|v|1.-v).unwrap_or(0.)}},
        PairApproach::CrossEncoder=>{let s=f.cross.ok_or_else(||anyhow::anyhow!("missing cross score"))?;PairScores{matching:s,rejecting:1.-s}},
        PairApproach::Metric=>{ensure!(self.state.weights.len()==f.delta.len()&&!f.delta.is_empty(),"untrained metric");if f.cosine.is_none(){PairScores{matching:0.,rejecting:0.}}else{let s=(-dot(&self.state.weights,&f.delta)).exp();PairScores{matching:s,rejecting:1.-s}}},
        _=>{let(p,_)=self.logits(f)?;PairScores{matching:p[0],rejecting:p[1]}},};ensure!(s.matching.is_finite()&&s.rejecting.is_finite(),"non-finite score");Ok(s)})();self.counters.record("pair_score",1,start,result.is_ok());result}
    /// Select thresholds on validation only; abstain if no safe nonempty threshold exists.
    pub fn calibrate(&mut self,pairs:&[PairInput],features:&[PairFeatures])->Result<()> {
        ensure!(pairs.len()==features.len()&&!pairs.is_empty(),"empty validation");let scores=features.iter().map(|f|self.score(f)).collect::<Result<Vec<_>>>()?;let start=Instant::now();
        let select=|positive:bool|{let val=|s:&PairScores|if positive{s.matching}else{s.rejecting};let target=if positive{Decision::Match}else{Decision::Reject};let mut best=(0,None);for s in &scores{let t=val(s);if t<=0.{continue}let mut n=0;let mut unsafe_count=0;for (p,s) in pairs.iter().zip(&scores){if val(s)>=t{if p.expected==target{n+=1}else{unsafe_count+=1}}}if unsafe_count==0&&n>best.0{best=(n,Some(t));}}best.1};
        self.state.thresholds=PairThresholds{matching:select(true),rejecting:select(false)};self.counters.record("threshold_calibration",pairs.len(),start,true);Ok(())
    }
    pub fn decide(&mut self,scores:PairScores)->Decision{let start=Instant::now();let d=self.state.thresholds.decide(scores);self.counters.record("decision",1,start,true);d}
    pub fn compare(&mut self,left:&str,right:&str)->Result<(PairScores,Decision)>{let f=self.prepare(&[PairInput{left:left.into(),right:right.into(),expected:Decision::Review}])?;let s=self.score(&f[0])?;Ok((s,self.decide(s)))}
}

#[cfg(test)]
mod tests {use super::*;
#[test]fn abstains_without_validation(){let mut m=PairMatcher::new(PairApproach::Fuzzy,"x".into(),None,None).unwrap();assert_eq!(m.compare("a","a").unwrap().1,Decision::Review);}
#[test]fn calibration_and_restore(){let mut m=PairMatcher::new(PairApproach::Logistic,"x".into(),None,None).unwrap();let p=vec![PairInput{left:"foo".into(),right:"foo".into(),expected:Decision::Match},PairInput{left:"foo".into(),right:"bar".into(),expected:Decision::Reject}];let f=m.prepare(&p).unwrap();m.fit(&p,&f,50).unwrap();m.calibrate(&p,&f).unwrap();let a=m.compare("foo","foo").unwrap().1;assert_eq!(a,Decision::Match);let state=serde_json::from_slice(&serde_json::to_vec(&m.state).unwrap()).unwrap();m.restore(state).unwrap();assert_eq!(m.compare("foo","foo").unwrap().1,a);}
struct Mock(u64);impl Embedder for Mock{fn encode(&mut self,t:&[String])->Result<Vec<Vec<f32>>>{self.0+=1;Ok(t.iter().map(|_|vec![1.,0.]).collect())}fn native_inference_calls(&self)->Option<u64>{Some(self.0)}}
#[test]fn cache_and_counts(){let mut m=PairMatcher::new(PairApproach::Cosine,"x".into(),Some("mock".into()),Some(Box::new(Mock(0)))).unwrap();m.compare("a","a").unwrap();m.compare("a","b").unwrap();assert_eq!(m.counters.cache_misses,2);assert_eq!(m.counters.cache_hits,2);assert_eq!(m.counters.native_inference_calls,Some(2));assert_eq!(m.counters.stages["encoder_api"].items,2);}
}

/// Reusable right-side candidate index. Inverted trigram postings plus exact dense top-k.
/// Dense search is deliberately exact (not ANN), as a recall oracle for later ANN evaluation.
pub struct ResearchIndex {
    texts: Vec<String>,
    gram_counts: Vec<usize>,
    postings: BTreeMap<String,Vec<usize>>,
    vectors: Vec<Vec<f32>>,
    encoder_id: Option<String>,
}
#[derive(Debug,Clone,Serialize,Deserialize)]
pub struct ResearchCandidate {pub index:usize,pub retrieval_score:f64,pub scores:PairScores,pub decision:Decision}
#[derive(Debug,Clone,Serialize,Deserialize)]
pub struct ResearchSearch {pub candidates:Vec<ResearchCandidate>,pub lexical_scored:usize,pub dense_scored:usize,pub postings_visited:usize,pub shortlist_size:usize}
fn topk(mut rows:Vec<(usize,f64)>,k:usize)->Vec<(usize,f64)>{let cmp=|a:&(usize,f64),b:&(usize,f64)|b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));if rows.len()>k{rows.select_nth_unstable_by(k,cmp);rows.truncate(k);}rows.sort_by(cmp);rows}
impl ResearchIndex {
    pub fn build(m:&mut PairMatcher,texts:Vec<String>)->Result<Self>{
        ensure!(!texts.is_empty(),"empty index");m.warm(&texts)?;let start=Instant::now();let mut postings:BTreeMap<String,Vec<usize>>=BTreeMap::new();let mut gram_counts=vec![];
        for (i,t) in texts.iter().enumerate(){let g=crate::engine::grams(t);gram_counts.push(g.len());for key in g{postings.entry(key).or_default().push(i);}}
        m.counters.record("index_lexical_build",texts.len(),start,true);let start=Instant::now();let vectors=if m.encoder.is_some(){texts.iter().map(|t|m.cache.get(t).cloned().ok_or_else(||anyhow::anyhow!("missing right vector"))).collect::<Result<Vec<_>>>()?}else{vec![]};
        if m.encoder.is_some(){m.counters.record("index_dense_build",texts.len(),start,true);}
        Ok(Self{texts,gram_counts,postings,vectors,encoder_id:m.state.encoder_id.clone()})
    }
    /// Logical payload only, not allocator overhead. RSS is measured separately by the host.
    pub fn payload_bytes(&self)->usize{self.texts.iter().map(String::len).sum::<usize>()+self.gram_counts.len()*std::mem::size_of::<usize>()+self.postings.iter().map(|(k,v)|k.len()+v.len()*std::mem::size_of::<usize>()).sum::<usize>()+self.vectors.iter().map(|v|v.len()*4).sum::<usize>()}
    pub fn search(&self,m:&mut PairMatcher,left:&str,k:usize,rerank:bool)->Result<ResearchSearch>{
        ensure!(k>0&&self.encoder_id==m.state.encoder_id,"invalid search k or encoder identity");
        let start=Instant::now();let q=crate::engine::grams(left);let mut counts:BTreeMap<usize,usize>=BTreeMap::new();let mut postings_visited=0;
        for g in &q{if let Some(ids)=self.postings.get(g){postings_visited+=ids.len();for i in ids{*counts.entry(*i).or_default()+=1;}}}
        let lexical_scored=counts.len();let lex=topk(counts.into_iter().map(|(i,n)|(i,n as f64/(q.len()+self.gram_counts[i]-n).max(1) as f64)).collect(),k);m.counters.record("retrieval_lexical",lexical_scored,start,true);
        let mut dense_scored=0;let mut dense=vec![];
        if !self.vectors.is_empty(){m.warm(&[left.to_owned()])?;let start=Instant::now();let x=&m.cache[left];if x.iter().any(|v|*v!=0.){dense_scored=self.vectors.len();dense=topk(self.vectors.iter().enumerate().map(|(i,y)|(i,x.iter().zip(y).map(|(a,b)|*a as f64* *b as f64).sum())).collect(),k);}m.counters.record("retrieval_dense_exact",dense_scored,start,true);}
        let start=Instant::now();let mut pool:BTreeMap<usize,f64>=BTreeMap::new();for list in [&lex,&dense]{for (rank,(i,_)) in list.iter().enumerate(){*pool.entry(*i).or_default()+=1./(60.+rank as f64);}}
        let shortlist=topk(pool.into_iter().collect(),k);let shortlist_size=shortlist.len();m.counters.record("retrieval_fusion",shortlist_size,start,true);
        let mut candidates=vec![];
        if rerank{let p=shortlist.iter().map(|(i,_)|PairInput{left:left.into(),right:self.texts[*i].clone(),expected:Decision::Review}).collect::<Vec<_>>();let f=m.prepare(&p)?;
            for ((index,retrieval_score),feat) in shortlist.into_iter().zip(&f){let scores=m.score(feat)?;let decision=m.decide(scores);candidates.push(ResearchCandidate{index,retrieval_score,scores,decision});}
            let start=Instant::now();candidates.sort_by(|a,b|b.scores.matching.total_cmp(&a.scores.matching).then(b.retrieval_score.total_cmp(&a.retrieval_score)).then(a.index.cmp(&b.index)));m.counters.record("rerank_sort",candidates.len(),start,true);
        }else{for (index,retrieval_score) in shortlist{candidates.push(ResearchCandidate{index,retrieval_score,scores:PairScores{matching:0.,rejecting:0.},decision:Decision::Review});}}
        Ok(ResearchSearch{candidates,lexical_scored,dense_scored,postings_visited,shortlist_size})
    }
}
