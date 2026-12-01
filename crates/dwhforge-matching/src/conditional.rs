//! Training-free conditional matching. Scores are similarity, not identity probabilities.
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, time::Instant};
use crate::{Decision, Embedder, PerformanceCounters};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all="snake_case")]
pub enum ConditionalMethod { Plain, Instruction, CaseSentence, CaseCondition }

/// Independent of the model provider. CASE uses raw (not L2-normalized) pooled vectors.
pub fn conditional_prompt(method: ConditionalMethod, text: &str, condition: &str) -> String {
    match method {
        ConditionalMethod::Plain => text.to_owned(),
        ConditionalMethod::Instruction => format!("Instruct: Compare texts only with respect to: {condition}\nQuery: {text}"),
        _ if text.is_empty() || condition.is_empty() => format!("Instruct : Retrieve semantically similar texts Query : {}", if text.is_empty(){condition}else{text}),
        ConditionalMethod::CaseSentence => format!("Instruct : Retrieve semantically similar texts to a given Query, under the given Condition Query : {text}\nCondition : {condition}"),
        ConditionalMethod::CaseCondition => format!("Instruct : Retrieve semantically similar texts to a given Query, under the given Condition Query : {condition}\nCondition : {text}"),
    }
}
pub fn residual(vector: &[f32], baseline: &[f32]) -> Result<Vec<f32>> {
    ensure!(vector.len()==baseline.len() && !vector.is_empty(), "CASE vector shape mismatch");
    let v=vector.iter().zip(baseline).map(|(a,b)|a-b).collect::<Vec<_>>();
    ensure!(v.iter().all(|x|x.is_finite()), "invalid residual"); Ok(v)
}
pub fn conditional_cosine(a: &[f32], b: &[f32]) -> Result<f64> {
    ensure!(a.len()==b.len() && !a.is_empty(), "embedding shape mismatch");
    let (mut dot,mut aa,mut bb)=(0.,0.,0.);
    for (&x,&y) in a.iter().zip(b) { let (x,y)=(x as f64,y as f64); dot+=x*y; aa+=x*x; bb+=y*y; }
    ensure!(dot.is_finite()&&aa.is_finite()&&bb.is_finite()&&aa>1e-20&&bb>1e-20,"invalid or zero-norm vector");
    Ok((dot/(aa.sqrt()*bb.sqrt())).clamp(-1.,1.))
}

/// Cache is scoped to one immutable encoder instance and exact prompt; no cross-mapping contamination.
pub struct ConditionalEncoder {
    encoder: Box<dyn Embedder>, cache: BTreeMap<String,Vec<f32>>, pub counters: PerformanceCounters,
    max_cache_entries: usize,
}
impl ConditionalEncoder {
    pub fn new(encoder: Box<dyn Embedder>, max_cache_entries: usize) -> Result<Self> {
        ensure!(max_cache_entries>=3,"cache needs at least three entries");
        Ok(Self{encoder,cache:BTreeMap::new(),counters:PerformanceCounters::default(),max_cache_entries})
    }
    pub fn clear_cache(&mut self) { self.cache.clear(); }
    pub fn reset_counters(&mut self) { self.counters=PerformanceCounters::default(); self.counters.native_inference_calls=self.encoder.native_inference_calls().map(|_|0); }
    pub fn cache_bytes(&self)->usize {self.cache.values().map(|v|v.len()*4).sum()}
    fn raw(&mut self,prompt:String)->Result<Vec<f32>> {
        let t=Instant::now();
        if let Some(v)=self.cache.get(&prompt){self.counters.cache_hits+=1;self.counters.record("cache_lookup",1,t,true);return Ok(v.clone())}
        self.counters.cache_misses+=1;self.counters.record("cache_lookup",1,t,true);
        let t=Instant::now();let before=self.encoder.native_inference_calls();let rows=self.encoder.encode(&[prompt.clone()]);
        let after=self.encoder.native_inference_calls();
        if let (Some(a),Some(b))=(before,after){*self.counters.native_inference_calls.get_or_insert(0)+=b.saturating_sub(a);}
        self.counters.record("encoder_api",1,t,rows.is_ok());
        let mut rows=rows?;ensure!(rows.len()==1,"encoder returned wrong count");let v=rows.pop().unwrap();
        ensure!(!v.is_empty()&&v.iter().all(|x|x.is_finite()),"invalid embedding");
        if self.cache.len()>=self.max_cache_entries {self.cache.clear();}
        self.cache.insert(prompt,v.clone());Ok(v)
    }
    pub fn encode(&mut self,method:ConditionalMethod,text:&str,condition:&str)->Result<Vec<f32>> {
        ensure!(!text.trim().is_empty(),"empty record");
        ensure!(method==ConditionalMethod::Plain || !condition.trim().is_empty(),"empty condition");
        let v=self.raw(conditional_prompt(method,text,condition))?;
        if matches!(method,ConditionalMethod::CaseSentence|ConditionalMethod::CaseCondition){
            let b=self.raw(conditional_prompt(method,"",condition))?;let t=Instant::now();let r=residual(&v,&b);self.counters.record("case_subtraction",1,t,r.is_ok());r
        }else{Ok(v)}
    }
    pub fn score(&mut self,method:ConditionalMethod,left:&str,right:&str,condition:&str)->Result<f64>{
        let a=self.encode(method,left,condition)?;let b=self.encode(method,right,condition)?;let t=Instant::now();let r=conditional_cosine(&a,&b);self.counters.record("cosine",1,t,r.is_ok());r
    }
}

/// Conservative calibration on independent labels. No threshold is invented when the validation
/// sample cannot support that decision. REVIEW is not a negative example.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct ConditionalThresholds {pub match_min:Option<f64>,pub reject_max:Option<f64>}
impl ConditionalThresholds {
    pub fn fit(rows:&[(f64,Decision)])->Result<Self>{
        ensure!(rows.iter().all(|(s,_)|s.is_finite()),"nonfinite calibration score");
        let mut matching=None;let mut rejecting=None;
        for &(s,d) in rows {
            if d==Decision::Match && rows.iter().all(|&(v,l)|l==Decision::Match||v<s) && rows.iter().any(|&(_,l)|l!=Decision::Match){ matching=Some(matching.map_or(s,|x:f64|x.min(s))); }
            if d==Decision::Reject && rows.iter().all(|&(v,l)|l==Decision::Reject||v>s) && rows.iter().any(|&(_,l)|l!=Decision::Reject){ rejecting=Some(rejecting.map_or(s,|x:f64|x.max(s))); }
        }
        Ok(Self{match_min:matching,reject_max:rejecting})
    }
    pub fn decide(&self,score:f64)->Decision{
        if !score.is_finite(){return Decision::Review}
        match (self.match_min.is_some_and(|t|score>=t),self.reject_max.is_some_and(|t|score<=t)){(true,false)=>Decision::Match,(false,true)=>Decision::Reject,_=>Decision::Review}
    }
}
#[cfg(test)] mod tests {
    use super::*;
    struct Fake(u64);
    impl Embedder for Fake {fn encode(&mut self,t:&[String])->Result<Vec<Vec<f32>>>{self.0+=t.len() as u64;Ok(t.iter().map(|s|vec![s.len() as f32,1.]).collect())}fn native_inference_calls(&self)->Option<u64>{Some(self.0)}}
    #[test]fn subtraction_raw(){assert_eq!(residual(&[4.,3.],&[1.,3.]).unwrap(),vec![3.,0.]);assert!(conditional_cosine(&[0.,0.],&[1.,2.]).is_err());}
    #[test]fn cache_is_condition_scoped(){let mut m=ConditionalEncoder::new(Box::new(Fake(0)),30).unwrap();m.encode(ConditionalMethod::CaseCondition,"abc","product").unwrap();m.encode(ConditionalMethod::CaseCondition,"abc","product").unwrap();assert_eq!(m.counters.native_inference_calls,Some(2));m.encode(ConditionalMethod::CaseCondition,"abc","operation").unwrap();assert_eq!(m.counters.native_inference_calls,Some(4));}
    #[test]fn condition_order(){assert!(conditional_prompt(ConditionalMethod::CaseCondition,"record","aspect").ends_with("Query : aspect\nCondition : record"));}
    #[test]fn calibration_is_fail_closed(){let t=ConditionalThresholds::fit(&[(0.8,Decision::Match),(0.8,Decision::Reject),(0.1,Decision::Review)]).unwrap();assert_eq!(t.decide(0.8),Decision::Review);let t=ConditionalThresholds::fit(&[(0.9,Decision::Match),(0.2,Decision::Reject),(0.5,Decision::Review)]).unwrap();assert_eq!(t.decide(0.9),Decision::Match);assert_eq!(t.decide(0.2),Decision::Reject);assert_eq!(t.decide(0.5),Decision::Review);}
}
