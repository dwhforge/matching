use crate::{normalized, SemanticSchema, Policy, DimensionKind, Profile, Record, ExtractionReport};
use anyhow::Result;
use serde::{Serialize,Deserialize};
use std::collections::BTreeSet;
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all="snake_case")]
pub enum Relation { Equivalent, LeftNarrower, LeftBroader, Overlap, Conflict, Uncertain }
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all="snake_case")]
pub enum Decision { Match, Review, Reject }
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Evidence {pub dimension:String,pub policy:Policy,pub left:BTreeSet<String>,pub right:BTreeSet<String>,pub relation:Relation}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelAssessment {pub suggested_decision:Decision,pub relation:Relation,pub left:Vec<ExtractionReport>,pub right:Vec<ExtractionReport>,pub evidence:Vec<Evidence>,pub left_profile:Profile,pub right_profile:Profile}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeedbackAssessment {
    pub suggested_decision: Decision,
    pub relation: Relation,
    pub evidence: Vec<Evidence>,
    pub aliases: Vec<crate::Alias>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Evaluation {pub left:Record,pub right:Record,pub relation:Relation,pub decision:Decision,pub left_profile:Profile,pub right_profile:Profile,pub evidence:Vec<Evidence>,pub fuzzy:f32,pub semantic:Option<f32>,#[serde(default)] pub adaptive_score:Option<f64>,pub override_applied:bool,pub model_assessment:Option<ModelAssessment>,#[serde(default)] pub feedback_assessment:Option<FeedbackAssessment>}
impl Evaluation {
    /// Suggestions can prioritize review, never override an authoritative decision.
    pub fn suggested_decision(&self)->Decision {
        if self.decision!=Decision::Review {return self.decision;}
        let a=self.model_assessment.as_ref().map(|m|m.suggested_decision).unwrap_or(Decision::Review);
        let b=self.feedback_assessment.as_ref().map(|m|m.suggested_decision).unwrap_or(Decision::Review);
        if a==Decision::Review {b} else if b==Decision::Review||a==b {a} else {Decision::Review}
    }
}
pub(crate) fn grams(s:&str)->BTreeSet<String>{let c:Vec<_>=format!("^{}$",normalized(s)).chars().collect();c.windows(3).map(|w|w.iter().collect()).collect()}
pub(crate) fn gram_score(x:&BTreeSet<String>,y:&BTreeSet<String>)->f32 {x.intersection(y).count() as f32 / x.union(y).count().max(1) as f32}
pub fn fuzzy(a:&str,b:&str)->f32 {if normalized(a)==normalized(b) && !normalized(a).is_empty(){return 1.0;} gram_score(&grams(a),&grams(b))}
pub trait Embedder {fn encode(&mut self,texts:&[String])->Result<Vec<Vec<f32>>>; fn native_inference_calls(&self)->Option<u64>{None}}
fn set_relation(a:&BTreeSet<String>,b:&BTreeSet<String>)->Relation {if a.is_empty()||b.is_empty(){Relation::Uncertain}else if a==b{Relation::Equivalent}else if a.is_subset(b){Relation::LeftNarrower}else if b.is_subset(a){Relation::LeftBroader}else if a.is_disjoint(b){Relation::Conflict}else{Relation::Overlap}}
pub(crate) fn evaluate_profiles(ctx:&SemanticSchema,left:&Record,right:&Record,l:Profile,r:Profile)->Evaluation {
    let mut evidence=Vec::new();let mut conflict=false;let mut uncertain=false;let mut narrower=false;let mut broader=false;let mut overlap=false;let mut seen=false;let mut blocked=false;
    for d in &ctx.dimensions {let a=l.values.get(&d.id).cloned().unwrap_or_default();let b=r.values.get(&d.id).cloned().unwrap_or_default();let mut rel=set_relation(&a,&b);if d.kind==DimensionKind::Semantic&&d.concepts.is_empty()&&rel!=Relation::Equivalent {rel=Relation::Uncertain;}
        if d.policy!=Policy::Ignore { if !a.is_empty()||!b.is_empty() {seen=true;}
            match rel {Relation::Conflict=>conflict=true,Relation::Uncertain=>{if d.required||!a.is_empty()||!b.is_empty(){uncertain=true;}},Relation::LeftNarrower=>{narrower=true;if d.policy==Policy::Equal{blocked=true;}},Relation::LeftBroader=>{broader=true;blocked=true;},Relation::Overlap=>{overlap=true;blocked=true;},Relation::Equivalent=>{}}
        }
        evidence.push(Evidence{dimension:d.id.clone(),policy:d.policy,left:a,right:b,relation:rel});
    }
    // Unknown residue must not be silently ignored, even if recognized attributes agree.
    let unknown = !l.unknown.is_empty() || !r.unknown.is_empty();
    let relation=if conflict{Relation::Conflict}else if uncertain||unknown||!seen{Relation::Uncertain}else if overlap||(narrower&&broader){Relation::Overlap}else if broader{Relation::LeftBroader}else if narrower{Relation::LeftNarrower}else{Relation::Equivalent};
    // A conflict is actionable only on fully resolved records; otherwise send for review.
    let decision=if uncertain||unknown||!seen{Decision::Review}else if conflict{Decision::Reject}else if blocked{Decision::Review}else{Decision::Match};
    Evaluation{left:left.clone(),right:right.clone(),relation,decision,left_profile:l,right_profile:r,evidence,fuzzy:fuzzy(&left.retrieval_text(),&right.retrieval_text()),semantic:None,adaptive_score:None,override_applied:false,model_assessment:None,feedback_assessment:None}
}
