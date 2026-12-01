//! Intent-only compilation boundary; no records or examples can enter this request.
use crate::{CompiledPlan, ContextProposal, ContextRequest, FieldSpec, DimensionKind, Policy, Decision, Relation, Evaluation};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntentField { pub name: String }
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MatchingIntent {
    pub left_description: String,
    pub right_description: String,
    pub match_description: String,
    pub left_schema: Vec<IntentField>,
    pub right_schema: Vec<IntentField>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntentProposal {
    pub semantic: crate::SemanticSchema,
    pub bindings: Vec<crate::FieldBinding>,
    pub top_k: usize,
    pub attribute_rules: Vec<AttributeRule>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntentPlan {
    pub version: u32,
    pub intent: MatchingIntent,
    pub compiled: CompiledPlan,
    pub top_k: usize,
    pub attribute_rules: Vec<AttributeRule>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all="snake_case")]
pub enum AttributeComparison { Closed, OpenSemantic, OpenLiteral, ExactField }
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttributeRule {
    pub dimension: String,
    pub comparison: AttributeComparison,
    #[serde(default)] pub distinct_year_conflict: bool,
}
impl MatchingIntent {
    fn request(&self) -> ContextRequest {
        ContextRequest { description: format!("LEFT: {}\nRIGHT: {}\nMATCH: {}",self.left_description,self.right_description,self.match_description), left_schema:self.left_schema.iter().map(|f|FieldSpec{name:f.name.clone(),description:String::new()}).collect(),right_schema:self.right_schema.iter().map(|f|FieldSpec{name:f.name.clone(),description:String::new()}).collect(),left_samples:vec![],right_samples:vec![] }
    }
}
impl IntentPlan {
    pub fn compile(intent: MatchingIntent, proposal: IntentProposal, compiler: String) -> Result<Self> {
        let compiled = CompiledPlan::compile(&intent.request(), ContextProposal{semantic:proposal.semantic,bindings:proposal.bindings},compiler)?;
        let plan=Self{version:1,intent,compiled,top_k:proposal.top_k,attribute_rules:proposal.attribute_rules};
        plan.validate()?; Ok(plan)
    }
    /// Approval covers the complete strategy, not merely its semantic dictionary.
    pub fn activate(&self, approved:&IntentPlan)->Result<crate::MappingState>{
        self.validate()?;
        ensure!(self==approved,"plan differs from approved full strategy");
        self.compiled.activate(&approved.compiled.context)
    }
    pub fn evaluate(&self,state:&crate::MappingState,left:&crate::Record,right:&crate::Record,provider:Option<&mut dyn crate::SemanticProvider>,comparator:Option<&mut dyn AttributeComparator>)->Result<(Evaluation,IntentAssessment)>{
        ensure!(state.context()==&self.compiled.context,"state is bound to another intent plan");
        let result=state.evaluate(left,right,provider)?;
        let assessment=assess_intent(self,&result,comparator)?;
        Ok((result,assessment))
    }
    pub fn validate(&self)->Result<()> {
        ensure!(self.version==1 && (1..=100).contains(&self.top_k),"invalid intent plan version or top_k");
        self.compiled.validate()?;
        let ctx=&self.compiled.context;
        let req=self.intent.request();
        ensure!(ctx.description==req.description && ctx.left==req.left_schema && ctx.right==req.right_schema,"intent or schema differs from compiled plan");
        ensure!(ctx.semantic.dimensions.iter().any(|d|d.required && d.policy!=Policy::Ignore),"intent requires at least one required active dimension");
        ensure!(self.attribute_rules.len()==ctx.semantic.dimensions.len(),"one comparison rule per dimension required");
        let unique=self.attribute_rules.iter().map(|r|&r.dimension).collect::<std::collections::BTreeSet<_>>();
        ensure!(unique.len()==self.attribute_rules.len(),"duplicate comparison rule");
        // Only non-content grammatical tokens are allowed; no domain-specific hidden dictionary.
        let allowed=["the","a","an","of","for","in","on","на","в","во","по","для"];
        ensure!(ctx.semantic.stop_words.iter().all(|s|allowed.contains(&s.as_str())),"non-grammatical stop word");
        for d in &ctx.semantic.dimensions {
            let rule=self.attribute_rules.iter().find(|r|r.dimension==d.id).ok_or_else(||anyhow::anyhow!("missing comparison rule for {}",d.id))?;
            let valid=match rule.comparison {
                AttributeComparison::Closed=>d.kind==DimensionKind::Semantic && (2..=32).contains(&d.concepts.len()),
                AttributeComparison::OpenSemantic|AttributeComparison::OpenLiteral=>d.kind==DimensionKind::Semantic && d.concepts.is_empty(),
                AttributeComparison::ExactField=>d.kind==DimensionKind::Exact,
            };
            ensure!(valid,"comparison rule inconsistent with dimension {}",d.id);
            ensure!(!rule.distinct_year_conflict || matches!(rule.comparison,AttributeComparison::OpenSemantic|AttributeComparison::OpenLiteral),"year guard requires open span");
            ensure!(d.concepts.iter().all(|c|c.aliases.is_empty()),"intent compiler must describe categories, not generate alias dictionaries");
            if d.kind==DimensionKind::Semantic {
                ensure!(!d.description.trim().is_empty(),"semantic dimension needs an extraction instruction");
                ensure!(d.concepts.iter().all(|c|!c.description.trim().is_empty()),"closed classes need descriptions");
            }
        }
        Ok(())
    }
}

/// An open vocabulary comparison is only a recommendation, never a canonical assertion.
pub trait AttributeComparator {
    fn compare(&mut self, description:&str, left:&str, right:&str)->Result<Relation>;
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntentAssessment {
    pub suggested_decision: Decision,
    pub evidence: Vec<crate::Evidence>,
}
/// Reject a candidate if a resolved, required equality dimension conflicts, even when another
/// dimension remains unknown. Match requires all active dimensions and no unexplained residue.
/// This is deliberately a suggestion: model confidence is not a calibrated identity probability.
fn single_year(s:&str)->Option<u32>{
    let years=crate::tokens(s).iter().filter(|s|s.len()==4).filter_map(|s|s.parse::<u32>().ok()).filter(|y|(1900..=2199).contains(y)).collect::<std::collections::BTreeSet<_>>();
    if years.len()==1 {years.iter().next().copied()}else{None}
}
pub fn assess_intent(plan:&IntentPlan, evaluation:&Evaluation, mut comparator:Option<&mut dyn AttributeComparator>)->Result<IntentAssessment>{
    if evaluation.override_applied {return Ok(IntentAssessment{suggested_decision:evaluation.decision,evidence:evaluation.evidence.clone()});}
    let schema=&plan.compiled.context.semantic;
    let (mut evidence,unknown)=if let Some(m)=&evaluation.model_assessment {
        (m.evidence.clone(),!m.left_profile.unknown.is_empty()||!m.right_profile.unknown.is_empty())
    } else {(evaluation.evidence.clone(),!evaluation.left_profile.unknown.is_empty()||!evaluation.right_profile.unknown.is_empty())};
    ensure!(evidence.len()==schema.dimensions.len(),"incomplete intent evidence");
    // Deterministic recognized values take precedence over model guesses on that dimension.
    for e in &mut evidence {
        let d=schema.dimensions.iter().find(|d|d.id==e.dimension).ok_or_else(||anyhow::anyhow!("evidence dimension not in intent plan"))?;
        if let Some(raw)=evaluation.evidence.iter().find(|r|r.dimension==e.dimension && r.relation==Relation::Conflict) {*e=raw.clone();}
        if d.kind==DimensionKind::Semantic && d.concepts.is_empty() && e.relation==Relation::Uncertain && e.left.len()==1 && e.right.len()==1 {
            let rule=plan.attribute_rules.iter().find(|r|r.dimension==d.id).ok_or_else(||anyhow::anyhow!("missing comparison rule"))?;
            let l=e.left.iter().next().unwrap(); let r=e.right.iter().next().unwrap();
            if let (Some(l),Some(r))=(l.strip_prefix("open:"),r.strip_prefix("open:")) {
                let years_differ=rule.distinct_year_conflict && matches!((single_year(l),single_year(r)),(Some(a),Some(b)) if a!=b);
                if years_differ || rule.comparison==AttributeComparison::OpenLiteral {e.relation=Relation::Conflict;}
                else if rule.comparison==AttributeComparison::OpenSemantic {
                    if let Some(c)=comparator.as_deref_mut(){e.relation=c.compare(&d.description,l,r)?;}
                }
            }
        }
    }
    let mut conflict=false;let mut resolved=true;let mut seen=false;
    for e in &evidence {
        let d=schema.dimensions.iter().find(|d|d.id==e.dimension).ok_or_else(||anyhow::anyhow!("evidence dimension not in intent plan"))?;
        if d.policy==Policy::Ignore {continue;}
        if d.required && e.relation==Relation::Conflict && e.left.len()==1 && e.right.len()==1 {conflict=true;}
        if e.relation==Relation::Equivalent || (e.relation==Relation::LeftNarrower && d.policy==Policy::LeftSubset) {seen=true;}
        else if d.required || !e.left.is_empty() || !e.right.is_empty() {resolved=false;}
    }
    let suggested_decision=if evaluation.override_applied || evaluation.decision!=Decision::Review {evaluation.decision} else if conflict {Decision::Reject} else if seen && resolved && !unknown {Decision::Match} else {Decision::Review};
    Ok(IntentAssessment{suggested_decision,evidence})
}

#[cfg(test)]
mod tests {
    use super::*;
    fn plan()->IntentPlan {
        let intent:MatchingIntent=serde_json::from_value(serde_json::json!({"left_description":"activities","right_description":"activities","match_description":"operation and product","left_schema":[{"name":"text"}],"right_schema":[{"name":"text"}]})).unwrap();
        let proposal:IntentProposal=serde_json::from_value(serde_json::json!({
            "semantic":{"id":"test","dimensions":[{"id":"activity","kind":"semantic","policy":"equal","required":true,"description":"operation","concepts":[{"id":"sale","description":"selling"},{"id":"production","description":"producing"}]},{"id":"product","kind":"semantic","policy":"equal","required":true,"description":"commodity","concepts":[]}],"stop_words":[]},
            "bindings":[{"dimension":"activity","left":["text"],"right":["text"]},{"dimension":"product","left":["text"],"right":["text"]}],"top_k":30,
            "attribute_rules":[{"dimension":"activity","comparison":"closed"},{"dimension":"product","comparison":"open_semantic"}]})).unwrap();
        IntentPlan::compile(intent,proposal,"mock".into()).unwrap()
    }
    fn record(id:&str,text:&str)->crate::Record {
        crate::Record{id:id.into(),fields:std::collections::BTreeMap::from([("text".into(),crate::FieldValue::Text(text.into()))])}
    }
    struct MockExtraction;
    impl crate::SemanticProvider for MockExtraction {
        fn extract(&mut self,r:&crate::ExtractionRequest)->Result<crate::ExtractionReport>{
            let spans=crate::tokens(&r.text).into_iter().filter(|t|["gas","газ","oil"].contains(&t.as_str())).map(|t|crate::ModelSpan{dimension:"product".into(),text:t,concept:None,confidence:1.0}).collect();
            Ok(crate::ExtractionReport{field:r.field.clone(),backend:"mock".into(),spans})
        }
    }
    struct MockComparator;
    impl AttributeComparator for MockComparator {
        fn compare(&mut self,_:&str,l:&str,r:&str)->Result<Relation>{Ok(if [l,r].contains(&"oil"){Relation::Conflict}else{Relation::Equivalent})}
    }
    #[test] fn sales_and_production_conflict_even_with_unresolved_product(){
        let p=plan();let state=p.activate(&p).unwrap();let left=record("l","sale gas");let right=record("r","production gas");
        let (raw,assessment)=p.evaluate(&state,&left,&right,None,None).unwrap();
        assert_eq!(raw.decision,Decision::Review); // legacy conservative decision remains unchanged
        assert_eq!(assessment.suggested_decision,Decision::Reject);
        let (_,same)=p.evaluate(&state,&left,&record("r2","sale gas"),None,None).unwrap();
        assert_eq!(same.suggested_decision,Decision::Review); // no unresolved false positive
    }
    #[test] fn open_spans_need_a_comparator_and_do_not_override_closed_conflict(){
        let p=plan();let state=p.activate(&p).unwrap();let mut extraction=MockExtraction;let mut comparator=MockComparator;
        let left=record("l","sale gas");let same=record("r","sale газ");
        let (_,a)=p.evaluate(&state,&left,&same,Some(&mut extraction),None).unwrap();assert_eq!(a.suggested_decision,Decision::Review);
        let (raw,a)=p.evaluate(&state,&left,&same,Some(&mut extraction),Some(&mut comparator)).unwrap();assert_eq!(raw.decision,Decision::Review);assert_eq!(a.suggested_decision,Decision::Match);
        let (_,a)=p.evaluate(&state,&left,&record("r2","production газ"),Some(&mut extraction),Some(&mut comparator)).unwrap();assert_eq!(a.suggested_decision,Decision::Reject);
        let (_,a)=p.evaluate(&state,&left,&record("r3","sale oil"),Some(&mut extraction),Some(&mut comparator)).unwrap();assert_eq!(a.suggested_decision,Decision::Reject);
        let mut changed=p.clone();changed.top_k=10;assert!(changed.activate(&p).is_err());
    }
    #[test] fn no_examples_in_intent_contract(){
        let x=serde_json::json!({"left_description":"a","right_description":"b","match_description":"c","left_schema":[],"right_schema":[],"left_samples":[]});
        assert!(serde_json::from_value::<MatchingIntent>(x).is_err());
        let x=serde_json::json!({"left_description":"a","right_description":"b","match_description":"c","left_schema":[{"name":"text","examples":["hidden"]}],"right_schema":[{"name":"text"}]});
        assert!(serde_json::from_value::<MatchingIntent>(x).is_err());
    }
}
