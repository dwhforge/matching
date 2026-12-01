use dwhforge_matching::*;
use anyhow::Result;
use serde::de::DeserializeOwned;

fn fixture<T:DeserializeOwned>(name:&str)->T {
    let path=std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/v03").join(name);
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}
// Deterministic test double: exercises the provider boundary, not model quality.
struct SpanProvider { invalid: bool }
impl SemanticProvider for SpanProvider {
    fn extract(&mut self, request:&ExtractionRequest)->Result<ExtractionReport> {
        let spans=if request.text == "э/э" {vec![ModelSpan{dimension:"product".into(),concept:Some("electricity".into()),text:if self.invalid {"hallucination".into()} else {request.text.clone()},confidence:0.99}]} else {vec![]};
        Ok(ExtractionReport{field:request.field.clone(),backend:"test-double".into(),spans})
    }
}
#[test]
fn semantic_hypotheses_are_gated_and_reusable_offline() {
    let mut state=MappingState::new(fixture("learning-context.json")).unwrap();
    let feedback:Vec<Example>=fixture("feedback.json");
    let validation:Vec<Example>=fixture("validation.json");
    let cfg:LearningConfig=fixture("learning-config.json");
    let e=&validation[0];
    let mut provider=SpanProvider{invalid:false};
    let prediction=state.evaluate(&e.left,&e.right,Some(&mut provider)).unwrap();
    assert_eq!(prediction.decision,Decision::Review);
    assert_eq!(prediction.model_assessment.unwrap().suggested_decision,Decision::Match);
    state.record_batch(feedback).unwrap();
    let before=serde_json::to_vec(&state).unwrap();
    assert!(state.retrain(&cfg,&validation,LearningServices{semantic:Some(&mut SpanProvider{invalid:true}),..Default::default()}).is_err());
    assert_eq!(before,serde_json::to_vec(&state).unwrap());
    let report=state.retrain(&cfg,&validation,LearningServices{semantic:Some(&mut provider),..Default::default()}).unwrap();
    assert!(!report.model_proposals.is_empty());
    assert_eq!(state.evaluate(&e.left,&e.right,None).unwrap().decision,Decision::Match);
    let restored:MappingState=serde_json::from_slice(&serde_json::to_vec(&state).unwrap()).unwrap();
    assert_eq!(restored.evaluate(&e.left,&e.right,None).unwrap().decision,Decision::Match);
}
#[test]
fn selective_undo_preserves_unrelated_learned_aliases() {
    let mut state=MappingState::new(fixture("bilingual-context.json")).unwrap();
    let feedback:Vec<Example>=fixture("bilingual-feedback1.json");
    let validation:Vec<Example>=fixture("bilingual-validation.json");
    let cfg=fixture("learning-config.json");
    state.record_batch(feedback.clone()).unwrap();
    state.retrain(&cfg,&validation,LearningServices::default()).unwrap();
    assert!(state.aliases().iter().any(|a| a.text=="сбыт"));
    assert!(state.aliases().iter().any(|a| a.text=="procurement"));
    state.undo(&feedback[0].left,&feedback[0].right).unwrap();
    assert!(!state.aliases().iter().any(|a| a.text=="сбыт"));
    assert!(state.aliases().iter().any(|a| a.text=="procurement"));
}
#[test]
fn automatic_partition_is_stable_and_group_disjoint() {
    let all:Vec<Example>=fixture("bilingual-feedback1.json");
    let (train,gate)=split_feedback(&all);
    assert_eq!(train.len()+gate.len(),all.len());
    assert!(train.iter().all(|e|gate.iter().all(|g|e.group!=g.group)));
    assert_eq!((train,gate),split_feedback(&all));
}

#[test]
fn automatic_feedback_suggests_without_promoting_and_undo_invalidates() {
    let mut state=MappingState::new(fixture("bilingual-context.json")).unwrap();
    let feedback:Vec<Example>=fixture("bilingual-feedback1.json");
    let cfg=fixture("learning-config.json");
    state.record_batch(feedback.clone()).unwrap();
    let report=state.retrain(&cfg,&[],LearningServices::default()).unwrap();
    assert!(report.accepted.is_empty());
    assert!(state.pending_aliases().iter().any(|a|a.text=="сбыт"));
    let checks:Vec<Example>=fixture("bilingual-validation.json");
    let e=&checks[0];
    let r=state.evaluate(&e.left,&e.right,None).unwrap();
    assert_eq!(r.decision,Decision::Review);
    assert_eq!(r.suggested_decision(),Decision::Match);
    let restored:MappingState=serde_json::from_slice(&serde_json::to_vec(&state).unwrap()).unwrap();
    assert_eq!(restored.evaluate(&e.left,&e.right,None).unwrap().suggested_decision(),Decision::Match);
    state.undo(&feedback[0].left,&feedback[0].right).unwrap();
    assert!(state.pending_aliases().is_empty());
    assert_eq!(state.evaluate(&e.left,&e.right,None).unwrap().suggested_decision(),Decision::Review);
}

struct FailedKnowledge;
impl KnowledgeProvider for FailedKnowledge {
    fn propose_context(&mut self,_:&ContextRequest)->Result<MatchingContext>{anyhow::bail!("worker failed")}
    fn propose_aliases(&mut self,_:&MatchingContext,_:&[Example])->Result<Vec<Alias>>{anyhow::bail!("worker failed")}
}
#[test]
fn knowledge_failure_keeps_deterministic_learning_available() {
    let mut state=MappingState::new(fixture("bilingual-context.json")).unwrap();
    let feedback:Vec<Example>=fixture("bilingual-feedback1.json");
    let validation:Vec<Example>=fixture("bilingual-validation.json");
    state.record_batch(feedback).unwrap();
    let report=state.retrain(&fixture("learning-config.json"),&validation,LearningServices{knowledge:Some(&mut FailedKnowledge),..Default::default()}).unwrap();
    assert_eq!(report.provider_errors.len(),1);
    assert!(!report.accepted.is_empty());
}
