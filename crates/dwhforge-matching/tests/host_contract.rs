//! Consumer contracts for DWHQuery and LCI. No host dependency, network, model or database.
use dwhforge_matching::*;
use std::collections::BTreeMap;
use anyhow::Result;
fn record(id:&str,fields:&[(&str,FieldValue)])->Record{Record{id:id.into(),fields:fields.iter().map(|(k,v)|(k.to_string(),v.clone())).collect()}}
fn s(s:&str)->FieldValue{FieldValue::Text(s.into())}
fn req(left:&[&str],right:&[&str],description:&str,catalogs:&[&str])->CompileRequest{CompileRequest{intent:MatchingIntent{left_description:"source records".into(),right_description:"reference records".into(),match_description:description.into(),left_schema:left.iter().map(|n|IntentField{name:(*n).into()}).collect(),right_schema:right.iter().map(|n|IntentField{name:(*n).into()}).collect()},catalogs:catalogs.iter().map(|n|CatalogMetadata{namespace:(*n).into(),description:"host metadata".into()}).collect()}}
fn plan(r:CompileRequest,rules:Vec<MatchRule>,date:Option<&str>)->AssistedPlan{AssistedPlan::compile(r,ContextProposalV10{rules,as_of_field:date.map(str::to_owned)},"test-control".into()).unwrap()}
fn snap()->ReferenceSnapshot{ReferenceSnapshot{revision:"snapshot-1".into(),catalogs:vec![],facts:vec![]}}
fn exact()->AssistedPlan{plan(req(&["k"],&["k"],"same key",&[]),vec![MatchRule::Exact{left:"k".into(),right:"k".into()}],None)}
fn evaluate(p:&PreparedMatcher,l:&Record)->RankingResult{let o=SearchOptions::default();p.rank(&p.retrieve(l,o,None).unwrap(),o,None).unwrap()}
#[test]fn dwhq_stable_ids_and_output_tuple_owned_by_host(){
    let l=record("[\"A\",\"89\"]",&[("k",s("a"))]);let r=record("target:101",&[("k",s("a"))]);
    let outputs=BTreeMap::from([("target:101",vec!["101","legal name"])]);
    let p=PreparedMatcher::prepare(exact(),vec![r.clone()],snap(),None).unwrap();let x=evaluate(&p,&l);
    assert_eq!(x.left_id,l.id);assert_eq!(x.corridor,ReviewCorridor::Green);assert_eq!(outputs[x.candidates[0].right_id.as_str()],vec!["101","legal name"]);assert_eq!(p.right_record("target:101"),Some(&r));
    // Consumer controls draft/undo/publication. Evaluation cannot mutate the host's data.
    let mut draft=BTreeMap::new();assert!(draft.is_empty());draft.insert(l.id.clone(),x.candidates[0].right_id.clone());draft.remove(&l.id);assert!(draft.is_empty());
}
#[test]fn duplicates_ambiguous_not_green_and_manual_review_retains_both(){let p=PreparedMatcher::prepare(exact(),vec![record("b",&[("k",s("same"))]),record("a",&[("k",s("same"))])],snap(),None).unwrap();let r=evaluate(&p,&record("x",&[("k",s("same"))]));assert_eq!(r.corridor,ReviewCorridor::Red);assert_eq!(r.candidates.iter().map(|c|c.right_id.as_str()).collect::<Vec<_>>(),vec!["a","b"]);}
#[test]fn duplicate_ids_refused(){let r=record("a",&[("k",s("x"))]);assert!(PreparedMatcher::prepare(exact(),vec![r.clone(),r],snap(),None).is_err());}
#[test]fn shortlist_is_not_transferable_between_snapshots(){let l=record("l",&[("k",s("x"))]);let r=record("r",&[("k",s("x"))]);let a=PreparedMatcher::prepare(exact(),vec![r.clone()],snap(),None).unwrap();let b=PreparedMatcher::prepare(exact(),vec![r],snap(),None).unwrap();let o=SearchOptions::default();let short=a.retrieve(&l,o,None).unwrap();assert!(b.rank(&short,o,None).is_err());}
#[test]fn incomplete_search_cannot_be_green(){let p=PreparedMatcher::prepare(exact(),vec![record("a",&[("k",s("x"))]),record("b",&[("k",s("x"))])],snap(),None).unwrap();let o=SearchOptions{top_k:1,..Default::default()};let l=record("l",&[("k",s("x"))]);let s=p.retrieve(&l,o,None).unwrap();assert_eq!(s.result().compatible,2);let r=p.rank(&s,o,None).unwrap();assert!(!r.complete_candidate_search);assert_ne!(r.corridor,ReviewCorridor::Green);}
#[test]fn missing_fields_and_typed_identifiers(){let p=PreparedMatcher::prepare(exact(),vec![record("a",&[("k",s("001"))]),record("b",&[("k",FieldValue::Integer(1))])],snap(),None).unwrap();let r=evaluate(&p,&record("l",&[("k",s("001"))]));assert_eq!(r.candidates[0].right_id,"a");assert_eq!(r.candidates.len(),1);let r=evaluate(&p,&record("l",&[("k",FieldValue::Null)]));assert_eq!(r.candidates.len(),2);assert_eq!(r.corridor,ReviewCorridor::Red);}
#[test]fn financial_unknown_codes_and_calendar(){let p=plan(req(&["name"],&["label"],"strict instrument identity",&[]),vec![MatchRule::Structural{left:"name".into(),right:"label".into(),short_year_century:Some(2000)}],None);let right=[("same","XRT TTF January 27"),("different","ZBT TTF Jan 2027"),("year","XRT TTF Jan 2028"),("missing","TTF Jan 2027")].iter().map(|(id,v)|record(id,&[("label",s(v))])).collect();let p=PreparedMatcher::prepare(p,right,snap(),None).unwrap();let o=SearchOptions::default();let l=record("l",&[("name",s("XRT TTF Jan 2027"))]);let sh=p.retrieve(&l,o,None).unwrap();assert_eq!(sh.result().hard_excluded,2);let r=p.rank(&sh,o,None).unwrap();assert_eq!(r.candidates[0].right_id,"same");assert_eq!(r.candidates[1].right_id,"missing");assert_ne!(r.corridor,ReviewCorridor::Green);}
fn row(ns:&str,a:&str,id:&str,from:Option<&str>,to:Option<&str>)->CatalogRow{CatalogRow{namespace:ns.into(),alias:a.into(),canonical_id:id.into(),validity:Validity{from:from.map(str::to_owned),to:to.map(str::to_owned)}}}
#[test]fn scd2_as_of_boundaries_and_ambiguous_alias(){let p=plan(req(&["name","date"],&["code"],"historical entity",&["names","codes"]),vec![MatchRule::Canonical{left:"name".into(),right:"code".into(),left_namespace:"names".into(),right_namespace:"codes".into()}],Some("date"));let mut refs=snap();refs.catalogs=vec![row("names","Alpha","101",Some("2020-01-01"),Some("2024-01-01")),row("names","Alpha","205",Some("2024-01-01"),None),row("codes","101","101",None,None),row("codes","205","205",None,None)];let right=vec![record("101",&[("code",s("101"))]),record("205",&[("code",s("205"))])];let m=PreparedMatcher::prepare(p.clone(),right.clone(),refs.clone(),None).unwrap();for (d,id) in [("2023-12-31","101"),("2024-01-01","205")]{let r=evaluate(&m,&record("l",&[("name",s("Alpha")),("date",FieldValue::Date(d.into()))]));assert_eq!(r.candidates[0].right_id,id);assert_eq!(r.corridor,ReviewCorridor::Green);}let r=evaluate(&m,&record("l",&[("name",s("Alpha"))]));assert_eq!(r.corridor,ReviewCorridor::Red);refs.catalogs.push(row("names","Alpha","101",Some("2024-01-01"),None));let m=PreparedMatcher::prepare(p,right,refs,None).unwrap();let r=evaluate(&m,&record("l",&[("name",s("Alpha")),("date",s("2024-01-01"))]));assert_eq!(r.corridor,ReviewCorridor::Red);}
#[test]fn composite_department_and_region_feedback_is_host_fact(){let p=plan(req(&["name","region","date"],&["company","region"],"parent company in same region",&["names","codes"]),vec![MatchRule::Canonical{left:"region".into(),right:"region".into(),left_namespace:"names".into(),right_namespace:"codes".into()},MatchRule::Relation{left:vec!["name".into()],right:vec!["company".into()],condition:"belongs to".into(),exclusive:true}],Some("date"));let mut refs=snap();refs.catalogs=vec![row("names","ЯНАО","y",None,None),row("names","ХМАО","k",None,None),row("codes","89","y",None,None),row("codes","86","k",None,None)];refs.facts.push(HostFact{rule:1,left_id:"[north,89]".into(),right_id:"y".into(),decision:Decision::Match,validity:Validity{from:Some("2024-01-01".into()),to:None}});let right=vec![record("y",&[("company",s("Polar gas")),("region",s("89"))]),record("k",&[("company",s("Polar gas")),("region",s("86"))]),record("other",&[("company",s("Other")),("region",s("89"))])];let m=PreparedMatcher::prepare(p,right,refs,None).unwrap();let r=evaluate(&m,&record("[north,89]",&[("name",s("north")),("region",s("ЯНАО")),("date",s("2024-01-01"))]));assert_eq!(r.corridor,ReviewCorridor::Green);assert_eq!(r.candidates[0].right_id,"y");let r=evaluate(&m,&record("[north,86]",&[("name",s("north")),("region",s("ХМАО")),("date",s("2024-01-01"))]));assert_ne!(r.corridor,ReviewCorridor::Green);assert_eq!(r.candidates[0].right_id,"k");}
#[test]fn lci_compiler_port_and_directed_ranking(){struct Compiler;impl ContextCompiler for Compiler{fn identity(&self)->&str{"mock compiler"}fn propose(&mut self,r:&CompileRequest)->Result<ContextProposalV10>{assert_eq!(r.intent.left_schema[0].name,"name");Ok(ContextProposalV10{as_of_field:None,rules:vec![MatchRule::Relation{left:vec!["name".into()],right:vec!["company".into()],condition:r.intent.match_description.clone(),exclusive:true}]})}}let mut c=Compiler;let p=compile_context_plan(req(&["name"],&["company"],"belongs to",&[]),&mut c).unwrap();let m=PreparedMatcher::prepare(p,vec![record("r",&[("company",s("Parent"))])],snap(),None).unwrap();let l=record("l",&[("name",s("Division"))]);let o=SearchOptions::default();let sh=m.retrieve(&l,o,None).unwrap();let mut scorer=|a:&str,b:&str,c:&str,d:bool|{assert_eq!((a,b,c,d),("Division","Parent","belongs to",true));Ok(0.98)};let r=m.rank(&sh,o,Some(&mut scorer)).unwrap();assert_eq!(r.corridor,ReviewCorridor::Yellow);assert_eq!(r.candidates[0].evidence[0].decision,Decision::Review);}
#[test]fn plan_refuses_unknown_fields_and_compiler_examples(){let r=req(&["k"],&["k"],"identity",&[]);assert!(AssistedPlan::compile(r.clone(),ContextProposalV10{rules:vec![MatchRule::Exact{left:"not_a_field".into(),right:"k".into()}],as_of_field:None},"bad".into()).is_err());let mut j=serde_json::to_value(r).unwrap();j["examples"]=serde_json::json!([]);assert!(serde_json::from_value::<CompileRequest>(j).is_err());}
#[test]fn dense_retrieval_is_independent_of_ranking_and_encoder_identity(){
    struct E;impl Embedder for E{fn encode(&mut self,rows:&[String])->Result<Vec<Vec<f32>>>{Ok(rows.iter().map(|v|if v.contains("газ")||v.contains("natural gas"){vec![1.,0.]}else{vec![0.,1.]}).collect())}}
    let p=plan(req(&["k"],&["k"],"meaning",&[]),vec![MatchRule::Semantic{left:vec!["k".into()],right:vec!["k".into()],condition:"meaning".into()}],None);
    let mut e=E;let m=PreparedMatcher::prepare(p,vec![record("z-gold",&[("k",s("natural gas"))]),record("a-decoy",&[("k",s("нефть"))])],snap(),Some(("test-encoder",&mut e))).unwrap();let l=record("l",&[("k",s("газ"))]);let opts=SearchOptions{top_k:2,..Default::default()};
    assert!(m.retrieve(&l,opts,Some(("wrong",&mut e))).is_err());let sh=m.retrieve(&l,opts,Some(("test-encoder",&mut e))).unwrap();assert!(sh.result().shortlist.iter().any(|c|c.right_id=="z-gold"));let before=serde_json::to_value(sh.result()).unwrap();let mut scorer=|_:&str,r:&str,_:&str,_:bool|Ok(if r=="natural gas"{0.9}else{0.1});let ranked=m.rank(&sh,opts,Some(&mut scorer)).unwrap();assert_eq!(ranked.candidates[0].right_id,"z-gold");assert_eq!(before,serde_json::to_value(sh.result()).unwrap());assert_ne!(ranked.corridor,ReviewCorridor::Green);
}
#[test]fn context_switch_changes_ranking_without_changing_records(){
    let right=vec![record("product",&[("k",s("gas production"))]),record("operation",&[("k",s("oil sales"))])];let l=record("l",&[("k",s("gas sales"))]);
    for condition in ["product","operation"]{let p=plan(req(&["k"],&["k"],condition,&[]),vec![MatchRule::Semantic{left:vec!["k".into()],right:vec!["k".into()],condition:condition.into()}],None);let m=PreparedMatcher::prepare(p,right.clone(),snap(),None).unwrap();let o=SearchOptions::default();let sh=m.retrieve(&l,o,None).unwrap();let mut scorer=|_:&str,r:&str,c:&str,_:bool|Ok(if (c=="product"&&r=="gas production")||(c=="operation"&&r=="oil sales"){0.95}else{0.1});let ranked=m.rank(&sh,o,Some(&mut scorer)).unwrap();assert_eq!(ranked.candidates[0].right_id,condition);}
}
#[test]fn extraction_adapter_abstains_on_missing_and_refuses_invented_spans(){
    struct Extractor(bool);impl SemanticProvider for Extractor{fn extract(&mut self,r:&ExtractionRequest)->Result<ExtractionReport>{Ok(ExtractionReport{field:r.field.clone(),backend:"test".into(),spans:if self.0 {vec![ModelSpan{dimension:"aspect".into(),text:"invented".into(),concept:None,confidence:0.99}]}else{vec![]}})}}
    let mut m=ExtractedAttributeScorer{extractor:Some(Box::new(Extractor(false))),comparator:None,min_confidence:0.7};assert_eq!(m.score("gas sales","gas production","product",false).unwrap(),0.5);m.extractor=Some(Box::new(Extractor(true)));assert!(m.score("gas sales","gas production","product",false).is_err());
}

#[test]
fn dwhq_no_llm_rules_return_ranked_explained_real_candidates() {
    let request=req(&["name","region"],&["label","code"],"company and region",&["names","codes"]);
    let plan=compile_host_plan(request,ContextProposalV10{as_of_field:None,rules:vec![
        MatchRule::Canonical{left:"region".into(),right:"code".into(),left_namespace:"names".into(),right_namespace:"codes".into()},
        MatchRule::Semantic{left:vec!["name".into()],right:vec!["label".into()],condition:"company name".into()},
    ]}).unwrap();
    let mut refs=snap();refs.catalogs=vec![row("names","ЯНАО","y",None,None),row("codes","89","y",None,None),row("codes","86","k",None,None)];
    let right=vec![record("best",&[("label",s("Polar Gas")),("code",s("89"))]),record("other",&[("label",s("Another Company")),("code",s("89"))]),record("wrong_region",&[("label",s("Polar Gas")),("code",s("86"))])];
    let p=PreparedMatcher::prepare(plan,right,refs,None).unwrap();
    let result=evaluate(&p,&record("left",&[("name",s("Polar Gas")),("region",s("ЯНАО"))]));
    assert_eq!(result.hard_excluded_count,1);assert_eq!(result.right_total,3);assert_eq!(result.compatible_count,2);
    assert_eq!(result.candidates.len(),2);assert_eq!(result.candidates[0].right_id,"best");
    for (i,c) in result.candidates.iter().enumerate(){
        assert_eq!(c.rank,i+1);assert!(p.right_record(&c.right_id).is_some());assert_eq!(c.retrieval.right_id,c.right_id);
        assert_eq!(c.evidence.len(),2);assert!(c.evidence.iter().all(|e|e.detail.as_ref().is_some_and(|d|!d.explanation.is_empty())));
        assert_eq!(c.evidence[0].detail.as_ref().unwrap().left_canonical_id.as_deref(),Some("y"));
        assert_eq!(c.evidence[0].detail.as_ref().unwrap().right_canonical_id.as_deref(),Some("y"));
    }
    let wire=serde_json::to_value(&result).unwrap();assert_eq!(wire["candidates"][0]["rank"],1);
    assert_eq!(wire["reference_revision"],"snapshot-1");
    assert!(wire["score_semantics"].as_str().unwrap().contains("not a probability"));
}

#[test]
fn dwhq_compiler_is_host_injected_and_only_called_at_compile_time(){
    let mut calls=0;
    let mut compiler=HostContextCompiler{identity:"host-configured-model".into(),propose_fn:|r:&CompileRequest|{
        calls+=1;let j=serde_json::to_value(r)?;assert!(j.get("records").is_none());assert!(j.get("api_key").is_none());
        Ok(ContextProposalV10{rules:vec![MatchRule::Exact{left:"k".into(),right:"k".into()}],as_of_field:None})
    }};
    let plan=compile_context_plan(req(&["k"],&["k"],"same key",&[]),&mut compiler).unwrap();
    drop(compiler);assert_eq!(calls,1);
    let p=PreparedMatcher::prepare(plan,vec![record("r",&[("k",s("x"))])],snap(),None).unwrap();
    for i in 0..3 {let result=evaluate(&p,&record(&format!("l{i}"),&[("k",s("x"))]));assert_eq!(result.candidates[0].right_id,"r");}
    assert_eq!(calls,1);
}

struct MockLargeModel { calls:usize, mode:&'static str }
impl LlmProvider for MockLargeModel {
    fn identity(&self)->&str{"host-model"}
    fn rank(&mut self,r:&LlmRankRequest)->Result<LlmRankResponse>{
        self.calls+=1;
        assert!(r.left_values.get("unused").is_none());
        assert!(r.candidates.iter().all(|c|!c.values.contains_key("unused")));
        if self.mode=="failure"{anyhow::bail!("private credential must not appear in result")}
        let mut a:Vec<_>=r.candidates.iter().map(|c|LlmRankAssessment{token:c.token.clone(),score:if c.values["k"]==s("translated"){1.0}else{0.0},explanation:"unverified model rationale".into()}).collect();
        if self.mode=="invalid"{a[0].token="invented-id".into();}
        if self.mode=="duplicate"{a[1].token=a[0].token.clone();}
        if self.mode=="nan"{a[0].score=f64::NAN;}
        Ok(LlmRankResponse{assessments:a})
    }
}
fn llm_panel()->(PreparedMatcher,Record){
    let p=compile_host_plan(req(&["k","region","unused"],&["k","region","unused"],"same concept and region",&[]),ContextProposalV10{as_of_field:None,rules:vec![MatchRule::Exact{left:"region".into(),right:"region".into()},MatchRule::Semantic{left:vec!["k".into()],right:vec!["k".into()],condition:"concept".into()}]}).unwrap();
    let m=PreparedMatcher::prepare(p,vec![record("near",&[("k",s("term")),("region",s("89"))]),record("gold",&[("k",s("translated")),("region",s("89")),("unused",s("secret"))]),record("excluded",&[("k",s("term")),("region",s("86"))])],snap(),None).unwrap();
    (m,record("left",&[("k",s("term")),("region",s("89")),("unused",s("secret"))]))
}
#[test]fn host_llm_is_opt_in_and_bounded_rerank_preserves_identity(){
    let (m,l)=llm_panel();let o=SearchOptions::default();let sh=m.retrieve(&l,o,None).unwrap();let local=m.rank(&sh,o,None).unwrap();
    let mut model=MockLargeModel{calls:0,mode:"ok"};let mut session=LlmEnhancementSession::new(LlmEnhancementPolicy::default()).unwrap();
    let blocked=m.rank_enhanced(&sh,o,None,&mut session,Some(&mut model)).unwrap();assert_eq!(blocked.enhancement,LlmEnhancementStatus::NotPermitted);assert_eq!(model.calls,0);
    let mut session=LlmEnhancementSession::new(LlmEnhancementPolicy{allow_record_disclosure:true,max_calls:1,weight:0.9,..Default::default()}).unwrap();
    let ranked=m.rank_enhanced(&sh,o,None,&mut session,Some(&mut model)).unwrap();assert_eq!(ranked.enhancement,LlmEnhancementStatus::Applied);assert_eq!(ranked.candidates[0].right_id,"gold");assert_eq!(ranked.corridor,ReviewCorridor::Red);
    assert_eq!(ranked.hard_excluded_count,1);assert_eq!(ranked.candidates.len(),local.candidates.len());assert!(ranked.candidates.iter().all(|c|c.llm_evidence.is_some()&&c.evidence.len()==2));
    assert!(ranked.candidates.iter().all(|c|local.candidates.iter().any(|a|a.right_id==c.right_id&&a.score==c.local_score)));
    let next=m.rank_enhanced(&sh,o,None,&mut session,Some(&mut model)).unwrap();assert_eq!(next.enhancement,LlmEnhancementStatus::BudgetExhausted);assert_eq!(model.calls,1);assert_eq!(session.calls(),1);
}
#[test]fn host_llm_failures_are_atomic_and_preserve_local_candidates(){
    let (m,l)=llm_panel();let o=SearchOptions::default();let sh=m.retrieve(&l,o,None).unwrap();let local=m.rank(&sh,o,None).unwrap();
    for mode in ["failure","invalid","duplicate","nan"]{
        let mut provider=MockLargeModel{calls:0,mode};let mut s=LlmEnhancementSession::new(LlmEnhancementPolicy{allow_record_disclosure:true,..Default::default()}).unwrap();
        let result=m.rank_enhanced(&sh,o,None,&mut s,Some(&mut provider)).unwrap();
        assert_eq!(result.enhancement,if mode=="failure"{LlmEnhancementStatus::ProviderFailed}else{LlmEnhancementStatus::InvalidResponse});assert_eq!(s.calls(),1);
        assert_eq!(serde_json::to_value(&result.candidates).unwrap(),serde_json::to_value(&local.candidates).unwrap());assert_eq!(result.corridor,local.corridor);
        assert!(!serde_json::to_string(&result).unwrap().contains("private credential"));
    }
    let mut s=LlmEnhancementSession::new(LlmEnhancementPolicy{allow_record_disclosure:true,..Default::default()}).unwrap();assert_eq!(m.rank_enhanced(&sh,o,None,&mut s,None).unwrap().enhancement,LlmEnhancementStatus::NoProvider);
}
#[test]fn deterministic_result_never_calls_large_model(){
    let m=PreparedMatcher::prepare(exact(),vec![record("r",&[("k",s("x"))])],snap(),None).unwrap();let o=SearchOptions::default();let l=record("l",&[("k",s("x"))]);let sh=m.retrieve(&l,o,None).unwrap();let mut s=LlmEnhancementSession::new(LlmEnhancementPolicy{allow_record_disclosure:true,..Default::default()}).unwrap();let mut provider=MockLargeModel{calls:0,mode:"ok"};
    let r=m.rank_enhanced(&sh,o,None,&mut s,Some(&mut provider)).unwrap();assert_eq!(r.enhancement,LlmEnhancementStatus::NotNeeded);assert_eq!(provider.calls,0);assert_eq!(r.corridor,ReviewCorridor::Green);
}
#[test]fn jaro_winkler_ablation_is_bounded_and_uses_same_candidates(){
    assert!((jaro_winkler_similarity("MARTHA","MARHTA")-0.9611111111111111).abs()<1e-8);
    assert_eq!(jaro_winkler_similarity("",""),0.0);
    assert_eq!(jaro_winkler_similarity("ЯНАО","янао"),1.0);
    let (m,l)=llm_panel();let o=SearchOptions{jaro_winkler:true,..Default::default()};let sh=m.retrieve(&l,o,None).unwrap();let r=m.rank(&sh,o,None).unwrap();assert_eq!(r.hard_excluded_count,1);assert_eq!(r.candidates[0].right_id,"near");assert_eq!(r.candidates[0].evidence[1].source,"jaro_winkler_baseline");
}
#[test]fn host_llm_candidate_and_payload_caps_do_not_call_provider(){
    let (m,l)=llm_panel();let o=SearchOptions::default();let sh=m.retrieve(&l,o,None).unwrap();
    let mut provider=MockLargeModel{calls:0,mode:"ok"};
    for (cap,bytes,status) in [(1,8192,LlmEnhancementStatus::CandidateLimit),(30,1,LlmEnhancementStatus::RequestTooLarge)]{
        let mut session=LlmEnhancementSession::new(LlmEnhancementPolicy{allow_record_disclosure:true,max_candidates:cap,max_request_bytes:bytes,..Default::default()}).unwrap();
        let result=m.rank_enhanced(&sh,o,None,&mut session,Some(&mut provider)).unwrap();assert_eq!(result.enhancement,status);assert_eq!(session.calls(),0);assert_eq!(result.candidates.len(),2);
    }
    assert_eq!(provider.calls,0);
}

#[test]
fn quantity_gate_is_explicit_and_returns_normalized_evidence() {
    let request=req(&["item"],&["label"],"same type and exact capacity",&[]);
    let rules=vec![MatchRule::Semantic{left:vec!["item".into()],right:vec!["label".into()],condition:"same type".into()},MatchRule::Quantity{left:"item".into(),right:"label".into(),dimension:QuantityDimension::Volume}];
    let right=vec![record("good",&[("label",s("Наконечник 0,1 мл"))]),record("wrong",&[("label",s("Pipette tip 1000 µL"))]),record("missing",&[("label",s("Pipette tip"))]),record("range",&[("label",s("Pipette tip 100–200 µL"))])];
    let left=record("l",&[("item",s("Pipette tip 100 µL"))]);
    let m=PreparedMatcher::prepare(plan(request.clone(),rules.clone(),None),right.clone(),snap(),None).unwrap();
    let o=SearchOptions::default();let sh=m.retrieve(&left,o,None).unwrap();assert_eq!(sh.result().hard_excluded,1);
    let mut scorer=|_:&str,r:&str,_:&str,_:bool|{assert!(!r.contains("1000"));Ok(if r.contains("Наконечник"){0.7}else{0.99})};
    let ranked=m.rank(&sh,o,Some(&mut scorer)).unwrap();assert_eq!(ranked.candidates[0].right_id,"good");assert_ne!(ranked.corridor,ReviewCorridor::Green);
    let ev=&ranked.candidates[0].evidence[1];assert_eq!(ev.decision,Decision::Match);let d=ev.detail.as_ref().unwrap();assert!(d.left_quantity.is_some());assert_eq!(d.left_quantity,d.right_quantity);
    for c in ranked.candidates.iter().filter(|c|c.right_id!="good"){assert_eq!(c.evidence[1].decision,Decision::Review);}
    // Same physical data, capacity omitted from the explicit plan: no quantity gate.
    let m=PreparedMatcher::prepare(plan(request,vec![rules[0].clone()],None),right,snap(),None).unwrap();assert_eq!(m.retrieve(&left,o,None).unwrap().result().hard_excluded,0);
}

#[test]
fn minimum_aggregation_uses_weakest_aspect_without_claiming_identity() {
    let rules=vec![MatchRule::Semantic{left:vec!["k".into()],right:vec!["k".into()],condition:"kind".into()},MatchRule::Semantic{left:vec!["k".into()],right:vec!["k".into()],condition:"quantity".into()}];
    let m=PreparedMatcher::prepare(plan(req(&["k"],&["k"],"kind and quantity",&[]),rules,None),vec![record("a",&[("k",s("a"))]),record("b",&[("k",s("b"))])],snap(),None).unwrap();
    let l=record("l",&[("k",s("x"))]);
    for (aggregation,winner) in [(RankAggregation::Mean,"a"),(RankAggregation::Minimum,"b")] {
        let o=SearchOptions{aggregation,..Default::default()};let sh=m.retrieve(&l,o,None).unwrap();
        let mut scorer=|_:&str,r:&str,c:&str,_:bool|Ok(match (r,c){("a","kind")=>1.0,("a",_)=>0.5,_=>0.7});
        let result=m.rank(&sh,o,Some(&mut scorer)).unwrap();assert_eq!(result.candidates[0].right_id,winner);assert_ne!(result.corridor,ReviewCorridor::Green);
    }
}

#[test]
fn compile_once_then_execute_many_with_no_provider() {
    let mut count=0;
    let mut compiler=HostContextCompiler{identity:"mock-host".into(),propose_fn:|r:&CompileRequest|{count+=1;assert_eq!(r.intent.left_schema[0].name,"item");Ok(ContextProposalV10{rules:vec![MatchRule::Quantity{left:"item".into(),right:"label".into(),dimension:QuantityDimension::Volume}],as_of_field:None})}};
    let p=compile_context_plan(req(&["item"],&["label"],"same volume",&[]),&mut compiler).unwrap();drop(compiler);
    let p:AssistedPlan=serde_json::from_str(&serde_json::to_string(&p).unwrap()).unwrap();
    let m=PreparedMatcher::prepare(p,vec![record("r",&[("label",s("1 mL"))])],snap(),None).unwrap();
    for v in ["1000 µL","1 мл","0.001 L"]{assert_eq!(evaluate(&m,&record("l",&[("item",s(v))])).candidates[0].right_id,"r");}
    assert_eq!(count,1);
}
