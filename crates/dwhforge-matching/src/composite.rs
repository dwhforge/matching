//! Field-aware matching: hard predicates, calibrated semantic equality and directed facts.
//! Canonical catalogs and relation facts are supplied by the host, never invented by an LLM.
use crate::{ConditionalThresholds, Decision, FieldValue, Record};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

fn norm(s: &str) -> String { s.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase() }
fn field(r: &Record, name: &str) -> Option<String> {
    r.fields.get(name)?.text().filter(|s| !s.trim().is_empty())
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CanonicalCatalog {
    // namespace -> normalized alias -> set of canonical ids. Collisions remain ambiguous.
    aliases: BTreeMap<String, BTreeMap<String, BTreeSet<String>>>,
}
impl CanonicalCatalog {
    pub fn insert(&mut self, namespace: &str, alias: &str, id: &str) -> Result<()> {
        ensure!(!namespace.is_empty() && !alias.trim().is_empty() && !id.is_empty(), "empty catalog entry");
        self.aliases.entry(namespace.into()).or_default().entry(norm(alias)).or_default().insert(id.into());
        Ok(())
    }
    pub fn resolve(&self, namespace: &str, alias: &str) -> Option<&str> {
        let ids = self.aliases.get(namespace)?.get(&norm(alias))?;
        if ids.len() == 1 { ids.iter().next().map(String::as_str) } else { None }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag="kind", rename_all="snake_case")]
pub enum RelationKeyField { Text { field: String }, Canonical { field: String, namespace: String } }
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag="kind", rename_all="snake_case")]
pub enum CompositePredicate {
    Exact { left: String, right: String },
    Canonical { left: String, right: String, left_namespace: String, right_namespace: String },
    Semantic { left: String, right: String, condition: String },
    Relation { scope: String, key: Vec<RelationKeyField>, left: String, right: String, condition: String, exclusive: bool },
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompositePlan { pub id: String, pub flat_condition: String, pub predicates: Vec<CompositePredicate> }
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RelationFact { pub decision: Decision, pub source: String }
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RelationStore { facts: BTreeMap<String, BTreeMap<String, RelationFact>> }
fn relation_key(scope: &str, key: &[RelationKeyField], left: &Record, catalog: &CanonicalCatalog) -> Option<String> {
    if scope.is_empty() || key.is_empty() { return None; }
    let vals = key.iter().map(|k| match k {
        RelationKeyField::Text { field: f } => field(left, f).map(|v| norm(&v)),
        RelationKeyField::Canonical { field: f, namespace } => field(left, f).and_then(|v| catalog.resolve(namespace, &v).map(str::to_owned)),
    }).collect::<Option<Vec<_>>>()?;
    serde_json::to_string(&(scope, vals)).ok()
}
impl RelationStore {
    /// Caller is responsible for authorizing feedback and keeping scope immutable/versioned.
    pub fn confirm(&mut self, predicate: &CompositePredicate, left: &Record, right: &Record, catalog: &CanonicalCatalog, decision: Decision, source: &str) -> Result<()> {
        let CompositePredicate::Relation { scope, key, exclusive, .. } = predicate else { anyhow::bail!("not a relation"); };
        ensure!(decision != Decision::Review && !right.id.is_empty() && !source.is_empty(), "invalid confirmed fact");
        let key = relation_key(scope, key, left, catalog).ok_or_else(|| anyhow::anyhow!("incomplete or ambiguous relation key"))?;
        let row = self.facts.entry(key).or_default();
        if let Some(old) = row.get(&right.id) { ensure!(old.decision == decision, "conflicting confirmed fact"); return Ok(()); }
        ensure!(!*exclusive || decision != Decision::Match || !row.values().any(|f| f.decision == Decision::Match), "conflicting exclusive relation");
        row.insert(right.id.clone(), RelationFact { decision, source: source.into() }); Ok(())
    }
    fn lookup(&self, key: &str, target: &str, exclusive: bool) -> Option<RelationFact> {
        let row = self.facts.get(key)?;
        if let Some(f) = row.get(target) { return Some(f.clone()); }
        if exclusive && row.values().any(|f| f.decision == Decision::Match) {
            return Some(RelationFact { decision: Decision::Reject, source: "confirmed_exclusive_other_target".into() });
        }
        None
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompositeEvidence { pub predicate: usize, pub decision: Decision, pub source: String, pub score: Option<f64> }
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompositeResult { pub decision: Decision, pub evidence: Vec<CompositeEvidence> }
impl CompositePlan {
    pub fn validate(&self) -> Result<()> {
        ensure!(!self.id.is_empty() && !self.flat_condition.trim().is_empty() && !self.predicates.is_empty(), "empty composite plan");
        for p in &self.predicates { match p {
            CompositePredicate::Exact { left, right } => ensure!(!left.is_empty() && !right.is_empty(), "empty exact field"),
            CompositePredicate::Canonical { left, right, left_namespace, right_namespace } => ensure!([left,right,left_namespace,right_namespace].iter().all(|s| !s.is_empty()), "empty canonical binding"),
            CompositePredicate::Semantic { left, right, condition } => ensure!([left,right,condition].iter().all(|s| !s.trim().is_empty()), "empty semantic binding"),
            CompositePredicate::Relation { scope, key, left, right, condition, .. } => { ensure!(!scope.is_empty() && !key.is_empty() && [left,right,condition].iter().all(|s| !s.trim().is_empty()), "empty relation binding"); for k in key { match k { RelationKeyField::Text { field } => ensure!(!field.is_empty(), "empty relation key field"), RelationKeyField::Canonical { field, namespace } => ensure!(!field.is_empty() && !namespace.is_empty(), "empty canonical relation key") } } }
        }} Ok(())
    }
    /// Hard REJECT short-circuits before any inference. Unknowns never become equality.
    /// The scorer receives direction=true ONLY for a directed relation proposal.
    /// Such a proposal is diagnostic evidence, not proof of company ownership or taxonomy.
    pub fn evaluate<F>(&self, left: &Record, right: &Record, catalog: &CanonicalCatalog, store: &RelationStore, thresholds: &ConditionalThresholds, mut score: F) -> Result<CompositeResult>
    where F: FnMut(&str, &str, &str, bool) -> Result<Option<f64>> {
        self.validate()?;
        ensure!(!left.id.is_empty() && !right.id.is_empty(), "empty record id");
        let mut evidence = Vec::new();
        for hard in [true,false] {
            for (i,p) in self.predicates.iter().enumerate() {
                if hard != matches!(p,CompositePredicate::Exact{..}|CompositePredicate::Canonical{..}) {continue;}
                let (d,source,s) = match p {
                    CompositePredicate::Exact { left: l, right: r } => {
                        let a = left.fields.get(l).unwrap_or(&FieldValue::Null).exact_key()?;
                        let b = right.fields.get(r).unwrap_or(&FieldValue::Null).exact_key()?;
                        (equal(a,b),"exact".into(),None)
                    },
                    CompositePredicate::Canonical { left:l,right:r,left_namespace,right_namespace } => {
                        let a=field(left,l).and_then(|v|catalog.resolve(left_namespace,&v).map(str::to_owned));
                        let b=field(right,r).and_then(|v|catalog.resolve(right_namespace,&v).map(str::to_owned));
                        (equal(a,b),"canonical_lookup".into(),None)
                    },
                    CompositePredicate::Semantic { left:l,right:r,condition } => {
                        match (field(left,l),field(right,r)) {
                            (Some(a),Some(b)) => {let s=score(&a,&b,condition,false)?; (s.map(|v|thresholds.decide(v)).unwrap_or(Decision::Review),"semantic_score".into(),s)},
                            _ => (Decision::Review,"missing_semantic_field".into(),None),
                        }
                    },
                    CompositePredicate::Relation {scope,key,left:l,right:r,condition,exclusive} => {
                        let fact=relation_key(scope,key,left,catalog).and_then(|k|store.lookup(&k,&right.id,*exclusive));
                        if let Some(f)=fact {(f.decision,f.source,None)} else {
                            let s=match (field(left,l),field(right,r)) {(Some(a),Some(b))=>score(&a,&b,condition,true)?,_=>None};
                            (Decision::Review,"unconfirmed_relation".into(),s)
                        }
                    }
                };
                evidence.push(CompositeEvidence{predicate:i,decision:d,source,score:s});
                if d==Decision::Reject {return Ok(CompositeResult{decision:d,evidence});}
            }
        }
        let decision=if evidence.iter().all(|e|e.decision==Decision::Match){Decision::Match}else{Decision::Review};
        Ok(CompositeResult{decision,evidence})
    }
    /// Feedback cannot create a positive fact violating a hard requirement.
    pub fn confirm_relation(&self, left: &Record, right: &Record, catalog: &CanonicalCatalog, store: &mut RelationStore, decision: Decision, source: &str) -> Result<()> {
        let rels: Vec<_> = self.predicates.iter().filter(|p|matches!(p,CompositePredicate::Relation{..})).collect();
        ensure!(rels.len()==1,"confirmation requires exactly one relation predicate");
        if decision==Decision::Match {
            let hard=Self{id:self.id.clone(),flat_condition:self.flat_condition.clone(),predicates:self.predicates.iter().filter(|p|matches!(p,CompositePredicate::Exact{..}|CompositePredicate::Canonical{..})).cloned().collect()};
            if !hard.predicates.is_empty() {ensure!(hard.evaluate(left,right,catalog,store,&Default::default(),|_,_,_,_|Ok(None))?.decision==Decision::Match,"hard predicates must be confirmed before positive feedback");}
        }
        store.confirm(rels[0],left,right,catalog,decision,source)
    }
}
fn equal<T: PartialEq>(a: Option<T>,b:Option<T>)->Decision {match (a,b){(Some(a),Some(b)) if a==b=>Decision::Match,(Some(_),Some(_))=>Decision::Reject,_=>Decision::Review}}

/// Canonical blocking retains unresolved right records and never drops candidates for an
/// unresolved left key. It does not claim semantic retrieval recall.
pub struct CanonicalBlockIndex { buckets: BTreeMap<String,Vec<usize>>, unknown: Vec<usize>, size: usize }
impl CanonicalBlockIndex {
    pub fn build(records:&[Record],field_name:&str,namespace:&str,catalog:&CanonicalCatalog)->Self {
        let mut out=Self{buckets:BTreeMap::new(),unknown:vec![],size:records.len()};
        for (i,r) in records.iter().enumerate(){match field(r,field_name).and_then(|v|catalog.resolve(namespace,&v).map(str::to_owned)){Some(k)=>out.buckets.entry(k).or_default().push(i),None=>out.unknown.push(i)}} out
    }
    pub fn candidates(&self,left:&Record,field_name:&str,namespace:&str,catalog:&CanonicalCatalog)->Vec<usize>{
        match field(left,field_name).and_then(|v|catalog.resolve(namespace,&v).map(str::to_owned)) {None=>(0..self.size).collect(),Some(k)=>{let mut out=self.buckets.get(&k).cloned().unwrap_or_default();out.extend_from_slice(&self.unknown);out.sort_unstable();out}}
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateResolution { pub decision: Decision, pub target: Option<String> }
/// No arbitrary winner for multiple accepted or still unresolved candidates. Input must be
/// a complete candidate panel after sound blocking, not merely an arbitrary top-k sample.
pub fn resolve_composite_candidates(candidates: &[(String, Decision)]) -> Result<CandidateResolution> {
    ensure!(!candidates.is_empty(), "empty candidate panel");
    let ids: BTreeSet<_> = candidates.iter().map(|(id,_)|id).collect();
    ensure!(ids.len()==candidates.len() && ids.iter().all(|id|!id.is_empty()), "invalid candidate identities");
    let matches: Vec<_> = candidates.iter().filter(|(_,d)|*d==Decision::Match).collect();
    Ok(if matches.len()==1 && candidates.iter().all(|(_,d)|*d!=Decision::Review) {
        CandidateResolution{decision:Decision::Match,target:Some(matches[0].0.clone())}
    } else if candidates.iter().all(|(_,d)|*d==Decision::Reject) {
        CandidateResolution{decision:Decision::Reject,target:None}
    } else {CandidateResolution{decision:Decision::Review,target:None}})
}

#[cfg(test)] mod tests {
    use super::*;
    fn record(id:&str,name:&str,region:Option<&str>)->Record {Record{id:id.into(),fields:BTreeMap::from([("name".into(),FieldValue::Text(name.into())),("region".into(),region.map(|v|FieldValue::Text(v.into())).unwrap_or(FieldValue::Null))])}}
    fn catalog()->CanonicalCatalog {let mut c=CanonicalCatalog::default();for (ns,a,id) in [("names","ЯНАО","a"),("names","Yamal","a"),("names","ХМАО","b"),("codes","89","a"),("codes","86","b"),("names","Север","a"),("names","Север","b")] {c.insert(ns,a,id).unwrap();}c}
    fn region()->CompositePredicate {CompositePredicate::Canonical{left:"region".into(),right:"region".into(),left_namespace:"names".into(),right_namespace:"codes".into()}}
    fn relation(exclusive:bool)->CompositePredicate {CompositePredicate::Relation{scope:"owner-v1".into(),key:vec![RelationKeyField::Text{field:"name".into()},RelationKeyField::Canonical{field:"region".into(),namespace:"names".into()}],left:"name".into(),right:"name".into(),condition:"belongs to".into(),exclusive}}
    fn plan(predicates:Vec<CompositePredicate>)->CompositePlan {CompositePlan{id:"test".into(),flat_condition:"condition".into(),predicates}}
    #[test] fn hard_conflict_short_circuits_even_if_semantic_first() {let p=plan(vec![CompositePredicate::Semantic{left:"name".into(),right:"name".into(),condition:"same company".into()},region()]);let r=p.evaluate(&record("a","same",Some("ЯНАО")),&record("b","same",Some("86")),&catalog(),&Default::default(),&Default::default(),|_,_,_,_|panic!("must not infer")).unwrap();assert_eq!(r.decision,Decision::Reject);}
    #[test] fn unknown_and_ambiguous_codes_never_equal() {let p=plan(vec![region()]);for (l,r,e) in [("Yamal","89",Decision::Match),("Север","89",Decision::Review),("999","999",Decision::Review),("ХМАО","89",Decision::Reject),("ЯНАО","089",Decision::Review)]{assert_eq!(p.evaluate(&record("l","x",Some(l)),&record("r","x",Some(r)),&catalog(),&Default::default(),&Default::default(),|_,_,_,_|Ok(None)).unwrap().decision,e);}}
    #[test] fn unconfirmed_relation_is_not_inferred_fact() {let p=plan(vec![region(),relation(true)]);let r=p.evaluate(&record("l","dept",Some("ЯНАО")),&record("r","corp",Some("89")),&catalog(),&Default::default(),&ConditionalThresholds{match_min:Some(0.5),reject_max:Some(0.1)},|a,b,_,d|{assert!(d);assert_eq!((a,b),("dept","corp"));Ok(Some(1.0))}).unwrap();assert_eq!(r.decision,Decision::Review);assert_eq!(r.evidence[1].score,Some(1.0));}
    #[test] fn feedback_persists_and_is_scoped() {let p=plan(vec![region(),relation(true)]);let c=catalog();let mut s=RelationStore::default();let a=record("l","dept",Some("ЯНАО"));let b=record("r","corp",Some("89"));let other=record("other","corp",Some("89"));let wrong=record("wrong","corp",Some("86"));assert!(p.confirm_relation(&a,&wrong,&c,&mut s,Decision::Match,"user").is_err());p.confirm_relation(&a,&b,&c,&mut s,Decision::Match,"user").unwrap();assert!(p.confirm_relation(&a,&other,&c,&mut s,Decision::Match,"user").is_err());let s:RelationStore=serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();for (a,b,e) in [(record("l2","DEPT",Some("Yamal")),b.clone(),Decision::Match),(a.clone(),other,Decision::Reject),(record("l3","dept",Some("ХМАО")),wrong,Decision::Review),(record("l4","dept",None),b,Decision::Review)]{assert_eq!(p.evaluate(&a,&b,&c,&s,&Default::default(),|_,_,_,_|Ok(None)).unwrap().decision,e);}}
    #[test] fn nonexclusive_hierarchy_does_not_reject_unlisted_parent() {let p=plan(vec![relation(false)]);let c=catalog();let mut s=RelationStore::default();let a=record("l","dept",Some("ЯНАО"));let b=record("r","corp",Some("89"));p.confirm_relation(&a,&b,&c,&mut s,Decision::Match,"host").unwrap();let other=record("r2","other",Some("89"));assert_eq!(p.evaluate(&a,&other,&c,&s,&Default::default(),|_,_,_,_|Ok(None)).unwrap().decision,Decision::Review);}
    #[test] fn blocking_keeps_unknowns() {let c=catalog();let rows=vec![record("a","x",Some("89")),record("b","x",Some("86")),record("c","x",None)];let i=CanonicalBlockIndex::build(&rows,"region","codes",&c);assert_eq!(i.candidates(&record("l","x",Some("Yamal")),"region","names",&c),vec![0,2]);assert_eq!(i.candidates(&record("l","x",Some("Север")),"region","names",&c),vec![0,1,2]);}
    #[test] fn selection_never_invents_unique_winner() {for (a,b,e) in [(Decision::Match,Decision::Match,Decision::Review),(Decision::Match,Decision::Review,Decision::Review),(Decision::Match,Decision::Reject,Decision::Match),(Decision::Reject,Decision::Reject,Decision::Reject)]{let r=resolve_composite_candidates(&[("a".into(),a),("b".into(),b)]).unwrap();assert_eq!(r.decision,e);assert_eq!(r.target.as_deref(),if e==Decision::Match{Some("a")}else{None});}}
}
