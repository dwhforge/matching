//! Host-facing assisted matching API. The host owns data acquisition, decisions and publication.
//! No database, network, examples, or model loading is required by this module.
use crate::{conditional_cosine, engine::{grams, gram_score}, Decision, Embedder, FieldValue, MatchingIntent, Record};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogMetadata { pub namespace: String, pub description: String }
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompileRequest { pub intent: MatchingIntent, #[serde(default)] pub catalogs: Vec<CatalogMetadata> }
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag="kind", rename_all="snake_case", deny_unknown_fields)]
pub enum MatchRule {
    Exact { left: String, right: String },
    Canonical { left: String, right: String, left_namespace: String, right_namespace: String },
    /// Full identifier identity. Only calendar syntax and case/whitespace are normalized.
    /// A short year after a month is interpreted using the explicit century (if supplied).
    Structural { left: String, right: String, short_year_century: Option<u16> },
    /// Exact comparison of one unambiguous unit-qualified quantity of the selected dimension.
    Quantity { left: String, right: String, dimension: crate::QuantityDimension },
    Semantic { left: Vec<String>, right: Vec<String>, condition: String },
    /// The host supplies stable LEFT/RIGHT identities and any known facts; otherwise rank only.
    Relation { left: Vec<String>, right: Vec<String>, condition: String, exclusive: bool },
}
impl MatchRule {
    fn fields(&self, left_side: bool) -> Vec<&str> {
        match self {
            Self::Exact {left,right}|Self::Canonical {left,right,..}|Self::Structural {left,right,..}|Self::Quantity {left,right,..} => vec![if left_side {left.as_str()} else {right.as_str()}],
            Self::Semantic {left,right,..}|Self::Relation {left,right,..} => (if left_side {left} else {right}).iter().map(String::as_str).collect(),
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextProposalV10 { pub rules: Vec<MatchRule>, pub as_of_field: Option<String> }
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssistedPlan { pub version: u32, pub request: CompileRequest, pub proposal: ContextProposalV10, pub compiler: String }
impl AssistedPlan {
    pub fn compile(request: CompileRequest, proposal: ContextProposalV10, compiler: String) -> Result<Self> {
        let p=Self{version:1,request,proposal,compiler}; p.validate()?; Ok(p)
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(self.version==1 && !self.compiler.trim().is_empty(),"invalid compiler/version");
        let i=&self.request.intent;
        ensure!([&i.left_description,&i.right_description,&i.match_description].iter().all(|s|!s.trim().is_empty()),"empty description");
        for schema in [&i.left_schema,&i.right_schema] {
            let names: BTreeSet<_>=schema.iter().map(|f|f.name.as_str()).collect();
            ensure!(!names.is_empty() && names.len()==schema.len() && names.iter().all(|s|!s.trim().is_empty()),"invalid schema");
        }
        let namespaces: BTreeSet<_>=self.request.catalogs.iter().map(|c|c.namespace.as_str()).collect();
        ensure!(namespaces.len()==self.request.catalogs.len() && self.request.catalogs.iter().all(|c|!c.namespace.trim().is_empty()&&!c.description.trim().is_empty()),"invalid catalog metadata");
        ensure!(!self.proposal.rules.is_empty() && self.proposal.rules.len()<=32,"expected 1..32 rules");
        if let Some(f)=&self.proposal.as_of_field {ensure!(i.left_schema.iter().any(|s|&s.name==f),"unknown as-of field");}
        for (index,rule) in self.proposal.rules.iter().enumerate() {
            ensure!(!self.proposal.rules[..index].contains(rule),"duplicate matching rule");
            for (left,schema) in [(true,&i.left_schema),(false,&i.right_schema)] {
                let fields=rule.fields(left); let unique:BTreeSet<_>=fields.iter().copied().collect();
                ensure!(!fields.is_empty() && unique.len()==fields.len() && fields.iter().all(|f|schema.iter().any(|s|s.name.as_str()==*f)),"unknown or duplicate rule binding");
            }
            match rule {
                MatchRule::Canonical{left_namespace,right_namespace,..} => ensure!(namespaces.contains(left_namespace.as_str()) && namespaces.contains(right_namespace.as_str()),"unregistered namespace"),
                MatchRule::Structural{short_year_century:Some(c),..} => ensure!((1900..=2100).contains(c)&&*c%100==0,"invalid short-year century"),
                MatchRule::Semantic{condition,..}|MatchRule::Relation{condition,..} => ensure!(!condition.trim().is_empty(),"empty semantic condition"),
                _=>{}
            }
        }
        Ok(())
    }
}
/// A compiler is supplied by the host; Rust validates every returned plan. No records in the port.
pub trait ContextCompiler { fn propose(&mut self, request: &CompileRequest) -> Result<ContextProposalV10>; fn identity(&self)->&str; }
pub fn compile_context_plan(request: CompileRequest, compiler: &mut dyn ContextCompiler)->Result<AssistedPlan>{
    let proposal=compiler.propose(&request)?; AssistedPlan::compile(request,proposal,compiler.identity().into())
}

/// Validate rules from the host's rule editor or a previously approved plan.
/// No compiler, network, credentials or model is required.
pub fn compile_host_plan(request: CompileRequest, proposal: ContextProposalV10) -> Result<AssistedPlan> {
    AssistedPlan::compile(request, proposal, "host-rules".into())
}

/// Host owns transport, configuration, permissions and credentials. Only the
/// metadata-only CompileRequest crosses this port. Identity must be a public label.
pub struct HostContextCompiler<F> { pub identity: String, pub propose_fn: F }
impl<F> ContextCompiler for HostContextCompiler<F>
where F: FnMut(&CompileRequest) -> Result<ContextProposalV10> {
    fn identity(&self) -> &str { &self.identity }
    fn propose(&mut self, request: &CompileRequest) -> Result<ContextProposalV10> {
        (self.propose_fn)(request)
    }
}

fn norm(s:&str)->String { s.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase() }
fn text(r:&Record,f:&str)->Option<String>{r.fields.get(f)?.text().filter(|s|!s.trim().is_empty())}
fn exact(r:&Record,f:&str)->Result<Option<String>> {r.fields.get(f).unwrap_or(&FieldValue::Null).exact_key()}
fn date(s:&str)->Result<()> {FieldValue::Date(s.into()).exact_key()?; Ok(())}
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Validity { pub from: Option<String>, pub to: Option<String> }
impl Validity {
    fn validate(&self)->Result<()> { for s in [&self.from,&self.to].into_iter().flatten(){date(s)?;} if let (Some(a),Some(b))=(&self.from,&self.to){ensure!(a<b,"empty/reversed validity interval");} Ok(()) }
    fn active(&self,as_of:Option<&str>)->bool {match as_of {Some(d)=>self.from.as_deref().map_or(true,|x|x<=d)&&self.to.as_deref().map_or(true,|x|d<x),None=>self.from.is_none()&&self.to.is_none()}}
    fn temporal(&self)->bool {self.from.is_some()||self.to.is_some()}
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogRow { pub namespace:String, pub alias:String, pub canonical_id:String, pub validity:Validity }
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostFact { pub rule:usize, pub left_id:String, pub right_id:String, pub decision:Decision, pub validity:Validity }
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReferenceSnapshot { pub revision:String, pub catalogs:Vec<CatalogRow>, pub facts:Vec<HostFact> }
#[derive(Clone, Debug, PartialEq, Eq)]
enum Lookup { Known(String), Unknown, Ambiguous }
#[derive(Default)]
struct ReferenceIndex { catalogs:BTreeMap<(String,String),Vec<CatalogRow>>, facts:BTreeMap<(usize,String),Vec<HostFact>> }
impl ReferenceIndex {
    fn build(plan:&AssistedPlan,snapshot:ReferenceSnapshot)->Result<Self>{
        ensure!(!snapshot.revision.trim().is_empty(),"reference revision required");let mut out=Self::default();
        for row in snapshot.catalogs {row.validity.validate()?;ensure!(!row.alias.trim().is_empty()&&!row.canonical_id.is_empty()&&plan.request.catalogs.iter().any(|m|m.namespace==row.namespace),"invalid catalog row");out.catalogs.entry((row.namespace.clone(),norm(&row.alias))).or_default().push(row);}
        for fact in snapshot.facts {fact.validity.validate()?;ensure!(!fact.left_id.is_empty()&&!fact.right_id.is_empty()&&fact.decision!=Decision::Review&&matches!(plan.proposal.rules.get(fact.rule),Some(MatchRule::Relation{..})),"invalid relation fact");out.facts.entry((fact.rule,fact.left_id.clone())).or_default().push(fact);}
        Ok(out)
    }
    fn lookup(&self,namespace:&str,value:Option<String>,as_of:Option<&str>)->Lookup {
        let Some(value)=value else{return Lookup::Unknown};let Some(rows)=self.catalogs.get(&(namespace.into(),norm(&value))) else{return Lookup::Unknown};
        if as_of.is_none()&&rows.iter().any(|r|r.validity.temporal()){return Lookup::Unknown}
        let ids:BTreeSet<_>=rows.iter().filter(|r|r.validity.active(as_of)).map(|r|r.canonical_id.as_str()).collect();
        match ids.len(){0=>Lookup::Unknown,1=>Lookup::Known(ids.into_iter().next().unwrap().into()),_=>Lookup::Ambiguous}
    }
    fn relation(&self,rule:usize,left:&str,right:&str,exclusive:bool,as_of:Option<&str>)->Decision {
        let Some(facts)=self.facts.get(&(rule,left.into())) else{return Decision::Review};
        if as_of.is_none()&&facts.iter().any(|f|f.validity.temporal()){return Decision::Review}
        let active:Vec<_>=facts.iter().filter(|f|f.validity.active(as_of)).collect();
        let positive:BTreeSet<_>=active.iter().filter(|f|f.decision==Decision::Match).map(|f|f.right_id.as_str()).collect();
        let yes=positive.contains(right);let no=active.iter().any(|f|f.right_id==right&&f.decision==Decision::Reject);
        if (exclusive&&(positive.len()>1||active.iter().any(|f|f.decision==Decision::Reject&&positive.contains(f.right_id.as_str()))))||(yes&&no){return Decision::Review}
        if yes {Decision::Match} else if no||(exclusive&&!positive.is_empty()){Decision::Reject}else{Decision::Review}
    }
}
fn equal(a:Option<String>,b:Option<String>)->Decision{match(a,b){(Some(a),Some(b)) if a==b=>Decision::Match,(Some(_),Some(_))=>Decision::Reject,_=>Decision::Review}}
fn month(s:&str)->Option<u8>{match s.trim_end_matches('.') {
    "jan"|"january"|"янв"|"январь"|"января"=>Some(1),"feb"|"february"|"фев"|"февраль"|"февраля"=>Some(2),"mar"|"march"|"мар"|"март"|"марта"=>Some(3),"apr"|"april"|"апр"|"апрель"|"апреля"=>Some(4),"may"|"май"|"мая"=>Some(5),"jun"|"june"|"июн"|"июнь"|"июня"=>Some(6),"jul"|"july"|"июл"|"июль"|"июля"=>Some(7),"aug"|"august"|"авг"|"август"|"августа"=>Some(8),"sep"|"sept"|"september"|"сен"|"сент"|"сентябрь"|"сентября"=>Some(9),"oct"|"october"|"окт"|"октябрь"|"октября"=>Some(10),"nov"|"november"|"ноя"|"ноябрь"|"ноября"=>Some(11),"dec"|"december"|"дек"|"декабрь"|"декабря"=>Some(12),_=>None}}
#[derive(PartialEq,Eq)]
enum Part { Literal(String), MonthYear(u8,u16) }
fn structural(s:&str,century:Option<u16>)->Vec<Part>{
    let n=norm(s);let ts:Vec<_>=n.split_whitespace().collect();let mut out=vec![];let mut i=0;
    while i<ts.len(){if let (Some(m),Some(y))=(month(ts[i]),ts.get(i+1)){if let Ok(yv)=y.parse::<u16>(){let yv=if y.len()==2 {century.map(|c|c+yv)}else if y.len()==4&&(1900..=2199).contains(&yv){Some(yv)}else{None};if let Some(yv)=yv{out.push(Part::MonthYear(m,yv));i+=2;continue;}}}out.push(Part::Literal(ts[i].into()));i+=1;}out
}
fn structural_compare(a:Option<String>,b:Option<String>,century:Option<u16>)->Decision{
    let (Some(a),Some(b))=(a,b) else{return Decision::Review};let a=structural(&a,century);let b=structural(&b,century);
    if a==b{return Decision::Match} if a.len()!=b.len()||!a.iter().zip(&b).all(|(a,b)|std::mem::discriminant(a)==std::mem::discriminant(b)){return Decision::Review} Decision::Reject
}
fn projected(r:&Record,fields:&[&str])->Option<String>{let vals=fields.iter().map(|f|text(r,f)).collect::<Option<Vec<_>>>()?;Some(vals.join(" | "))}
fn retrieval_text(plan:&AssistedPlan,r:&Record,left:bool)->String {let mut seen=BTreeSet::new();let mut vals=vec![];for rule in &plan.proposal.rules {for f in rule.fields(left){if seen.insert(f){if let Some(v)=text(r,f){vals.push(v)}}}}vals.join(" | ")}
fn record_valid(plan:&AssistedPlan,r:&Record,left:bool)->Result<()> {let schema=if left{&plan.request.intent.left_schema}else{&plan.request.intent.right_schema};ensure!(!r.id.trim().is_empty()&&r.fields.keys().all(|k|schema.iter().any(|s|s.name==*k)),"unknown field or missing stable identity");for v in r.fields.values(){v.exact_key()?;}Ok(())}
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct RuleEvidence {
    pub rule: usize, pub decision: Decision, pub source: String, pub score: Option<f64>,
    #[serde(default, skip_serializing_if="Option::is_none")]
    pub detail: Option<RuleEvidenceDetail>,
}
/// Local evidence; not sent to the compile-time LLM. Absent fields are represented
/// by None, explicitly supplied NULL by Some(FieldValue::Null).
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct RuleEvidenceDetail {
    pub rule_definition: MatchRule,
    pub left_values: BTreeMap<String, Option<FieldValue>>,
    pub right_values: BTreeMap<String, Option<FieldValue>>,
    pub as_of: Option<String>,
    pub left_canonical_id: Option<String>,
    pub right_canonical_id: Option<String>,
    pub explanation: String,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub left_quantity: Option<crate::NormalizedQuantity>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub right_quantity: Option<crate::NormalizedQuantity>,
}
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct RetrievedCandidate {pub right_id:String,pub lexical:f64,pub dense:Option<f64>,pub retrieval_score:f64}
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct RetrievalResult {pub left_id:String,pub right_total:usize,pub compatible:usize,pub hard_excluded:usize,pub shortlist:Vec<RetrievedCandidate>}
#[derive(Clone,Copy,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(rename_all="snake_case")]
pub enum ReviewCorridor {Green,Yellow,Red,NoCandidates}
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct RankedCandidate {
    pub right_id:String, pub score:f64, pub evidence:Vec<RuleEvidence>,
    pub compatible:bool, pub deterministic_match:bool,
    pub rank:usize, pub retrieval:RetrievedCandidate,
    pub local_score:f64,
    #[serde(default, skip_serializing_if="Option::is_none")] pub llm_evidence:Option<LlmCandidateEvidence>,
}
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct RankingResult {
    pub left_id:String, pub corridor:ReviewCorridor, pub candidates:Vec<RankedCandidate>,
    pub reason:String, pub complete_candidate_search:bool,
    pub reference_revision:String, pub right_total:usize, pub compatible_count:usize,
    pub hard_excluded_count:usize, pub score_semantics:String,
    pub enhancement:LlmEnhancementStatus,
}
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq,Serialize,Deserialize)]
#[serde(rename_all="snake_case")]
pub enum RankAggregation { #[default] Mean, Minimum }
#[derive(Clone,Copy,Debug,PartialEq,Serialize,Deserialize)]
pub struct SearchOptions {pub top_k:usize,pub yellow_min:f64,pub min_gap:f64,pub use_lexical:bool,#[serde(default)] pub jaro_winkler:bool,#[serde(default)] pub aggregation:RankAggregation}
impl Default for SearchOptions {fn default()->Self{Self{top_k:30,yellow_min:0.65,min_gap:0.05,use_lexical:true,jaro_winkler:false,aggregation:RankAggregation::Mean}}}
impl SearchOptions {fn validate(&self)->Result<()>{ensure!((1..=1000).contains(&self.top_k)&& (0.0..=1.0).contains(&self.yellow_min)&&(0.0..=1.0).contains(&self.min_gap),"invalid search options");Ok(())}}
/// Unicode-character Jaro-Winkler for a controlled lexical ablation. This is
/// not a binding to DuckDB and is not claimed to be bitwise identical to DWHQ SQL.
pub fn jaro_winkler_similarity(left:&str,right:&str)->f64{
    let a:Vec<_>=norm(left).chars().collect();let b:Vec<_>=norm(right).chars().collect();
    if a.is_empty()||b.is_empty(){return 0.0}if a==b{return 1.0}
    let window=(a.len().max(b.len())/2).saturating_sub(1);
    let mut am=vec![false;a.len()];let mut bm=vec![false;b.len()];let mut matches=0;
    for (i,c) in a.iter().enumerate(){for j in i.saturating_sub(window)..(i+window+1).min(b.len()){
        if !bm[j]&&*c==b[j]{am[i]=true;bm[j]=true;matches+=1;break}
    }}
    if matches==0{return 0.0}
    let av=a.iter().zip(am).filter_map(|(c,m)|m.then_some(c));let bv=b.iter().zip(bm).filter_map(|(c,m)|m.then_some(c));
    let transpositions=av.zip(bv).filter(|(x,y)|x!=y).count() as f64/2.0;
    let m=matches as f64;let j=(m/a.len() as f64+m/b.len() as f64+(m-transpositions)/m)/3.0;
    let prefix=a.iter().zip(&b).take(4).take_while(|(x,y)|x==y).count() as f64;
    if j>0.7{(j+prefix*0.1*(1.0-j)).min(1.0)}else{j}
}
/// Raw model scores must be scaled to [0,1] by the adapter; they are NOT probabilities.
pub trait ContextScorer {fn score(&mut self,left:&str,right:&str,condition:&str,directed:bool)->Result<f64>;}
impl<F:FnMut(&str,&str,&str,bool)->Result<f64>> ContextScorer for F{fn score(&mut self,l:&str,r:&str,c:&str,d:bool)->Result<f64>{self(l,r,c,d)}}
/// Shortlist is bound to the exact immutable preparation and LEFT record by the session lifetime.
/// It is intentionally not deserializable and cannot be manufactured by a caller.
pub struct Shortlist<'a>{owner:&'a PreparedMatcher,left:Record,indices:Vec<usize>,options:SearchOptions,result:RetrievalResult}
impl Shortlist<'_>{pub fn result(&self)->&RetrievalResult{&self.result}}
pub struct PreparedMatcher {plan:AssistedPlan,revision:String,refs:ReferenceIndex,right:Vec<Record>,ids:BTreeMap<String,usize>,lexical:Vec<BTreeSet<String>>,dense:Vec<Vec<f32>>,encoder_id:Option<String>}
impl PreparedMatcher {
    pub fn prepare(plan:AssistedPlan,right:Vec<Record>,snapshot:ReferenceSnapshot,encoder:Option<(&str,&mut dyn Embedder)>)->Result<Self>{
        plan.validate()?;let revision=snapshot.revision.clone();let refs=ReferenceIndex::build(&plan,snapshot)?;let mut ids=BTreeMap::new();
        for (i,r) in right.iter().enumerate(){record_valid(&plan,r,false)?;ensure!(ids.insert(r.id.clone(),i).is_none(),"duplicate RIGHT identity");}
        let texts:Vec<_>=right.iter().map(|r|retrieval_text(&plan,r,false)).collect();let lexical=texts.iter().map(|t|grams(t)).collect();let mut dense=vec![];
        let encoder_id=if let Some((id,m))=encoder{ensure!(!id.is_empty(),"missing encoder id");for batch in texts.chunks(128){let v=m.encode(batch)?;ensure!(v.len()==batch.len(),"encoder row count mismatch");for x in v{conditional_cosine(&x,&x)?;ensure!(dense.first().map_or(true,|old:&Vec<f32>|old.len()==x.len()),"encoder dimension changed");dense.push(x);}}Some(id.into())}else{None};
        Ok(Self{plan,revision,refs,right,ids,lexical,dense,encoder_id})
    }
    pub fn plan(&self)->&AssistedPlan{&self.plan} pub fn revision(&self)->&str{&self.revision}
    pub fn right_record(&self,id:&str)->Option<&Record>{self.ids.get(id).map(|&i|&self.right[i])}
    fn as_of(&self,left:&Record)->Result<Option<String>>{let d=self.plan.proposal.as_of_field.as_ref().and_then(|f|text(left,f));if let Some(s)=&d{date(s)?;}Ok(d)}
    fn evidence(&self,left:&Record,right:&Record,as_of:Option<&str>)->Result<Vec<RuleEvidence>>{
        let mut out=vec![];for (i,rule) in self.plan.proposal.rules.iter().enumerate(){let (decision,source)=match rule{
            MatchRule::Exact{left:l,right:r}=>(equal(exact(left,l)?,exact(right,r)?),"typed_exact"),
            MatchRule::Canonical{left:l,right:r,left_namespace,right_namespace}=>{let a=self.refs.lookup(left_namespace,text(left,l),as_of);let b=self.refs.lookup(right_namespace,text(right,r),as_of);let d=match (&a,&b){(Lookup::Known(a),Lookup::Known(b)) if a==b=>Decision::Match,(Lookup::Known(_),Lookup::Known(_))=>Decision::Reject,_=>Decision::Review};(d,if a==Lookup::Ambiguous||b==Lookup::Ambiguous{"ambiguous_catalog"}else{"catalog"})},
            MatchRule::Structural{left:l,right:r,short_year_century}=>(structural_compare(text(left,l),text(right,r),*short_year_century),"structural_identity"),
            MatchRule::Quantity{left:l,right:r,dimension}=>{let a=text(left,l).and_then(|s|crate::extract_quantity(&s,*dimension));let b=text(right,r).and_then(|s|crate::extract_quantity(&s,*dimension));(crate::quantity_decision(a.as_ref(),b.as_ref()),"quantity")},
            MatchRule::Semantic{..}=>(Decision::Review,"semantic_unverified"),
            MatchRule::Relation{exclusive,..}=>(self.refs.relation(i,&left.id,&right.id,*exclusive,as_of),"host_relation_fact"),
        };out.push(RuleEvidence{rule:i,decision,source:source.into(),score:None,detail:None});}Ok(out)
    }
    fn jw_score(&self,left:&Record,right:&Record)->f64{
        let mut n=0;let mut sum=0.0;
        for rule in &self.plan.proposal.rules{if matches!(rule,MatchRule::Semantic{..}|MatchRule::Relation{..}){
            n+=1;if let (Some(l),Some(r))=(projected(left,&rule.fields(true)),projected(right,&rule.fields(false))){sum+=jaro_winkler_similarity(&l,&r);}
        }}
        if n==0{1.0}else{sum/n as f64}
    }
    /// Exact scan over the entire acquired RIGHT snapshot, optionally dense+lexical RRF.
    /// Hard conflicts are excluded; missing/ambiguous values are retained for review.
    pub fn retrieve(&self,left:&Record,options:SearchOptions,encoder:Option<(&str,&mut dyn Embedder)>)->Result<Shortlist<'_>>{
        options.validate()?;record_valid(&self.plan,left,true)?;let date=self.as_of(left)?;let query=retrieval_text(&self.plan,left,true);let g=grams(&query);
        let q=match (&self.encoder_id,encoder){(None,None)=>None,(Some(want),Some((id,m))) if want.as_str()==id=>{let mut v=m.encode(&[query])?;ensure!(v.len()==1,"invalid query embedding count");Some(v.pop().unwrap())},_=>anyhow::bail!("encoder mismatch")};
        let mut rows=vec![];for (i,r) in self.right.iter().enumerate(){let ev=self.evidence(left,r,date.as_deref())?;if ev.iter().any(|e|e.decision==Decision::Reject){continue}let l=if options.use_lexical {if options.jaro_winkler {self.jw_score(left,r)}else{gram_score(&g,&self.lexical[i]) as f64}}else{0.};let d=q.as_ref().map(|v|conditional_cosine(v,&self.dense[i])).transpose()?;let proven=ev.iter().all(|e|e.decision==Decision::Match);rows.push((i,l,d,proven));}
        let compatible=rows.len();let mut fusion=vec![0.0;rows.len()];let mut order:Vec<_>=(0..rows.len()).collect();
        order.sort_by(|&a,&b|rows[b].1.total_cmp(&rows[a].1).then(self.right[rows[a].0].id.cmp(&self.right[rows[b].0].id)));
        if options.use_lexical {for (rank,&i) in order.iter().enumerate(){fusion[i]+=1.0/(60.0+rank as f64);}}
        if q.is_some(){order.sort_by(|&a,&b|rows[b].2.unwrap().total_cmp(&rows[a].2.unwrap()).then(self.right[rows[a].0].id.cmp(&self.right[rows[b].0].id)));for (rank,&i) in order.iter().enumerate(){fusion[i]+=1.0/(60.0+rank as f64);}}
        order.sort_by(|&a,&b|rows[b].3.cmp(&rows[a].3).then(fusion[b].total_cmp(&fusion[a])).then(self.right[rows[a].0].id.cmp(&self.right[rows[b].0].id)));order.truncate(options.top_k);
        let indices=order.iter().map(|&j|rows[j].0).collect();let shortlist=order.iter().map(|&j|{let (i,l,d,_)=rows[j];RetrievedCandidate{right_id:self.right[i].id.clone(),lexical:l,dense:d,retrieval_score:fusion[j]}}).collect();
        Ok(Shortlist{owner:self,left:left.clone(),indices,options,result:RetrievalResult{left_id:left.id.clone(),right_total:self.right.len(),compatible,hard_excluded:self.right.len()-compatible,shortlist}})
    }
    pub fn rank(&self,shortlist:&Shortlist<'_>,options:SearchOptions,mut scorer:Option<&mut dyn ContextScorer>)->Result<RankingResult>{
        options.validate()?;ensure!(std::ptr::eq(self,shortlist.owner),"shortlist belongs to another prepared snapshot");ensure!(shortlist.options==options,"ranking options differ from retrieval options");let date=self.as_of(&shortlist.left)?;let mut candidates=vec![];
        for (retrieval_rank,&i) in shortlist.indices.iter().enumerate(){let r=&self.right[i];let mut evidence=self.evidence(&shortlist.left,r,date.as_deref())?;let mut sum=0.;let mut n=0usize;
            for e in &mut evidence{match e.decision{Decision::Match=>{sum+=1.;n+=1;},Decision::Reject=>{n+=1;},Decision::Review=>{let rule=&self.plan.proposal.rules[e.rule];if let MatchRule::Semantic{condition,..}|MatchRule::Relation{condition,..}=rule{if let (Some(l),Some(rr))=(projected(&shortlist.left,&rule.fields(true)),projected(r,&rule.fields(false))){let directed=matches!(rule,MatchRule::Relation{..});let (s,source)=if let Some(m)=scorer.as_deref_mut(){(m.score(&l,&rr,condition,directed)?,"context_scorer")}else{(if options.use_lexical {if options.jaro_winkler{jaro_winkler_similarity(&l,&rr)}else{crate::fuzzy(&l,&rr) as f64}}else{0.},if options.use_lexical {if options.jaro_winkler{"jaro_winkler_baseline"}else{"lexical_baseline"}}else{"unscored_baseline"})};ensure!((0.0..=1.0).contains(&s),"invalid rank score");e.score=Some(s);e.source=source.into();sum+=s;}}n+=1;}}}
            for e in &mut evidence {
                let rule=&self.plan.proposal.rules[e.rule];
                let values=|rec:&Record,fields:Vec<&str>| -> BTreeMap<String,Option<FieldValue>> {
                    fields.into_iter().map(|f|(f.to_owned(),rec.fields.get(f).cloned())).collect()
                };
                let (left_canonical_id,right_canonical_id)=match rule {
                    MatchRule::Canonical{left:l,right:rr,left_namespace,right_namespace}=> {
                        let id=|x:Lookup|match x {Lookup::Known(id)=>Some(id),_=>None};
                        (id(self.refs.lookup(left_namespace,text(&shortlist.left,l),date.as_deref())),
                         id(self.refs.lookup(right_namespace,text(r,rr),date.as_deref())))
                    },_ => (None,None),
                };
                let (left_quantity,right_quantity)=match rule {
                    MatchRule::Quantity{left:l,right:rr,dimension}=> (text(&shortlist.left,l).and_then(|s|crate::extract_quantity(&s,*dimension)),text(r,rr).and_then(|s|crate::extract_quantity(&s,*dimension))),
                    _=>(None,None),
                };
                let explanation=match (e.source.as_str(),e.decision) {
                    ("quantity",Decision::Match)=>"Unambiguous quantities agree after exact unit conversion.",
                    ("quantity",Decision::Review)=>"Missing or ambiguous quantity in the requested dimension; no hard conflict asserted.",
                    ("typed_exact",Decision::Match)=>"Typed values are equal.",
                    ("structural_identity",Decision::Match)=>"Literal tokens and normalized calendar parts agree.",
                    ("catalog",Decision::Match)=>"Both aliases resolve to the same canonical identity at the requested date.",
                    ("ambiguous_catalog",_)=>"At least one alias resolves to multiple active identities.",
                    ("catalog",Decision::Review)=>"Canonical identity is missing or unresolved for at least one value/date.",
                    ("host_relation_fact",Decision::Match)=>"An active host-supplied relation supports this candidate.",
                    ("context_scorer",_)=>"Context scorer suggests relevance; no authoritative identity or relation is established.",
                    ("lexical_baseline"|"jaro_winkler_baseline",_)=>"Lexical similarity only; semantic identity or relation remains unverified.",
                    ("unscored_baseline",_)=>"No semantic scorer enabled; no semantic evidence.",
                    (_,Decision::Reject)=>"A required rule conflicts.",
                    (_,Decision::Match)=>"Required rule is satisfied.",
                    _=>"Required evidence is missing or unresolved.",
                };
                e.detail=Some(RuleEvidenceDetail{rule_definition:rule.clone(),
                    left_values:values(&shortlist.left,rule.fields(true)),right_values:values(r,rule.fields(false)),
                    as_of:date.clone(),left_canonical_id,right_canonical_id,explanation:explanation.into(),left_quantity,right_quantity});
            }
            let deterministic_match=evidence.iter().all(|e|e.decision==Decision::Match);let compatible=!evidence.iter().any(|e|e.decision==Decision::Reject);
            let score=match options.aggregation {RankAggregation::Mean=>sum/n.max(1) as f64,RankAggregation::Minimum=>evidence.iter().map(|e|match e.decision{Decision::Match=>1.,Decision::Reject=>0.,Decision::Review=>e.score.unwrap_or(0.)}).fold(1.0_f64,f64::min)};
            candidates.push(RankedCandidate{right_id:r.id.clone(),score,evidence,compatible,deterministic_match,rank:0,retrieval:shortlist.result.shortlist[retrieval_rank].clone(),local_score:score,llm_evidence:None});}
        candidates.sort_by(|a,b|b.deterministic_match.cmp(&a.deterministic_match).then(b.score.total_cmp(&a.score)).then(a.right_id.cmp(&b.right_id)));
        for (index,candidate) in candidates.iter_mut().enumerate(){candidate.rank=index+1;}
        let complete=shortlist.result.compatible==shortlist.indices.len();let (corridor,reason)=match candidates.first(){None=>(ReviewCorridor::NoCandidates,"no compatible candidates"),Some(a) if complete&&a.deterministic_match&&candidates.len()==1=>(ReviewCorridor::Green,"unique fully supported candidate"),Some(a) if a.score>=options.yellow_min&&candidates.get(1).map_or(true,|b|a.score-b.score>=options.min_gap)=>(ReviewCorridor::Yellow,"ranked proposal, not proven unique identity"),Some(_)=>(ReviewCorridor::Red,"weak or competing evidence; review alternatives")};
        Ok(RankingResult{left_id:shortlist.left.id.clone(),corridor,candidates,reason:reason.into(),complete_candidate_search:complete,reference_revision:self.revision.clone(),right_total:shortlist.result.right_total,compatible_count:shortlist.result.compatible,hard_excluded_count:shortlist.result.hard_excluded,score_semantics:"relative ranking score, not a probability; deterministic evidence precedes soft scores".into(),enhancement:LlmEnhancementStatus::NotRequested})
    }
}

/// Optional ablation adapter for existing GLiNER/GLiClass-style providers.
/// Open spans are proposals, not hard facts. Missing or ambiguous spans abstain (neutral score).
/// The condition is used as a role description, not a domain vocabulary. Relation scoring
/// falls back to lexical ranking because these equivalence providers are not directional.
pub struct ExtractedAttributeScorer {
    pub extractor: Option<Box<dyn crate::SemanticProvider>>,
    pub comparator: Option<Box<dyn crate::AttributeComparator>>,
    pub min_confidence: f32,
}
impl ExtractedAttributeScorer {
    fn extract_one(&mut self,text:&str,condition:&str)->Result<Option<String>>{
        let Some(provider)=self.extractor.as_mut() else{return Ok(Some(text.into()))};
        let req=crate::ExtractionRequest{field:"text".into(),text:text.into(),dimensions:vec![crate::ExtractionDimension{id:"aspect".into(),description:condition.into(),concepts:vec![]}]};
        let result=provider.extract(&req)?;ensure!(result.field==req.field&&!result.backend.is_empty(),"invalid extraction response");let mut spans=BTreeSet::new();
        for span in result.spans {ensure!(span.dimension=="aspect"&&span.concept.is_none()&&(0.0..=1.0).contains(&span.confidence)&&crate::extraction::contains_tokens(text,&span.text),"invalid open extraction span");if span.confidence>=self.min_confidence{spans.insert(span.text);}}
        Ok(if spans.len()==1{spans.into_iter().next()}else{None})
    }
}
impl ContextScorer for ExtractedAttributeScorer {
    fn score(&mut self,left:&str,right:&str,condition:&str,directed:bool)->Result<f64>{
        ensure!((0.0..=1.0).contains(&self.min_confidence),"invalid extraction confidence threshold");
        if directed{return Ok(crate::fuzzy(left,right) as f64)}
        let (Some(l),Some(r))=(self.extract_one(left,condition)?,self.extract_one(right,condition)?) else{return Ok(0.5)};
        if let Some(c)=self.comparator.as_mut(){Ok(match c.compare(condition,&l,&r)?{crate::Relation::Equivalent=>1.,crate::Relation::Conflict=>0.,_=>0.5})}else{Ok(crate::fuzzy(&l,&r) as f64)}
    }
}

/// Optional host-owned large-model transport. The library never discovers credentials,
/// endpoints, environment variables or performs network I/O. Record disclosure is opt-in.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LlmRankRequest {
    pub match_description: String,
    pub rules: Vec<MatchRule>,
    pub left_values: BTreeMap<String, FieldValue>,
    pub candidates: Vec<LlmRankInput>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LlmRankInput {
    /// Opaque request-local identifier, not a host primary key.
    pub token: String,
    pub values: BTreeMap<String, FieldValue>,
    pub local_score: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LlmRankAssessment { pub token: String, pub score: f64, pub explanation: String }
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LlmRankResponse { pub assessments: Vec<LlmRankAssessment> }
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LlmCandidateEvidence { pub provider: String, pub score: f64, pub weight: f64, pub explanation: String }
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all="snake_case")]
pub enum LlmEnhancementStatus { NotRequested, NotPermitted, NoProvider, NotNeeded, BudgetExhausted, CandidateLimit, RequestTooLarge, ProviderFailed, InvalidResponse, Applied }
pub trait LlmProvider {
    /// Public nonsecret model label, controlled by the host.
    fn identity(&self) -> &str;
    /// Host enforces its own network timeout, authorization and cancellation.
    fn rank(&mut self, request: &LlmRankRequest) -> Result<LlmRankResponse>;
}
#[derive(Clone, Copy, Debug)]
pub struct LlmEnhancementPolicy {
    pub allow_record_disclosure: bool,
    pub max_calls: usize,
    pub max_candidates: usize,
    pub max_request_bytes: usize,
    pub weight: f64,
}
impl Default for LlmEnhancementPolicy {
    fn default() -> Self { Self { allow_record_disclosure:false, max_calls:20, max_candidates:30, max_request_bytes:8192, weight:0.5 } }
}
/// Reuse this budget across LEFT keys. Failed/invalid calls also consume budget.
pub struct LlmEnhancementSession { policy:LlmEnhancementPolicy, calls:usize }
impl LlmEnhancementSession {
    pub fn new(policy:LlmEnhancementPolicy)->Result<Self>{
        ensure!((1..=1000).contains(&policy.max_candidates)&&policy.max_request_bytes>0&&(0.0..=1.0).contains(&policy.weight),"invalid LLM policy");
        Ok(Self{policy,calls:0})
    }
    pub fn calls(&self)->usize{self.calls}
}
impl PreparedMatcher {
    /// Same local ranking path and immutable shortlist as rank(). No provider
    /// may introduce candidates, override hard conflicts, change facts or promote
    /// a suggestion into Green. Errors retain the entire local result.
    pub fn rank_enhanced(&self, shortlist:&Shortlist<'_>, options:SearchOptions,
        scorer:Option<&mut dyn ContextScorer>, session:&mut LlmEnhancementSession,
        provider:Option<&mut dyn LlmProvider>)->Result<RankingResult>{
        let mut result=self.rank(shortlist,options,scorer)?;
        let policy=session.policy;
        if !policy.allow_record_disclosure {result.enhancement=LlmEnhancementStatus::NotPermitted;return Ok(result)}
        let Some(provider)=provider else{result.enhancement=LlmEnhancementStatus::NoProvider;return Ok(result)};
        // Fully established matches must not be overruled by model suggestions.
        if result.candidates.is_empty()||result.candidates[0].deterministic_match||
            !self.plan.proposal.rules.iter().any(|r|matches!(r,MatchRule::Semantic{..}|MatchRule::Relation{..})){
            result.enhancement=LlmEnhancementStatus::NotNeeded;return Ok(result)
        }
        if session.calls>=policy.max_calls{result.enhancement=LlmEnhancementStatus::BudgetExhausted;return Ok(result)}
        if result.candidates.len()>policy.max_candidates{result.enhancement=LlmEnhancementStatus::CandidateLimit;return Ok(result)}
        let project=|r:&Record,left:bool|->BTreeMap<String,FieldValue>{
            self.plan.proposal.rules.iter().flat_map(|rule|rule.fields(left)).filter_map(|f|r.fields.get(f).map(|v|(f.to_owned(),v.clone()))).collect()
        };
        let request=LlmRankRequest{match_description:self.plan.request.intent.match_description.clone(),rules:self.plan.proposal.rules.clone(),
            left_values:project(&shortlist.left,true),candidates:result.candidates.iter().enumerate().map(|(i,c)|LlmRankInput{token:format!("c{i}"),values:project(self.right_record(&c.right_id).expect("prepared candidate"),false),local_score:c.local_score}).collect()};
        if serde_json::to_vec(&request)?.len()>policy.max_request_bytes{result.enhancement=LlmEnhancementStatus::RequestTooLarge;return Ok(result)}
        let identity=provider.identity().to_owned();
        if identity.trim().is_empty()||identity.len()>256{result.enhancement=LlmEnhancementStatus::InvalidResponse;return Ok(result)}
        session.calls+=1;
        let response=match provider.rank(&request){Ok(r)=>r,Err(_)=>{result.enhancement=LlmEnhancementStatus::ProviderFailed;return Ok(result)}};
        let mut assessments=BTreeMap::new();
        if response.assessments.len()!=request.candidates.len(){result.enhancement=LlmEnhancementStatus::InvalidResponse;return Ok(result)}
        for a in response.assessments{
            if !request.candidates.iter().any(|c|c.token==a.token)||!(0.0..=1.0).contains(&a.score)||a.explanation.trim().is_empty()||a.explanation.len()>4096||assessments.contains_key(&a.token){result.enhancement=LlmEnhancementStatus::InvalidResponse;return Ok(result)}
            assessments.insert(a.token.clone(),a);
        }
        let old_best=result.candidates[0].right_id.clone();
        for (i,c) in result.candidates.iter_mut().enumerate(){
            let a=assessments.remove(&format!("c{i}")).expect("validated response");
            c.score=(1.0-policy.weight)*c.local_score+policy.weight*a.score;
            c.llm_evidence=Some(LlmCandidateEvidence{provider:identity.clone(),score:a.score,weight:policy.weight,explanation:a.explanation});
        }
        result.candidates.sort_by(|a,b|b.score.total_cmp(&a.score).then(a.right_id.cmp(&b.right_id)));
        for (i,c) in result.candidates.iter_mut().enumerate(){c.rank=i+1;}
        let best=&result.candidates[0];
        if best.right_id!=old_best||best.score<options.yellow_min||result.candidates.get(1).is_some_and(|b|best.score-b.score<options.min_gap){result.corridor=ReviewCorridor::Red;}
        result.reason="Optional LLM ranking applied; model explanation is unverified, not a confirmed fact. Review required.".into();
        result.score_semantics="weighted local and LLM ranking scores, not probabilities; see local_score and llm_evidence".into();
        result.enhancement=LlmEnhancementStatus::Applied;
        Ok(result)
    }
}
