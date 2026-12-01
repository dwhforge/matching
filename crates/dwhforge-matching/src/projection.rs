//! Small dense residual projection, trained on CPU with contrastive loss.
use anyhow::{ensure,Result};use serde::{Serialize,Deserialize};use crate::{Embedder,Decision,Example};
#[derive(Debug,Clone,Serialize,Deserialize)]pub struct ProjectionConfig{pub encoder_id:String,pub rank:usize,pub epochs:usize,pub learning_rate:f64,pub margin:f64,pub regularization:f64,pub min_groups:usize}
#[derive(Debug,Clone,Serialize,Deserialize)]pub struct Projection{pub encoder_id:String,dim:usize,weights:Vec<Vec<f64>>}
#[derive(Debug,Clone,Serialize,Deserialize)]pub struct ProjectionReport{pub activated:bool,pub baseline_correct:usize,pub candidate_correct:usize,pub total:usize,pub loss_before:f64,pub loss_after:f64,pub reason:String,#[serde(default)] pub baseline_margin:f64,#[serde(default)] pub candidate_margin:f64}
fn unit(v:&[f32])->Result<Vec<f64>>{ensure!(!v.is_empty()&&v.iter().all(|x|x.is_finite()),"invalid embedding");let n=v.iter().map(|x|(*x as f64).powi(2)).sum::<f64>().sqrt();ensure!(n>0.,"zero embedding");Ok(v.iter().map(|x|*x as f64/n).collect())}
impl Projection{pub fn encode(&self,encoder_id:&str,v:&[f32])->Result<Vec<f32>>{ensure!(encoder_id==self.encoder_id&&v.len()==self.dim,"projection encoder mismatch");let x=unit(v)?;let mut z=x.clone();for w in &self.weights{ensure!(w.len()==self.dim,"invalid projection shape");z.push(w.iter().zip(&x).map(|(a,b)|a*b).sum());}Ok(z.into_iter().map(|v|v as f32).collect())}}
struct Pair{group:String,left:String,delta:Vec<f64>,positive:bool}
fn prepare(examples:&[Example],encoder:&mut dyn Embedder)->Result<Vec<Pair>>{
    let texts:std::collections::BTreeSet<_>=examples.iter().filter(|e|e.expected!=Decision::Review).flat_map(|e|[e.left.retrieval_text(),e.right.retrieval_text()]).collect();
    let texts:Vec<_>=texts.into_iter().collect();let mut cache=std::collections::BTreeMap::new();
    for batch in texts.chunks(128){let rows=encoder.encode(batch)?;ensure!(rows.len()==batch.len(),"invalid encoder output");for(t,v)in batch.iter().zip(rows){cache.insert(t.clone(),unit(&v)?);}}
    let mut out=vec![];for e in examples.iter().filter(|e|e.expected!=Decision::Review){let l=e.left.retrieval_text();let r=e.right.retrieval_text();let a=&cache[&l];let b=&cache[&r];ensure!(a.len()==b.len(),"embedding size mismatch");let delta=a.iter().zip(b).map(|(x,y)|x-y).collect();out.push(Pair{group:e.group.clone(),left:l,delta,positive:e.expected==Decision::Match});}Ok(out)
}
fn distance(p:&Pair,w:&[Vec<f64>])->f64{p.delta.iter().map(|x|x*x).sum::<f64>()+w.iter().map(|r|r.iter().zip(&p.delta).map(|(a,b)|a*b).sum::<f64>().powi(2)).sum::<f64>()}
fn loss(p:&Pair,w:&[Vec<f64>],margin:f64)->f64{let d=distance(p,w);if p.positive{d}else{(margin-d).max(0.)}}
fn comparisons(p:&[Pair],w:&[Vec<f64>])->Vec<bool>{let mut out=vec![];for a in p.iter().filter(|p|p.positive){for b in p.iter().filter(|p|!p.positive&&p.group==a.group&&p.left==a.left){out.push(distance(a,w)<distance(b,w));}}out}
fn ranking_margin(p:&[Pair],w:&[Vec<f64>])->f64 {
    let mut sum=0.; let mut n=0;
    for a in p.iter().filter(|p|p.positive) { for b in p.iter().filter(|p|!p.positive&&p.group==a.group&&p.left==a.left) {
        let x=distance(a,w); let y=distance(b,w); sum+=(y-x)/(x+y+1e-12); n+=1;
    }}
    if n==0 {0.} else {sum/n as f64}
}
/// Candidate is returned only on held-out ordering or normalized margin improvement, with zero previously correct ordering regressions.
/// Host retains prior model on rejection and must supply all protected groups on subsequent calls.
pub fn train_projection(cfg:&ProjectionConfig,feedback:&[Example],validation:&[Example],previous:Option<&Projection>,encoder:&mut dyn Embedder)->Result<(Option<Projection>,ProjectionReport)>{
ensure!(!cfg.encoder_id.is_empty()&&(1..=64).contains(&cfg.rank)&&(1..=2000).contains(&cfg.epochs)&&cfg.learning_rate.is_finite()&&cfg.learning_rate>0.&&cfg.learning_rate<=1.&&cfg.margin.is_finite()&&cfg.margin>0.&&cfg.regularization.is_finite()&&cfg.regularization>=0.&&cfg.min_groups>0,"invalid projection config");let (train,checks)=crate::learning::training_partition(feedback,validation,&[]);ensure!(checks.iter().all(|v|!train.iter().any(|t|t.group==v.group||t.same_content(v)||(t.left.fields==v.right.fields&&t.right.fields==v.left.fields))),"projection split leakage");let tr=prepare(&train,encoder)?;let val=prepare(&checks,encoder)?;if !tr.iter().any(|p|p.positive)||!tr.iter().any(|p|!p.positive){return Ok((previous.cloned(),ProjectionReport{activated:false,baseline_correct:0,candidate_correct:0,total:0,loss_before:0.,loss_after:0.,reason:"need_positive_and_negative_feedback".into(),baseline_margin:0.,candidate_margin:0.}));}let dim=tr[0].delta.len();ensure!(tr.iter().chain(&val).all(|p|p.delta.len()==dim),"embedding dimension changed");let groups:std::collections::BTreeSet<_>=val.iter().filter(|p|p.positive&&val.iter().any(|q|!q.positive&&q.group==p.group&&q.left==p.left)).map(|p|&p.group).collect();if groups.len()<cfg.min_groups{return Ok((previous.cloned(),ProjectionReport{activated:false,baseline_correct:0,candidate_correct:0,total:0,loss_before:0.,loss_after:0.,reason:"insufficient_independent_ranking_groups".into(),baseline_margin:0.,candidate_margin:0.}));}
if let Some(p)=previous{ensure!(p.encoder_id==cfg.encoder_id&&p.dim==dim&&p.weights.len()==cfg.rank&&p.weights.iter().all(|w|w.len()==dim&&w.iter().all(|v|v.is_finite())),"incompatible prior projection");}let base=previous.map(|p|p.weights.clone()).unwrap_or_default();let mut w=if base.is_empty(){(0..cfg.rank).map(|i|(0..dim).map(|j|(((i+1)*31+(j+1)*17) as f64).sin()*0.02).collect::<Vec<_>>()).collect::<Vec<_>>()}else{base.clone()};let before=tr.iter().map(|p|loss(p,&base,cfg.margin)).sum::<f64>()/tr.len() as f64;
let positives=tr.iter().filter(|p|p.positive).count()as f64;let negatives=tr.len()as f64-positives;for _ in 0..cfg.epochs{let mut grad=vec![vec![0.;dim];cfg.rank];for p in &tr{let d=distance(p,&w);let sign=if p.positive{1.}else if d<cfg.margin{-1.}else{0.};let class_count=if p.positive{positives}else{negatives};for (g,row) in grad.iter_mut().zip(&w){let dot=row.iter().zip(&p.delta).map(|(a,b)|a*b).sum::<f64>();for (x,v) in g.iter_mut().zip(&p.delta){*x+=sign*dot*v/class_count;}}}for (row,g) in w.iter_mut().zip(grad){for (v,d) in row.iter_mut().zip(g){*v-=cfg.learning_rate*(d+cfg.regularization* *v);ensure!(v.is_finite(),"projection diverged");}}}
let b=comparisons(&val,&base);let c=comparisons(&val,&w);let bc=b.iter().filter(|x|**x).count();let cc=c.iter().filter(|x|**x).count();let bm=ranking_margin(&val,&base);let cm=ranking_margin(&val,&w);let activated=(cc>bc||(cc==bc&&cm>bm+0.01))&&!b.iter().zip(&c).any(|(a,b)|*a&&!*b);let after=tr.iter().map(|p|loss(p,&w,cfg.margin)).sum::<f64>()/tr.len() as f64;let report=ProjectionReport{activated,baseline_correct:bc,candidate_correct:cc,total:b.len(),loss_before:before,loss_after:after,baseline_margin:bm,candidate_margin:cm,reason:if activated{"improved_without_regression"}else if b.iter().zip(&c).any(|(x,y)|*x&&!*y){"protected_ordering_regression"}else{"no_independent_improvement"}.into()};Ok((if activated{Some(Projection{encoder_id:cfg.encoder_id.clone(),dim,weights:w})}else{previous.cloned()},report))}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectionCheck {
    pub baseline_correct: usize,
    pub active_correct: usize,
    pub total: usize,
}

impl crate::MappingState {
    /// Measures ordering on an independent set without modifying active state.
    pub fn check_projection(&self, encoder_id: &str, examples: &[Example], encoder: &mut dyn Embedder) -> Result<ProjectionCheck> {
        let p = prepare(examples, encoder)?;
        let weights = if let Some(model) = self.projection() {
            ensure!(model.encoder_id == encoder_id, "projection encoder mismatch");
            ensure!(p.iter().all(|x| x.delta.len() == model.dim), "embedding size mismatch");
            model.weights.as_slice()
        } else { &[] };
        let base = comparisons(&p, &[]);
        let active = comparisons(&p, weights);
        Ok(ProjectionCheck { baseline_correct: base.iter().filter(|x| **x).count(), active_correct: active.iter().filter(|x| **x).count(), total: base.len() })
    }
}
