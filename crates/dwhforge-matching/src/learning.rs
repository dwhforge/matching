//! One staged retraining operation. Providers suggest knowledge; the gate controls activation.
use crate::{context::parse, extraction::{contains_tokens, provisional_aliases}, state::AliasSource, *};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LearningConfig {
    pub min_support: usize,
    pub min_validation_groups: usize,
    #[serde(default)] pub projection: Option<ProjectionConfig>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LearningReport {
    pub accepted: Vec<Alias>,
    pub rejected: Vec<Alias>,
    pub projection: Option<ProjectionReport>,
    pub model_proposals: Vec<Alias>,
    pub knowledge_proposals: Vec<Alias>,
    pub training_groups: usize,
    pub validation_groups: usize,
    pub status: String,
    pub elapsed_ms: f64,
    #[serde(default)] pub pending: Vec<Alias>,
    #[serde(default)] pub provider_errors: Vec<String>,
    #[serde(default)] pub remembered_decisions: usize,
}
#[derive(Default)]
pub struct LearningServices<'a> {
    pub knowledge: Option<&'a mut dyn KnowledgeProvider>,
    pub semantic: Option<&'a mut dyn SemanticProvider>,
    pub encoder: Option<&'a mut dyn Embedder>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextRequest {
    pub description: String,
    pub left_schema: Vec<FieldSpec>,
    pub right_schema: Vec<FieldSpec>,
    pub left_samples: Vec<Record>,
    pub right_samples: Vec<Record>,
}
pub trait KnowledgeProvider {
    fn propose_context(&mut self, request: &ContextRequest) -> Result<MatchingContext>;
    fn propose_aliases(&mut self, context: &MatchingContext, training: &[Example]) -> Result<Vec<Alias>>;
}
pub fn compile_context(provider: &mut dyn KnowledgeProvider, request: &ContextRequest) -> Result<MatchingContext> {
    let ctx = provider.propose_context(request)?;
    ctx.validate()?;
    ensure!(ctx.left == request.left_schema && ctx.right == request.right_schema && ctx.description == request.description, "provider changed requested schema or purpose");
    for r in &request.left_samples { ctx.validate_record(r,true)?; }
    for r in &request.right_samples { ctx.validate_record(r,false)?; }
    Ok(ctx)
}
/// Stable group split: 25% validation, 75% training. Host group IDs must encode actual clusters.
pub fn split_feedback(examples: &[Example]) -> (Vec<Example>,Vec<Example>) {
    examples.iter().cloned().partition(|e| e.group.as_bytes().iter().fold(14695981039346656037u64, |h,b| (h ^ *b as u64).wrapping_mul(1099511628211)) % 4 != 3)
}
pub(crate) fn training_partition(feedback: &[Example], validation: &[Example], protected: &[Example]) -> (Vec<Example>,Vec<Example>) {
    let (mut train,checks) = if validation.is_empty() { split_feedback(feedback) } else { (feedback.to_vec(),validation.to_vec()) };
    train.retain(|e| !protected.iter().any(|v| e.overlaps(v)));
    (train,checks)
}
fn group_count(examples: &[Example]) -> usize { examples.iter().map(|e| &e.group).collect::<BTreeSet<_>>().len() }
fn local_aliases(schema: &SemanticSchema, aliases: &[Alias]) -> Vec<Alias> { aliases.iter().filter(|a| schema.concept(&a.dimension,&a.concept)).cloned().collect() }
/// Supports an alias only when it appears in a field bound to the dimension, and
/// the other side already provides that concept. Duplicate content is not independent support.
pub(crate) fn supported_groups(context: &MatchingContext, known: &[Alias], a: &Alias, train: &[Example]) -> Result<BTreeSet<String>> {
    let Some(binding) = context.bindings.iter().find(|b| b.dimension == a.dimension) else { return Ok(BTreeSet::new()) };
    let mut groups = BTreeSet::new();
    let mut contents = BTreeSet::new();
    for e in train.iter().filter(|e| e.expected == Decision::Match) {
        for left in [true,false] {
            let (record,other) = if left { (&e.left,&e.right) } else { (&e.right,&e.left) };
            let p = context.profile(known,other,!left)?;
            if !p.values.get(&a.dimension).is_some_and(|s| s.contains(&a.concept)) { continue; }
            let mut observed = false;
            for field in binding.fields(left) {
                let Some(text) = record.fields.get(field).and_then(FieldValue::text) else { continue };
                if !contains_tokens(&text,&a.text) { continue; }
                let local = context.field_schema(field,left);
                let profile = parse(&local,&local_aliases(&local,known),&text);
                let phrase = tokens(&a.text);
                let ts = tokens(&text);
                if ts.windows(phrase.len()).enumerate().any(|(i,w)| w == phrase.as_slice() && !profile.spans.iter().any(|s| i < s.end_token && s.start_token < i+phrase.len())) { observed = true; break; }
            }
            if observed {
                let content = serde_json::to_string(&(&e.left.fields,&e.right.fields))?;
                if contents.insert(content) { groups.insert(e.group.clone()); }
                break;
            }
        }
    }
    Ok(groups)
}
fn terminology(state: &MappingState, train: &[Example]) -> Result<BTreeSet<Alias>> {
    let mut proposals = BTreeSet::new();
    for e in train.iter().filter(|e| e.expected == Decision::Match) {
        let l = state.context.profile(state.aliases(),&e.left,true)?;
        let r = state.context.profile(state.aliases(),&e.right,false)?;
        for b in &state.context.bindings {
            for (left,known,unknown,record) in [(false,&l,&r,&e.right),(true,&r,&l,&e.left)] {
                if unknown.values.contains_key(&b.dimension) { continue; }
                let Some(v) = known.values.get(&b.dimension) else { continue };
                if v.len() != 1 { continue; }
                for field in b.fields(left) {
                    let Some(text) = record.fields.get(field).and_then(FieldValue::text) else { continue };
                    let local = state.context.field_schema(field,left);
                    let p = parse(&local,&local_aliases(&local,state.aliases()),&text);
                    if !p.unknown.is_empty() && p.unknown.len() <= 6 && tokens(&text).windows(p.unknown.len()).any(|w| w == p.unknown.as_slice()) {
                        proposals.insert(Alias { dimension:b.dimension.clone(),concept:v.iter().next().unwrap().clone(),text:p.unknown.join(" ") });
                    }
                }
            }
        }
    }
    Ok(proposals)
}
fn collision(state: &MappingState, a: &Alias) -> bool {
    let n = normalized(&a.text);
    if n.is_empty() || !state.context.semantic.concept(&a.dimension,&a.concept) { return true; }
    let ctx = &state.context;
    let mut local = ctx.semantic.clone();
    local.dimensions.retain(|d| ctx.overlapping_dimensions(&a.dimension,&d.id));
    !parse(&local,&local_aliases(&local,state.aliases()),&n).spans.is_empty()
}
fn validate_partition(state: &MappingState, train: &[Example], checks: &[Example]) -> Result<()> {
    ensure!(checks.iter().all(|v| !train.iter().any(|t| t.overlaps(v))), "validation overlaps training");
    for (i,e) in checks.iter().enumerate() {
        ensure!(!e.group.trim().is_empty(), "empty validation group");
        state.context.validate_record(&e.left,true)?;
        state.context.validate_record(&e.right,false)?;
        ensure!(!checks[..i].iter().chain(&state.protected).chain(state.feedback()).any(|old| old.same_content(e) && old.expected != e.expected), "contradictory validation label");
    }
    Ok(())
}
fn admit_alias(state: &mut MappingState, a: &Alias, train: &[Example], checks: &[Example], config: &LearningConfig) -> Result<bool> {
    if collision(state,a) { return Ok(false); }
    let groups = supported_groups(&state.context,state.aliases(),a,train)?;
    if groups.len() < config.min_support { return Ok(false); }
    let mut candidate = state.clone();
    candidate.active.aliases.push(a.clone());
    let mut gain = 0;
    for e in checks.iter().chain(&state.protected).chain(train) {
        let before = state.evaluate_raw(&e.left,&e.right)?.decision;
        let after = candidate.evaluate_raw(&e.left,&e.right)?.decision;
        if (before == e.expected && after != e.expected) || (after == Decision::Match && e.expected != Decision::Match) { return Ok(false); }
    }
    for e in checks {
        let before = state.evaluate_raw(&e.left,&e.right)?.decision;
        let after = candidate.evaluate_raw(&e.left,&e.right)?.decision;
        gain += (before != e.expected && after == e.expected) as usize;
    }
    if gain == 0 { return Ok(false); }
    let sources = train.iter().filter(|e| groups.contains(&e.group)).cloned().collect();
    candidate.active.alias_sources.push(AliasSource { alias:a.clone(),examples:sources,min_support:config.min_support });
    *state = candidate;
    Ok(true)
}
/// Repeated user evidence can support a REVIEW suggestion even when there is no
/// independent validation set. This never promotes a synonym into active knowledge.
fn collect_pending(state:&MappingState,cfg:&LearningConfig)->Result<Vec<Alias>> {
    let feedback=state.feedback();
    let candidates=terminology(state,feedback)?;
    let mut shadow=state.clone();
    let mut pending=Vec::new();
    for a in candidates {
        if collision(&shadow,&a)||supported_groups(&state.context,state.aliases(),&a,feedback)?.len()<cfg.min_support {continue;}
        let mut candidate=shadow.clone();candidate.active.aliases.push(a.clone());
        let mut gain=0;let mut safe=true;
        for e in feedback.iter().chain(&state.protected) {
            let before=shadow.evaluate_raw(&e.left,&e.right)?.decision;
            let after=candidate.evaluate_raw(&e.left,&e.right)?.decision;
            if (before==e.expected&&after!=e.expected)||(after==Decision::Match&&e.expected!=Decision::Match){safe=false;break;}
            gain+=(before!=e.expected&&after==e.expected) as usize;
        }
        if safe&&gain>0 {shadow=candidate;pending.push(a);}
    }
    Ok(pending)
}
impl MappingState {
    /// Model services are optional, and never receive validation/holdout examples.
    /// Failed knowledge inference is reported; independent deterministic learning can continue.
    /// Invalid semantic evidence or a failed validation leaves active knowledge unchanged.
    pub fn retrain(&mut self, cfg: &LearningConfig, validation: &[Example], mut services: LearningServices<'_>) -> Result<LearningReport> {
        let start = std::time::Instant::now();
        self.context.validate()?;
        ensure!(cfg.min_support >= 2 && cfg.min_validation_groups > 0, "invalid learning config");
        let (train,checks) = training_partition(self.feedback(),validation,&self.protected);
        validate_partition(self,&train,&checks)?;
        let mut report = LearningReport { accepted:vec![],rejected:vec![],projection:None,model_proposals:vec![],knowledge_proposals:vec![],training_groups:group_count(&train),validation_groups:group_count(&checks),status:"no_improvement".into(),elapsed_ms:0.0,pending:vec![],provider_errors:vec![],remembered_decisions:self.feedback().len() };
        if report.validation_groups < cfg.min_validation_groups || report.training_groups < cfg.min_support {
            report.status = "insufficient_independent_feedback".into();
            if validation.is_empty() {report.pending=collect_pending(self,cfg)?;self.pending=report.pending.clone();}
            report.elapsed_ms = start.elapsed().as_secs_f64()*1000.;
            return Ok(report);
        }
        let mut proposals = terminology(self,&train)?;
        if let Some(provider) = services.knowledge.as_deref_mut() {
            match provider.propose_aliases(&self.context,&train) {
                Ok(aliases)=>{report.knowledge_proposals=aliases;proposals.extend(report.knowledge_proposals.iter().cloned());},
                Err(e)=>report.provider_errors.push(format!("knowledge provider: {e:#}")),
            }
        }
        if let Some(provider) = services.semantic.as_deref_mut() {
            let mut model_proposals = BTreeSet::new();
            for e in train.iter().filter(|e| e.expected == Decision::Match) {
                for (record,left) in [(&e.left,true),(&e.right,false)] {
                    let reports = inspect_record(&self.context,record,left,provider)?;
                    model_proposals.extend(provisional_aliases(&self.context,record,left,self.aliases(),&reports).into_values().flatten().filter(|a| self.context.semantic.concept(&a.dimension,&a.concept)));
                }
            }
            report.model_proposals = model_proposals.into_iter().collect();
            proposals.extend(report.model_proposals.iter().cloned());
        }
        let proposals: BTreeSet<_> = proposals.into_iter().map(|mut a| { a.text=normalized(&a.text); a }).collect();
        let mut next = self.clone();
        for a in &proposals {
            if admit_alias(&mut next,a,&train,&checks,cfg)? { report.accepted.push(a.clone()); }
            else { report.rejected.push(a.clone()); }
        }
        if let Some(pc) = &cfg.projection {
            let encoder = services.encoder.take().ok_or_else(|| anyhow::anyhow!("projection requires encoder"))?;
            let mut gate = checks.clone();
            for e in &self.protected { if !gate.contains(e) { gate.push(e.clone()); } }
            let (candidate,r) = train_projection(pc,&train,&gate,self.projection(),encoder)?;
            if r.activated { next.active.projection = candidate; next.active.projection_sources = train.clone(); }
            report.projection = Some(r);
        }
        if !report.accepted.is_empty() || report.projection.as_ref().is_some_and(|r| r.activated) {
            for e in checks { if !next.protected.contains(&e) { next.protected.push(e); } }
            next.previous = Some(self.active.clone());
            report.status = "activated".into();
        }
        if validation.is_empty() {report.pending=collect_pending(&next,cfg)?;}
        next.pending=report.pending.clone();
        *self=next;
        report.elapsed_ms = start.elapsed().as_secs_f64()*1000.;
        Ok(report)
    }
}
