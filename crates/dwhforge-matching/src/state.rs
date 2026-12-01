//! Active mapping knowledge and user decision memory.
use crate::{engine::evaluate_profiles, extraction::provisional_aliases, learning::supported_groups, *};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Example { pub group: String, pub left: Record, pub right: Record, pub expected: Decision }
impl Example {
    pub(crate) fn same_content(&self, other: &Self) -> bool { self.left.fields == other.left.fields && self.right.fields == other.right.fields }
    pub(crate) fn overlaps(&self, other: &Self) -> bool {
        self.group == other.group || self.same_content(other) || (self.left.fields == other.right.fields && self.right.fields == other.left.fields)
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct AliasSource { pub alias: Alias, pub examples: Vec<Example>, pub min_support: usize }
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct Knowledge {
    pub aliases: Vec<Alias>,
    pub alias_sources: Vec<AliasSource>,
    pub projection: Option<Projection>,
    pub projection_sources: Vec<Example>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MappingState {
    pub(crate) context: MatchingContext,
    pub(crate) active: Knowledge,
    pub(crate) feedback: Vec<Example>,
    pub(crate) protected: Vec<Example>,
    pub(crate) previous: Option<Knowledge>,
    #[serde(default)] pub(crate) pending: Vec<Alias>,
}
impl MappingState {
    pub fn new(context: MatchingContext) -> Result<Self> {
        context.validate()?;
        Ok(Self { context, active: Knowledge::default(), feedback: vec![], protected: vec![], previous: None, pending:vec![] })
    }
    pub fn context(&self) -> &MatchingContext { &self.context }
    pub fn feedback(&self) -> &[Example] { &self.feedback }
    pub fn aliases(&self) -> &[Alias] { &self.active.aliases }
    pub fn pending_aliases(&self)->&[Alias] { &self.pending }
    pub(crate) fn projection(&self) -> Option<&Projection> { self.active.projection.as_ref() }
    /// Feedback is a host-owned decision. It never needs to pass the model's gate.
    pub fn record(&mut self, example: Example) -> Result<()> { self.record_batch([example]) }
    pub fn record_batch(&mut self, examples: impl IntoIterator<Item=Example>) -> Result<()> {
        let mut next = self.clone();
        for example in examples {
            ensure!(!example.group.trim().is_empty() && example.expected != Decision::Review, "invalid feedback");
            next.context.validate_record(&example.left,true)?;
            next.context.validate_record(&example.right,false)?;
            for old in &next.feedback {
                ensure!((old.left.id != example.left.id || old.left.fields == example.left.fields) && (old.right.id != example.right.id || old.right.fields == example.right.fields), "record ID reused with different values; undo obsolete decisions first");
                ensure!(!old.same_content(&example) || old.expected == example.expected, "contradictory feedback; undo first");
            }
            if next.feedback.iter().any(|x| x.left == example.left && x.right == example.right && x.expected == example.expected) { continue; }
            let before = next.protected.len();
            next.protected.retain(|e| !e.same_content(&example) || e.expected == example.expected);
            if next.protected.len() != before { next.previous = None; next.active.projection = None; next.active.projection_sources.clear(); }
            if example.expected == Decision::Reject {
                let raw = next.evaluate_raw(&example.left,&example.right)?;
                if raw.decision == Decision::Match {
                    // Revoke only learned aliases contributing to the newly disproved match.
                    let used: Vec<_> = raw.left_profile.spans.iter().chain(&raw.right_profile.spans)
                        .filter(|s| s.source.ends_with(":learned"))
                        .map(|s| Alias { dimension:s.dimension.clone(),concept:s.concept.clone(),text:normalized(&s.text) }).collect();
                    if !used.is_empty() {
                        next.active.aliases.retain(|a| !used.contains(a));
                        next.active.alias_sources.retain(|a| !used.contains(&a.alias));
                        next.previous = None;
                    }
                }
            }
            next.feedback.push(example);
            next.pending.clear();
        }
        next.prune_unsupported()?;
        *self = next;
        Ok(())
    }
    /// Explicit correction/undo invalidates only knowledge that has lost its evidence.
    pub fn undo(&mut self, left: &Record, right: &Record) -> Result<()> {
        let mut next = self.clone();
        let before = next.feedback.len();
        next.feedback.retain(|e| &e.left != left || &e.right != right);
        if before == next.feedback.len() { return Ok(()); }
        next.protected.retain(|e| e.left.fields != left.fields || e.right.fields != right.fields);
        next.previous = None;
        next.pending.clear();
        next.prune_unsupported()?;
        *self = next;
        Ok(())
    }
    fn prune_unsupported(&mut self) -> Result<()> {
        loop {
            let mut revoke = Vec::new();
            for source in &self.active.alias_sources {
                let mut other = self.active.aliases.clone();
                other.retain(|a| a != &source.alias);
                let surviving: Vec<_> = source.examples.iter().filter(|e| self.feedback.contains(e)).cloned().collect();
                if supported_groups(&self.context,&other,&source.alias,&surviving)?.len() < source.min_support { revoke.push(source.alias.clone()); }
            }
            if revoke.is_empty() { break; }
            self.active.aliases.retain(|a| !revoke.contains(a));
            self.active.alias_sources.retain(|a| !revoke.contains(&a.alias));
            self.previous = None;
        }
        if self.active.projection_sources.iter().any(|e| !self.feedback.contains(e)) {
            self.active.projection = None;
            self.active.projection_sources.clear();
            self.previous = None;
        }
        Ok(())
    }
    pub fn rollback(&mut self) -> Result<()> {
        self.active = self.previous.take().ok_or_else(|| anyhow::anyhow!("no prior adaptation"))?;
        self.pending.clear();
        self.prune_unsupported()?;
        Ok(())
    }
    /// Raw active prediction, deliberately excludes the exact decision memory. Used by the gate.
    pub fn evaluate_raw(&self, left: &Record, right: &Record) -> Result<Evaluation> {
        let lp = self.context.profile(self.aliases(),left,true)?;
        let rp = self.context.profile(self.aliases(),right,false)?;
        Ok(evaluate_profiles(&self.context.semantic,left,right,lp,rp))
    }
    pub fn evaluate(&self, left: &Record, right: &Record, provider: Option<&mut dyn SemanticProvider>) -> Result<Evaluation> {
        let mut out = self.evaluate_raw(left,right)?;
        // Direct human decisions have precedence and never require inference.
        if let Some(f) = self.feedback.iter().find(|f| &f.left == left && &f.right == right) {
            out.decision=f.expected;out.override_applied=true;return Ok(out);
        }
        if out.decision==Decision::Review && !self.pending.is_empty() {
            let mut aliases=self.active.aliases.clone(); aliases.extend(self.pending.iter().cloned());
            let lp=self.context.profile(&aliases,left,true)?;
            let rp=self.context.profile(&aliases,right,false)?;
            let used=self.pending.iter().filter(|a|lp.spans.iter().chain(&rp.spans).any(|s|s.dimension==a.dimension&&s.concept==a.concept&&normalized(&s.text)==normalized(&a.text))).cloned().collect::<Vec<_>>();
            if !used.is_empty() {
                let h=evaluate_profiles(&self.context.semantic,left,right,lp,rp);
                out.feedback_assessment=Some(FeedbackAssessment{suggested_decision:h.decision,relation:h.relation,evidence:h.evidence,aliases:used});
            }
        }
        if let Some(provider) = provider {
            let l = inspect_record(&self.context,left,true,provider)?;
            let r = inspect_record(&self.context,right,false,provider)?;
            let la = provisional_aliases(&self.context,left,true,self.aliases(),&l);
            let ra = provisional_aliases(&self.context,right,false,self.aliases(),&r);
            let lp = self.context.profile_with(left,true,self.aliases(),&la)?;
            let rp = self.context.profile_with(right,false,self.aliases(),&ra)?;
            let hypothesis = evaluate_profiles(&self.context.semantic,left,right,lp,rp);
            out.model_assessment = Some(ModelAssessment { suggested_decision:hypothesis.decision,relation:hypothesis.relation,left:l,right:r,evidence:hypothesis.evidence,left_profile:hypothesis.left_profile,right_profile:hypothesis.right_profile });
        }
        Ok(out)
    }
}
