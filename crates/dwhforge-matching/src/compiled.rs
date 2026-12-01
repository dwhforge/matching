//! Offline compilation boundary. A provider proposes knowledge; a host approves an exact snapshot.
use crate::{ContextRequest, MatchingContext, MappingState, SemanticSchema, FieldBinding};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextProposal {
    pub semantic: SemanticSchema,
    pub bindings: Vec<FieldBinding>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompiledPlan {
    pub version: u32,
    pub compiler: String,
    pub context: MatchingContext,
}
impl CompiledPlan {
    pub fn compile(request: &ContextRequest, proposal: ContextProposal, compiler: String) -> Result<Self> {
        let context = MatchingContext {
            description: request.description.clone(), left: request.left_schema.clone(),
            right: request.right_schema.clone(), semantic: proposal.semantic, bindings: proposal.bindings,
            model_confidence_per_mille: 700,
        };
        let plan = Self { version: 1, compiler, context };
        plan.validate()?;
        for r in &request.left_samples { plan.context.validate_record(r, true)?; }
        for r in &request.right_samples { plan.context.validate_record(r, false)?; }
        Ok(plan)
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(self.version == 1, "unsupported compiled plan version");
        ensure!(!self.compiler.trim().is_empty(), "compiler identity required");
        self.context.validate()
    }
    /// Host must supply an independently approved exact context snapshot. Validation is not approval.
    pub fn activate(&self, approved: &MatchingContext) -> Result<MappingState> {
        self.validate()?;
        ensure!(&self.context == approved, "plan differs from approved context");
        MappingState::new(self.context.clone())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn approval_is_exact_and_version_checked() {
        let request: ContextRequest = serde_json::from_str(include_str!("../../../fixtures/v03/bilingual-context-request.json")).unwrap();
        let context: MatchingContext = serde_json::from_str(include_str!("../../../fixtures/v03/bilingual-context.json")).unwrap();
        let mut plan = CompiledPlan::compile(&request, ContextProposal { semantic: context.semantic.clone(), bindings: context.bindings.clone() }, "test".into()).unwrap();
        assert!(plan.activate(&context).is_ok());
        plan.context.semantic.stop_words.push("gas".into());
        assert!(plan.activate(&context).is_err());
        plan.version = 99;
        assert!(plan.validate().is_err());
    }
}
