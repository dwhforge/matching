//! Field-local model evidence. Uncalibrated predictions never change an authoritative decision.
use crate::{normalized, tokens, Alias, Concept, DimensionKind, MatchingContext, Record};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractionDimension {
    pub id: String,
    pub description: String,
    pub concepts: Vec<Concept>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractionRequest {
    pub field: String,
    pub text: String,
    pub dimensions: Vec<ExtractionDimension>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSpan {
    pub dimension: String,
    pub text: String,
    /// None is an open-vocabulary span, not an asserted canonical concept.
    pub concept: Option<String>,
    pub confidence: f32,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractionReport {
    pub field: String,
    pub backend: String,
    pub spans: Vec<ModelSpan>,
}
pub trait SemanticProvider {
    fn extract(&mut self, request: &ExtractionRequest) -> Result<ExtractionReport>;
}

pub(crate) fn contains_tokens(text: &str, span: &str) -> bool {
    let needles = tokens(span);
    !needles.is_empty() && tokens(text).windows(needles.len()).any(|w| w == needles.as_slice())
}

/// Model evidence is restricted to the configured fields, dimensions, and actual input spans.
/// A malformed provider response fails the operation rather than being silently trusted.
pub fn inspect_record(ctx: &MatchingContext, record: &Record, left: bool, provider: &mut dyn SemanticProvider) -> Result<Vec<ExtractionReport>> {
    ctx.validate()?;
    ctx.validate_record(record, left)?;
    let mut reports = vec![];
    for (field, value) in &record.fields {
        let Some(text) = value.text() else { continue };
        if tokens(&text).is_empty() { continue; }
        let dimensions = ctx.bindings.iter()
            .filter(|b| if left { b.left.contains(field) } else { b.right.contains(field) })
            .filter_map(|b| ctx.semantic.dimensions.iter().find(|d| d.id == b.dimension && d.kind == DimensionKind::Semantic))
            .map(|d| ExtractionDimension { id: d.id.clone(), description: d.description.clone(), concepts: d.concepts.clone() })
            .collect::<Vec<_>>();
        if dimensions.is_empty() { continue; }
        let report = provider.extract(&ExtractionRequest { field: field.clone(), text: text.clone(), dimensions: dimensions.clone() })?;
        ensure!(report.field == *field && !report.backend.is_empty(), "invalid provider identity or field");
        for span in &report.spans {
            let dim = dimensions.iter().find(|d| d.id == span.dimension)
                .ok_or_else(|| anyhow::anyhow!("provider returned unbound dimension"))?;
            ensure!(span.confidence.is_finite() && (0.0..=1.0).contains(&span.confidence), "invalid model confidence");
            ensure!(contains_tokens(&text, &span.text), "provider span not present in field");
            if let Some(concept) = &span.concept {
                ensure!(dim.concepts.iter().any(|c| c.id == *concept), "provider returned unknown canonical concept");
            }
        }
        reports.push(report);
    }
    Ok(reports)
}

/// Converts only unambiguous, high-confidence predictions into temporary field-local aliases.
/// Open vocabulary is useful for diagnostics; open strings never become hard conflicts or aliases.
pub(crate) fn provisional_aliases(ctx: &MatchingContext, record: &Record, left: bool, known: &[Alias], reports: &[ExtractionReport]) -> BTreeMap<String, Vec<Alias>> {
    let mut candidates: BTreeMap<(String, String), BTreeSet<Alias>> = BTreeMap::new();
    let min_confidence = ctx.model_confidence_per_mille as f32 / 1000.0;
    for report in reports {
        let local = ctx.field_schema(&report.field, left);
        let local_known: Vec<_> = known.iter().filter(|a| local.concept(&a.dimension,&a.concept)).cloned().collect();
        let Some(value) = record.fields.get(&report.field).and_then(|v| v.text()) else { continue };
        for span in &report.spans {
            if span.confidence < min_confidence || !contains_tokens(&value, &span.text) { continue; }
            let text = normalized(&span.text);
            if text.is_empty() { continue; }
            let Some(dim) = local.dimensions.iter().find(|d| d.id == span.dimension) else { continue };
            let concept = match &span.concept {
                Some(c) if local.concept(&span.dimension,c) => c.clone(),
                None if dim.concepts.is_empty() => format!("open:{text}"),
                _ => continue,
            };
            let recognized = crate::context::parse(&local, &local_known, &text);
            if !recognized.spans.is_empty() || recognized.unknown.is_empty() { continue; }
            // A model must not shadow an existing deterministic phrase, even partly.
            let field_profile = crate::context::parse(&local, &local_known, &value);
            let ts = tokens(&value);
            let phrase = tokens(&text);
            let occurrences: Vec<_> = ts.windows(phrase.len()).enumerate().filter(|(_,w)| *w == phrase.as_slice()).map(|(i,_)| i).collect();
            if occurrences.iter().any(|i| field_profile.spans.iter().any(|s| *i < s.end_token && s.start_token < *i + phrase.len())) { continue; }
            candidates.entry((report.field.clone(), text.clone())).or_default().insert(Alias { dimension: span.dimension.clone(), concept, text });
        }
    }
    let mut out: BTreeMap<String, Vec<Alias>> = BTreeMap::new();
    for ((field, _), aliases) in candidates {
        if aliases.len() == 1 { out.entry(field).or_default().extend(aliases); }
    }
    // Different overlapping predictions are ambiguous. Do not let longest-match choose for us.
    for aliases in out.values_mut() {
        let old = aliases.clone();
        aliases.retain(|a| !old.iter().any(|b| a != b && (contains_tokens(&a.text,&b.text) || contains_tokens(&b.text,&a.text))));
    }
    out
}

/// Small bounded cache owned by an evaluation session. No global model state or persistence.
pub struct CachedSemanticProvider<P> {
    inner: P,
    capacity: usize,
    cache: BTreeMap<String, ExtractionReport>,
    calls: usize,
    hits: usize,
}
impl<P: SemanticProvider> CachedSemanticProvider<P> {
    pub fn new(inner: P, capacity: usize) -> Self {
        Self { inner, capacity, cache: BTreeMap::new(), calls: 0, hits: 0 }
    }
    pub fn stats(&self) -> (usize,usize) { (self.calls,self.hits) }
}
impl<P: SemanticProvider> SemanticProvider for CachedSemanticProvider<P> {
    fn extract(&mut self, request: &ExtractionRequest) -> Result<ExtractionReport> {
        let key = serde_json::to_string(request)?;
        if let Some(report) = self.cache.get(&key) { self.hits += 1; return Ok(report.clone()); }
        self.calls += 1;
        let report = self.inner.extract(request)?;
        if self.capacity > 0 {
            // Clear on capacity rather than introduce an unbounded LRU dependency.
            if self.cache.len() >= self.capacity { self.cache.clear(); }
            self.cache.insert(key, report.clone());
        }
        Ok(report)
    }
}
impl SemanticProvider for Box<dyn SemanticProvider> {
    fn extract(&mut self, request: &ExtractionRequest) -> Result<ExtractionReport> { self.as_mut().extract(request) }
}
