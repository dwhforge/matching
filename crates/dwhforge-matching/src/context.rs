//! Deterministic semantic dictionary and token-level parsing.
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Policy { Equal, LeftSubset, Ignore }
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DimensionKind { #[default] Semantic, Exact }
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Concept {
    pub id: String,
    #[serde(default)] pub aliases: Vec<String>,
    #[serde(default)] pub description: String,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Dimension {
    pub id: String,
    pub policy: Policy,
    #[serde(default)] pub kind: DimensionKind,
    #[serde(default)] pub description: String,
    #[serde(default)] pub concepts: Vec<Concept>,
    #[serde(default)] pub required: bool,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SemanticSchema {
    pub id: String,
    pub dimensions: Vec<Dimension>,
    #[serde(default)] pub stop_words: Vec<String>,
}
pub fn tokens(s: &str) -> Vec<String> { s.to_lowercase().split(|c:char| !c.is_alphanumeric()).filter(|x| !x.is_empty()).map(str::to_owned).collect() }
pub fn normalized(s: &str) -> String { tokens(s).join(" ") }
impl SemanticSchema {
    pub fn validate(&self) -> Result<()> {
        ensure!(!self.id.trim().is_empty(), "empty context id");
        ensure!(self.dimensions.iter().any(|d| d.policy != Policy::Ignore), "at least one active dimension required");
        let mut dims = BTreeSet::new();
        for d in &self.dimensions {
            ensure!(!d.id.trim().is_empty() && dims.insert(&d.id), "duplicate/empty dimension {}", d.id);
            if d.kind == DimensionKind::Exact { ensure!(d.concepts.is_empty(), "exact dimension must not have concepts"); }
            let mut ids = BTreeSet::new();
            let mut aliases = BTreeMap::new();
            for c in &d.concepts {
                ensure!(!c.id.trim().is_empty() && ids.insert(&c.id), "duplicate/empty concept {}", c.id);
                for a in std::iter::once(&c.id).chain(c.aliases.iter()) {
                    let n = normalized(a);
                    ensure!(!n.is_empty(), "empty alias");
                    if let Some(old) = aliases.insert(n.clone(),&c.id) { ensure!(old == &c.id, "ambiguous alias {n}"); }
                }
            }
        }
        Ok(())
    }
    /// Identical terms in distinct, non-overlapping physical fields are legitimate.
    pub(crate) fn validate_field_aliases(&self) -> Result<()> {
        let mut all = BTreeMap::new();
        for d in &self.dimensions {
            for c in &d.concepts {
                for a in std::iter::once(&c.id).chain(c.aliases.iter()) {
                    let n = normalized(a);
                    if let Some(old) = all.insert(n.clone(),(&d.id,&c.id)) { ensure!(old == (&d.id,&c.id), "ambiguous field alias {n}"); }
                }
            }
        }
        Ok(())
    }
    pub fn concept(&self,d:&str,c:&str) -> bool { self.dimensions.iter().any(|x| x.id == d && x.concepts.iter().any(|v| v.id == c)) }
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub struct Alias { pub dimension: String, pub concept: String, pub text: String }
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Span { pub dimension: String, pub concept: String, pub text: String, pub start_token: usize, pub end_token: usize, pub source: String }
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Profile { pub values: BTreeMap<String,BTreeSet<String>>, pub spans: Vec<Span>, pub unknown: Vec<String> }
pub(crate) fn parse(ctx: &SemanticSchema, aliases: &[Alias], text: &str) -> Profile {
    let ts = tokens(text);
    let mut dict = Vec::new();
    for d in &ctx.dimensions {
        for c in &d.concepts {
            for a in std::iter::once(&c.id).chain(c.aliases.iter()) { dict.push((tokens(a),d.id.clone(),c.id.clone(),"context")); }
        }
    }
    for a in aliases { dict.push((tokens(&a.text),a.dimension.clone(),a.concept.clone(),"learned")); }
    dict.sort_by(|a,b| b.0.len().cmp(&a.0.len()).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let stops: BTreeSet<_> = ctx.stop_words.iter().flat_map(|s| tokens(s)).collect();
    let mut p = Profile::default();
    let mut i = 0;
    while i < ts.len() {
        if let Some((t,d,c,source)) = dict.iter().find(|(t,_,_,_)| !t.is_empty() && ts[i..].starts_with(t)) {
            p.values.entry(d.clone()).or_default().insert(c.clone());
            p.spans.push(Span { dimension:d.clone(),concept:c.clone(),text:ts[i..i+t.len()].join(" "),start_token:i,end_token:i+t.len(),source:source.to_string() });
            i += t.len();
        } else {
            if !stops.contains(&ts[i]) { p.unknown.push(ts[i].clone()); }
            i += 1;
        }
    }
    p
}
