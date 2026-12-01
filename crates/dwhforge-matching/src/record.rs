//! Input records and the host-owned mapping contract.
use crate::{context::parse, tokens, Alias, DimensionKind, Policy, Profile, SemanticSchema, Span};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum FieldValue {
    Null,
    Text(String),
    Integer(i64),
    Decimal(String),
    Boolean(bool),
    Date(String),
}
impl FieldValue {
    pub fn text(&self) -> Option<String> {
        match self {
            Self::Null => None,
            Self::Text(x) | Self::Decimal(x) | Self::Date(x) => Some(x.clone()),
            Self::Integer(x) => Some(x.to_string()),
            Self::Boolean(x) => Some(x.to_string()),
        }
    }
    /// Exact dimensions never pass through token normalization. Numeric comparison is decimal,
    /// not floating point. Text IDs preserve leading zeroes and case.
    pub fn exact_key(&self) -> Result<Option<String>> {
        Ok(match self {
            Self::Null => None,
            Self::Text(s) => (!s.trim().is_empty()).then(|| format!("text:{}", s.trim())),
            Self::Integer(n) => Some(format!("number:{n}")),
            Self::Decimal(s) => Some(format!("number:{}", canonical_decimal(s)?)),
            Self::Boolean(b) => Some(format!("bool:{b}")),
            Self::Date(s) => {
                ensure!(valid_date(s), "expected valid ISO date YYYY-MM-DD");
                Some(format!("date:{s}"))
            }
        })
    }
}
fn canonical_decimal(raw: &str) -> Result<String> {
    let raw = raw.trim();
    let negative = raw.starts_with('-');
    let body = raw.strip_prefix('-').or_else(|| raw.strip_prefix('+')).unwrap_or(raw);
    let (whole, fraction) = body.split_once('.').unwrap_or((body, ""));
    ensure!(!whole.is_empty() && whole.bytes().all(|b| b.is_ascii_digit()) && fraction.bytes().all(|b| b.is_ascii_digit()), "invalid decimal literal");
    let whole = whole.trim_start_matches('0');
    let whole = if whole.is_empty() { "0" } else { whole };
    let fraction = fraction.trim_end_matches('0');
    let sign = if negative && (whole != "0" || !fraction.is_empty()) { "-" } else { "" };
    Ok(if fraction.is_empty() { format!("{sign}{whole}") } else { format!("{sign}{whole}.{fraction}") })
}
fn valid_date(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() != 10 || b[4] != b'-' || b[7] != b'-' || !b.iter().enumerate().all(|(i,c)| i == 4 || i == 7 || c.is_ascii_digit()) { return false; }
    let year: u32 = s[..4].parse().unwrap_or(0);
    let month: u32 = s[5..7].parse().unwrap_or(0);
    let day: u32 = s[8..].parse().unwrap_or(0);
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let max = match month { 1|3|5|7|8|10|12 => 31, 4|6|9|11 => 30, 2 if leap => 29, 2 => 28, _ => 0 };
    year > 0 && day > 0 && day <= max
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Record {
    pub id: String,
    pub fields: BTreeMap<String, FieldValue>,
}
impl Record {
    pub fn retrieval_text(&self) -> String {
        self.fields.iter().filter_map(|(k,v)| v.text().map(|s| format!("{k}: {s}"))).collect::<Vec<_>>().join(" | ")
    }
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldSpec {
    pub name: String,
    #[serde(default)] pub description: String,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldBinding {
    pub dimension: String,
    pub left: Vec<String>,
    pub right: Vec<String>,
}
impl FieldBinding {
    pub(crate) fn fields(&self, left: bool) -> &[String] { if left { &self.left } else { &self.right } }
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MatchingContext {
    pub description: String,
    pub semantic: SemanticSchema,
    pub left: Vec<FieldSpec>,
    pub right: Vec<FieldSpec>,
    pub bindings: Vec<FieldBinding>,
    /// Threshold for provisional evidence, not a calibrated match probability.
    #[serde(default = "default_model_confidence")] pub model_confidence_per_mille: u16,
}
fn default_model_confidence() -> u16 { 700 }
impl MatchingContext {
    pub fn validate(&self) -> Result<()> {
        self.semantic.validate()?;
        ensure!(self.model_confidence_per_mille <= 1000, "invalid model threshold");
        ensure!(!self.description.trim().is_empty(), "missing purpose");
        for fields in [&self.left, &self.right] {
            let names: BTreeSet<_> = fields.iter().map(|f| &f.name).collect();
            ensure!(!names.is_empty() && names.len() == fields.len() && names.iter().all(|s| !s.trim().is_empty()), "invalid field schema");
        }
        let mut dimensions = BTreeSet::new();
        for binding in &self.bindings {
            ensure!(dimensions.insert(&binding.dimension) && self.semantic.dimensions.iter().any(|d| d.id == binding.dimension), "invalid binding dimension");
            if self.semantic.dimensions.iter().any(|d| d.id == binding.dimension && d.kind == DimensionKind::Exact) {
                ensure!(binding.left.len() == 1 && binding.right.len() == 1, "exact dimension requires one field per side");
            }
            for (names,schema) in [(&binding.left,&self.left),(&binding.right,&self.right)] {
                let unique: BTreeSet<_> = names.iter().collect();
                ensure!(!names.is_empty() && unique.len() == names.len() && names.iter().all(|n| schema.iter().any(|f| f.name == *n)), "invalid field binding");
            }
        }
        ensure!(dimensions.len() == self.semantic.dimensions.len(), "unbound dimension");
        for left in [true,false] {
            for f in if left { &self.left } else { &self.right } {
                let schema = self.field_schema(&f.name,left);
                let exact = schema.dimensions.iter().filter(|d| d.kind == DimensionKind::Exact).count();
                ensure!(exact == 0 || schema.dimensions.len() == 1, "exact field cannot share another dimension: {}", f.name);
                schema.validate_field_aliases()?;
            }
        }
        Ok(())
    }
    pub(crate) fn validate_record(&self, record: &Record, left: bool) -> Result<()> {
        let schema = if left { &self.left } else { &self.right };
        ensure!(!record.id.is_empty() && record.fields.keys().all(|k| schema.iter().any(|f| f.name == *k)), "unknown field or empty id");
        for v in record.fields.values() { v.exact_key()?; }
        Ok(())
    }
    pub(crate) fn field_schema(&self, field: &str, left: bool) -> SemanticSchema {
        let mut schema = self.semantic.clone();
        schema.dimensions.retain(|d| self.bindings.iter().any(|b| b.dimension == d.id && b.fields(left).iter().any(|f| f == field)));
        schema
    }
    pub(crate) fn overlapping_dimensions(&self, a: &str, b: &str) -> bool {
        if a == b { return true; }
        let Some(a) = self.bindings.iter().find(|x| x.dimension == a) else { return false };
        let Some(b) = self.bindings.iter().find(|x| x.dimension == b) else { return false };
        [true,false].into_iter().any(|left| a.fields(left).iter().any(|f| b.fields(left).contains(f)))
    }
    pub(crate) fn profile(&self, aliases: &[Alias], record: &Record, left: bool) -> Result<Profile> {
        self.profile_with(record,left,aliases,&BTreeMap::new())
    }
    pub(crate) fn profile_with(&self, record: &Record, left: bool, aliases: &[Alias], extras: &BTreeMap<String, Vec<Alias>>) -> Result<Profile> {
        self.validate_record(record,left)?;
        let mut out = Profile::default();
        for (field,value) in &record.fields {
            let ctx = self.field_schema(field,left);
            if ctx.dimensions.is_empty() { continue; }
            if let Some(d) = ctx.dimensions.iter().find(|d| d.kind == DimensionKind::Exact) {
                if let Some(key) = value.exact_key()? {
                    out.values.entry(d.id.clone()).or_default().insert(key.clone());
                    out.spans.push(Span { dimension: d.id.clone(), concept: key, text: value.text().unwrap_or_default(), start_token: 0, end_token: 0, source: format!("{field}:exact") });
                }
                continue;
            }
            let Some(text) = value.text() else { continue };
            let mut local: Vec<_> = aliases.iter().filter(|a| ctx.concept(&a.dimension,&a.concept)).cloned().collect();
            if let Some(extra) = extras.get(field) { local.extend(extra.iter().cloned()); }
            let p = parse(&ctx,&local,&text);
            for (d,values) in p.values { out.values.entry(d).or_default().extend(values); }
            for mut span in p.spans {
                // Preserve the difference between provisional and already acquired knowledge.
                if extras.get(field).is_some_and(|a| a.iter().any(|a| a.dimension == span.dimension && a.concept == span.concept && tokens(&a.text) == tokens(&span.text))) && span.source == "learned" { span.source = "model".into(); }
                span.source = format!("{field}:{}", span.source);
                out.spans.push(span);
            }
            if ctx.dimensions.iter().any(|d| d.policy != Policy::Ignore) { out.unknown.extend(p.unknown.into_iter().map(|x| format!("{field}:{x}"))); }
        }
        Ok(out)
    }
}
