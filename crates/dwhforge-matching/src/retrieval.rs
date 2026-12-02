//! Reusable right-side index. No model loading or hidden network access in the core.
use crate::{engine::{grams, gram_score}, Decision, Embedder, Evaluation, MappingState, Record, SemanticProvider};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Candidate {
    pub result: Evaluation,
    /// Reciprocal-rank fusion score, not a probability of identity.
    pub score: f64,
    pub sources: Vec<String>,
}
pub struct CandidateIndex {
    records: Vec<Record>,
    by_id: HashMap<String, usize>,
    grams: Vec<BTreeSet<String>>,
    encoder_id: Option<String>,
    embeddings: Vec<Vec<f32>>,
}
#[derive(Default)]
struct Ranked {
    score: f64,
    sources: Vec<String>,
}
fn unit(v: &[f32]) -> Result<Vec<f32>> {
    ensure!(!v.is_empty() && v.iter().all(|x| x.is_finite()), "invalid embedding");
    let norm = v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    ensure!(norm > 0., "zero embedding");
    Ok(v.iter().map(|x| (*x as f64 / norm) as f32).collect())
}
fn score(a: &[f32], b: &[f32]) -> Result<f64> {
    ensure!(a.len() == b.len(), "embedding size mismatch");
    Ok(-a.iter().zip(b).map(|(x,y)| (*x as f64 - *y as f64).powi(2)).sum::<f64>())
}
fn merge(pool: &mut BTreeMap<usize,Ranked>, scores: &[f64], source: &str, k: usize) {
    let mut ranked: Vec<_> = scores.iter().copied().enumerate().collect();
    ranked.sort_by(|a,b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    for (rank,(i,_)) in ranked.into_iter().take(k).enumerate() {
        let entry = pool.entry(i).or_default();
        entry.score += 1. / (60. + rank as f64);
        entry.sources.push(source.into());
    }
}
/// Incremental acquisition of RIGHT. The caller controls source paging and
/// memory budget, but fuzzy/model indexing is built only once in `finish`.
/// This builder deliberately contains no DWHQuery, DuckDB or transport types.
pub struct CandidateIndexBuilder {
    records: Vec<Record>,
    ids: HashSet<String>,
    bytes: usize,
    max_bytes: usize,
}
impl CandidateIndexBuilder {
    pub fn new(max_bytes: usize) -> Result<Self> {
        ensure!(max_bytes > 0, "RIGHT memory budget must be positive");
        Ok(Self { records: Vec::new(), ids: HashSet::new(), bytes: 0, max_bytes })
    }
    pub fn push_batch(&mut self, batch: impl IntoIterator<Item=Record>) -> Result<()> {
        for r in batch {
            ensure!(!r.id.is_empty() && !self.ids.contains(&r.id), "duplicate or empty RIGHT identity");
            // Conservative estimate: include value payload and indexing overhead;
            // no silent truncation of the acquired universe.
            let approx = r.id.len().saturating_add(256).saturating_add(
                r.fields.iter().map(|(k,v)| k.len().saturating_add(
                    v.text().map_or(0, |s| s.len())).saturating_add(96)).sum::<usize>());
            self.bytes = self.bytes.checked_add(approx).ok_or_else(|| anyhow::anyhow!("RIGHT memory size overflow"))?;
            ensure!(self.bytes <= self.max_bytes, "RIGHT memory budget exceeded: acquired {}/{} bytes", self.bytes, self.max_bytes);
            self.ids.insert(r.id.clone());
            self.records.push(r);
        }
        Ok(())
    }
    pub fn len(&self) -> usize { self.records.len() }
    pub fn is_empty(&self) -> bool { self.records.is_empty() }
    pub fn estimated_bytes(&self) -> usize { self.bytes }
    pub fn finish(self, encoder: Option<(&str, &mut dyn Embedder)>) -> Result<CandidateIndex> {
        CandidateIndex::build(self.records, encoder)
    }
}
impl CandidateIndex {
    /// Exact identity lookup is NOT subject to approximate Top-K retrieval.
    /// Used by host adapters to verify manually selected candidates against
    /// the same frozen RIGHT snapshot and library-owned decision policy.
    pub fn record(&self, id: &str) -> Option<&Record> {
        self.by_id.get(id).map(|index| &self.records[*index])
    }
    pub fn len(&self) -> usize { self.records.len() }
    pub fn is_empty(&self) -> bool { self.records.is_empty() }
    pub fn records(&self) -> &[Record] { &self.records }
    /// Encodes RIGHT once in bounded batches. Frozen embeddings can be reused after retraining.
    pub fn build(records: Vec<Record>, encoder: Option<(&str, &mut dyn Embedder)>) -> Result<Self> {
        let ids: BTreeSet<_> = records.iter().map(|r| &r.id).collect();
        ensure!(ids.len() == records.len() && ids.iter().all(|id| !id.is_empty()), "duplicate or empty right IDs");
        let texts: Vec<_> = records.iter().map(Record::retrieval_text).collect();
        let grams = texts.iter().map(|t| grams(t)).collect();
        let mut embeddings: Vec<Vec<f32>> = Vec::new();
        let encoder_id = if let Some((id, model)) = encoder {
            ensure!(!id.is_empty(), "encoder ID required");
            for batch in texts.chunks(128) {
                let rows = model.encode(batch)?;
                ensure!(rows.len() == batch.len(), "invalid encoder count");
                for row in rows {
                    ensure!(embeddings.first().is_none_or(|v| v.len() == row.len()), "encoder dimension changed");
                    embeddings.push(unit(&row)?);
                }
            }
            Some(id.to_owned())
        } else { None };
        let by_id = records.iter().enumerate().map(|(i, r)| (r.id.clone(), i)).collect();
        Ok(Self { records, by_id, grams, encoder_id, embeddings })
    }
    /// k is the retrieval budget per source. Model extraction runs only on retrieved candidates.
    /// Confirmed pairs in the right catalog always remain available, even outside top-k.
    pub fn search(&self, state: &MappingState, left: &Record, k: usize, encoder: Option<(&str,&mut dyn Embedder)>, mut semantic: Option<&mut dyn SemanticProvider>) -> Result<Vec<Candidate>> {
        ensure!(k > 0, "k must be positive");
        state.context().validate_record(left,true)?;
        let query = left.retrieval_text();
        let qgrams = grams(&query);
        let fuzzy: Vec<_> = self.grams.iter().map(|g| gram_score(&qgrams,g) as f64).collect();
        let mut pool = BTreeMap::new();
        merge(&mut pool,&fuzzy,"fuzzy",k);
        let mut base = Vec::new();
        let mut learned = Vec::new();
        match (self.encoder_id.as_deref(),encoder) {
            (None,None) => {},
            (Some(expected),Some((id,model))) if expected == id => {
                let rows = model.encode(&[query])?;
                ensure!(rows.len() == 1, "invalid query embedding count");
                let q = unit(&rows[0])?;
                base = self.embeddings.iter().map(|v| score(&q,v)).collect::<Result<Vec<_>>>()?;
                merge(&mut pool,&base,"semantic",k);
                if let Some(p) = state.projection() {
                    let projected = p.encode(id,&q)?;
                    learned = self.embeddings.iter().map(|v| score(&projected,&p.encode(id,v)?)).collect::<Result<Vec<_>>>()?;
                    merge(&mut pool,&learned,"projection",k);
                }
            },
            _ => anyhow::bail!("index encoder mismatch"),
        }
        for (i,r) in self.records.iter().enumerate() {
            if state.feedback().iter().any(|e| &e.left == left && &e.right == r) { pool.entry(i).or_default().sources.push("feedback".into()); }
        }
        let mut out = Vec::new();
        for (i,ranked) in pool {
            let mut result = match semantic.as_mut() {
                Some(provider) => state.evaluate(left,&self.records[i],Some(&mut **provider))?,
                None => state.evaluate(left,&self.records[i],None)?,
            };
            result.semantic = base.get(i).map(|v| (1.0+v/2.0).clamp(-1.,1.) as f32);
            result.adaptive_score = learned.get(i).copied();
            out.push(Candidate { result, score:ranked.score,sources:ranked.sources });
        }
        let priority = |r: &Evaluation| match (r.decision,r.override_applied) {
            (Decision::Match,true) => 0,
            (Decision::Match,false) => 1,
            (Decision::Review,_) => 2,
            (Decision::Reject,_) => 3,
        };
        // Model-only suggestions order unresolved candidates but never override a policy decision.
        let suggestion = |r: &Evaluation| if r.decision != Decision::Review { 0 } else { match r.suggested_decision() {
            Decision::Match => 0, Decision::Reject => 2, _ => 1,
        }};
        out.sort_by(|a,b| priority(&a.result).cmp(&priority(&b.result)).then(suggestion(&a.result).cmp(&suggestion(&b.result))).then(b.score.total_cmp(&a.score)).then(a.result.right.id.cmp(&b.result.right.id)));
        Ok(out)
    }
}

#[cfg(test)]
mod incremental_index_tests {
    use super::*;
    use crate::FieldValue;
    fn row(id:&str) -> Record {
        Record { id:id.to_owned(), fields: [("name".to_owned(), FieldValue::Text(id.to_owned()))].into_iter().collect() }
    }
    #[test]
    fn builder_keeps_all_right_rows_and_exact_identity() {
        let mut builder=CandidateIndexBuilder::new(10_000_000).unwrap();
        builder.push_batch([row("left"),row("right")]).unwrap();
        builder.push_batch([row("late")]).unwrap();
        assert_eq!(builder.len(),3);
        let index=builder.finish(None).unwrap();
        assert_eq!(index.len(),3);
        assert_eq!(index.record("late").unwrap().id,"late");
        assert!(index.record("missing").is_none());
    }
    #[test]
    fn builder_rejects_duplicate_and_memory_overflow() {
        let mut b=CandidateIndexBuilder::new(10000).unwrap();
        b.push_batch([row("a")]).unwrap();
        assert!(b.push_batch([row("a")]).is_err());
        let mut small=CandidateIndexBuilder::new(1).unwrap();
        assert!(small.push_batch([row("a")]).is_err());
    }
}
