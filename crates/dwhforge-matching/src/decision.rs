//! Experimental typed decisions. Scores are hypotheses, never automatic mappings.
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionRequest {
    pub context: String,
    pub question: String,
    pub options: BTreeMap<String, String>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionScores {
    pub probabilities: BTreeMap<String, f64>,
}
impl DecisionRequest {
    pub fn validate(&self) -> Result<()> {
        ensure!(!self.question.trim().is_empty(), "empty question");
        ensure!(self.options.len() >= 2, "at least two options required");
        ensure!(self.options.iter().all(|(k,v)| !k.trim().is_empty() && !v.trim().is_empty()), "empty option");
        Ok(())
    }
    pub fn validate_scores(&self, scores: &DecisionScores) -> Result<()> {
        self.validate()?;
        ensure!(self.options.keys().eq(scores.probabilities.keys()), "option IDs differ");
        ensure!(scores.probabilities.values().all(|p| p.is_finite() && (0.0..=1.0).contains(p)), "invalid probability");
        ensure!((scores.probabilities.values().sum::<f64>() - 1.0).abs() <= 0.005, "probabilities do not sum to one");
        Ok(())
    }
}
pub trait DecisionProvider {
    fn score(&mut self, request: &DecisionRequest) -> Result<DecisionScores>;
}
/// Abstention is explicit. This is only a recommendation, not authorization to match.
pub fn suggest<P: DecisionProvider + ?Sized>(provider: &mut P, request: &DecisionRequest, min_probability: f64, min_margin: f64) -> Result<Option<String>> {
    request.validate()?;
    ensure!((0.0..=1.0).contains(&min_probability) && (0.0..=1.0).contains(&min_margin), "invalid threshold");
    let scores = provider.score(request)?;
    request.validate_scores(&scores)?;
    let mut ranked: Vec<_> = scores.probabilities.iter().collect();
    ranked.sort_by(|a,b| b.1.total_cmp(a.1).then_with(|| a.0.cmp(b.0)));
    let (id, p) = ranked[0];
    if id == "unknown" || *p < min_probability || *p - *ranked[1].1 <= min_margin { return Ok(None); }
    Ok(Some(id.clone()))
}
#[cfg(test)]
mod tests {
    use super::*;
    struct Stub(DecisionScores);
    impl DecisionProvider for Stub { fn score(&mut self, _: &DecisionRequest) -> Result<DecisionScores> { Ok(self.0.clone()) } }
    #[test] fn abstain_and_validate() {
        let r=DecisionRequest { context:"Energy".into(), question:"Same?".into(), options:BTreeMap::from([("yes".into(),"same".into()),("unknown".into(),"unknown".into())]) };
        let mut p=Stub(DecisionScores { probabilities:BTreeMap::from([("yes".into(),0.9),("unknown".into(),0.1)]) });
        assert_eq!(suggest(&mut p,&r,0.8,0.2).unwrap(),Some("yes".into()));
        assert_eq!(suggest(&mut p,&r,0.95,0.2).unwrap(),None);
        p.0.probabilities.insert("extra".into(),0.0);
        assert!(suggest(&mut p,&r,0.8,0.2).is_err());
    }
}

/// Persistent experimental subprocess adapter. Host supervises wall-clock timeout;
/// no shell invocation and no model loading for each request.
pub struct ProcessDecisionProvider {
    child: std::process::Child,
    input: std::process::ChildStdin,
    output: std::io::BufReader<std::process::ChildStdout>,
}
impl ProcessDecisionProvider {
    pub fn spawn(command: &mut std::process::Command) -> Result<Self> {
        use std::process::Stdio;
        let mut child=command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::inherit()).spawn()?;
        let input=child.stdin.take().expect("piped stdin");
        let output=std::io::BufReader::new(child.stdout.take().expect("piped stdout"));
        Ok(Self {child,input,output})
    }
}
impl DecisionProvider for ProcessDecisionProvider {
    fn score(&mut self, request: &DecisionRequest) -> Result<DecisionScores> {
        use std::io::{BufRead, Write};
        request.validate()?;
        serde_json::to_writer(&mut self.input, request)?;
        self.input.write_all(b"\n")?;
        self.input.flush()?;
        let mut line=String::new();
        ensure!(self.output.read_line(&mut line)? > 0, "decision worker closed stdout");
        let value: serde_json::Value=serde_json::from_str(&line)?;
        if let Some(error)=value.get("error") { anyhow::bail!("decision worker: {}",error); }
        let scores=serde_json::from_value(value)?;
        request.validate_scores(&scores)?;
        Ok(scores)
    }
}
impl Drop for ProcessDecisionProvider {
    fn drop(&mut self) { let _=self.child.kill(); let _=self.child.wait(); }
}
