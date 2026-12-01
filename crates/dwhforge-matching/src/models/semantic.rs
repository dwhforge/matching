//! CPU providers for schema-driven extraction and span classification.
//! Provider-specific labels are translated here, never in the matching engine.
use crate::{ExtractionDimension, ExtractionReport, ExtractionRequest, ModelSpan, SemanticProvider};
use anyhow::{ensure, Result};
use std::path::Path;

#[cfg(feature="gliner")]
pub struct Gliner(gliner_rs::GLiNER2);
#[cfg(feature="gliner")]
impl Gliner {
    pub fn open(dir: &Path) -> Result<Self> {
        ensure!(dir.is_dir(), "local GLiNER model directory required");
        Ok(Self(gliner_rs::GLiNER2::load(dir,&candle_core::Device::Cpu,candle_core::DType::F32)?))
    }
    fn extract_mode(&mut self, request: &ExtractionRequest, dimensions_only: bool) -> Result<ExtractionReport> {
        let mut schema = gliner_rs::Schema::new();
        let mut labels = Vec::new();
        for d in &request.dimensions {
            if dimensions_only || d.concepts.is_empty() {
                let label = d.id.clone();
                let description = if d.description.is_empty() { &d.id } else { &d.description };
                schema = schema.entity_with_description(label.clone(),description.clone());
                labels.push((label,d.id.clone(),None));
            } else {
                for c in &d.concepts {
                    let label = format!("{}: {}",d.id,c.id);
                    let description = format!("{}: {}",if d.description.is_empty(){&d.id}else{&d.description},if c.description.is_empty(){&c.id}else{&c.description});
                    schema = schema.entity_with_description(label.clone(),description);
                    labels.push((label,d.id.clone(),Some(c.id.clone())));
                }
            }
        }
        if labels.is_empty() { return Ok(ExtractionReport { field:request.field.clone(),backend:"gliner2.5".into(),spans:vec![] }); }
        let opts = gliner_rs::ExtractOptions { include_spans:true, include_confidence:true, ..Default::default() };
        let result = self.0.extract(&request.text,&schema,&opts)?;
        let entities = result.get("entities").and_then(|v| v.as_object()).ok_or_else(|| anyhow::anyhow!("unexpected GLiNER output: expected entities object"))?;
        let mut spans = Vec::new();
        for (label,dimension,concept) in labels {
            let Some(rows) = entities.get(&label) else { continue };
            let rows = rows.as_array().ok_or_else(|| anyhow::anyhow!("GLiNER entity list expected"))?;
            for row in rows {
                let text = row.get("text").and_then(|v|v.as_str()).ok_or_else(|| anyhow::anyhow!("GLiNER span text missing"))?;
                let confidence = row.get("confidence").and_then(|v|v.as_f64()).ok_or_else(|| anyhow::anyhow!("GLiNER confidence missing"))? as f32;
                spans.push(ModelSpan { dimension:dimension.clone(),concept:concept.clone(),text:text.to_owned(),confidence });
            }
        }
        Ok(ExtractionReport { field:request.field.clone(),backend:"gliner2.5".into(),spans })
    }
}
#[cfg(feature="gliner")]
impl SemanticProvider for Gliner {
    fn extract(&mut self, request: &ExtractionRequest) -> Result<ExtractionReport> { self.extract_mode(request,false) }
}

#[cfg(feature="gliclass")]
pub struct Gliclass(gliclass_candle::GLiClass);
#[cfg(feature="gliclass")]
impl Gliclass {
    pub fn open(dir: &Path) -> Result<Self> {
        ensure!(dir.is_dir(), "local GLiClass model directory required");
        Ok(Self(gliclass_candle::GLiClass::from_dir(dir,&candle_core::Device::Cpu)?))
    }
    fn classify_span(&mut self, text: &str, dimension: &ExtractionDimension, extraction_confidence: f32) -> Result<Vec<ModelSpan>> {
        if dimension.concepts.is_empty() { return Ok(vec![]); }
        let labels: Vec<_> = dimension.concepts.iter().map(|c| format!("{}: {}",c.id,if c.description.is_empty(){&c.id}else{&c.description})).collect();
        let refs: Vec<_> = labels.iter().map(String::as_str).collect();
        let result = self.0.classify(text,&refs,&gliclass_candle::Options::multi_label(0.5))?;
        let mut spans = Vec::new();
        for prediction in &result.predictions {
            let i = labels.iter().position(|label|label == &prediction.label).ok_or_else(||anyhow::anyhow!("unexpected GLiClass label"))?;
            spans.push(ModelSpan { dimension:dimension.id.clone(),concept:Some(dimension.concepts[i].id.clone()),text:text.into(),confidence:extraction_confidence.min(prediction.score as f32) });
        }
        Ok(spans)
    }
}
#[cfg(feature="gliclass")]
impl SemanticProvider for Gliclass {
    fn extract(&mut self, request: &ExtractionRequest) -> Result<ExtractionReport> {
        let mut spans = Vec::new();
        for d in &request.dimensions { spans.extend(self.classify_span(&request.text,d,1.0)?); }
        Ok(ExtractionReport { field:request.field.clone(),backend:"gliclass".into(),spans })
    }
}

/// The cascade extracts a field-local span for a semantic role, then classifies
/// just that span against the closed concepts for that role. Open spans are retained.
#[cfg(all(feature="gliner",feature="gliclass"))]
pub struct SemanticCascade { gliner: Gliner, classifier: Gliclass }
#[cfg(all(feature="gliner",feature="gliclass"))]
impl SemanticCascade {
    pub fn open(gliner: &Path, gliclass: &Path) -> Result<Self> { Ok(Self { gliner:Gliner::open(gliner)?,classifier:Gliclass::open(gliclass)? }) }
}
#[cfg(all(feature="gliner",feature="gliclass"))]
impl SemanticProvider for SemanticCascade {
    fn extract(&mut self, request: &ExtractionRequest) -> Result<ExtractionReport> {
        let mut spans = self.gliner.extract_mode(request,false)?.spans;
        for span in self.gliner.extract_mode(request,true)?.spans {
            let d = request.dimensions.iter().find(|d|d.id == span.dimension).ok_or_else(||anyhow::anyhow!("unexpected extracted dimension"))?;
            if d.concepts.is_empty() { spans.push(span); }
            else {
                let classified = self.classifier.classify_span(&span.text,d,span.confidence)?;
                if classified.is_empty() { spans.push(span); } else { spans.extend(classified); }
            }
        }
        Ok(ExtractionReport { field:request.field.clone(),backend:"gliner2.5+gliclass".into(),spans })
    }
}

#[cfg(feature="gliclass")]
impl Gliclass {
    fn compare_direction(&mut self, description:&str,left:&str,right:&str)->Result<crate::Relation>{
        use crate::Relation;
        let labels=["equivalent: both values denote the same concept", "conflict: the values denote mutually incompatible concepts", "unknown: not enough evidence, related or broader/narrower concepts"];
        let text=format!("Attribute: {description}\nLeft: {left}\nRight: {right}");
        let result=self.0.classify(&text,&labels,&gliclass_candle::Options::multi_label(0.0))?;
        let mut scores=result.predictions.into_iter().map(|p|(p.label,p.score as f32)).collect::<Vec<_>>();
        scores.sort_by(|a,b|b.1.total_cmp(&a.1));
        if scores.len()!=3 || scores.iter().any(|(_,s)|!s.is_finite() || !(0.0..=1.0).contains(s)) || scores[0].1<0.85 || scores[0].1-scores[1].1<0.20 {return Ok(Relation::Uncertain);}
        Ok(if scores[0].0==labels[0]{Relation::Equivalent}else if scores[0].0==labels[1]{Relation::Conflict}else{Relation::Uncertain})
    }
}
#[cfg(feature="gliclass")]
impl crate::AttributeComparator for Gliclass {
    fn compare(&mut self, description:&str,left:&str,right:&str)->Result<crate::Relation>{
        let a=self.compare_direction(description,left,right)?;
        if a==crate::Relation::Uncertain {return Ok(a);}
        let b=self.compare_direction(description,right,left)?;
        Ok(if a==b {a}else{crate::Relation::Uncertain})
    }
}
