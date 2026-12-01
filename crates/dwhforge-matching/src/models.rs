//! Optional local model implementations, independent from the host and business rules.
#[cfg(feature="static-model")]
pub struct Model2Vec(model2vec_rs::model::StaticModel);
#[cfg(feature="static-model")]
impl Model2Vec {
    pub fn open(dir: &std::path::Path) -> anyhow::Result<Self> {
        use anyhow::Context;
        anyhow::ensure!(dir.is_dir(),"local Model2Vec directory required");
        Ok(Self(model2vec_rs::model::StaticModel::from_pretrained(dir.to_str().context("non-UTF8 path")?,None,None,None)?))
    }
}
#[cfg(feature="static-model")]
impl crate::Embedder for Model2Vec {
    fn encode(&mut self,texts:&[String])->anyhow::Result<Vec<Vec<f32>>>{Ok(self.0.encode(texts))}
}
/// Distilled BERT FRIDA from v4, with mean pooling and explicit paraphrase prefix.
/// The one-time exporter validates Torch/ONNX parity and emits matching-frida.json.
#[cfg(feature="onnx")]
pub struct Frida {
    tokenizer:tokenizers::Tokenizer,
    session:ort::session::Session,
    manifest:FridaManifest,
    inference_calls:u64,
}
#[cfg(feature="onnx")]
#[derive(serde::Deserialize)]
struct FridaManifest {model:String,architecture:String,pooling:String,prefix:String,max_length:usize,dimension:usize,parity_max_abs_error:f64,single_parity_max_abs_error:f64}
#[cfg(feature="onnx")]
impl Frida {
    pub fn open(dir:&std::path::Path,threads:usize)->anyhow::Result<Self>{
        use anyhow::{ensure,anyhow};
        let manifest:FridaManifest=serde_json::from_slice(&std::fs::read(dir.join("matching-frida.json"))?)?;
        ensure!(manifest.model=="sergeyzh/rubert-mini-frida"&&manifest.architecture=="bert"&&manifest.pooling=="attention_mask_mean_l2"&&manifest.dimension==312&&manifest.prefix=="paraphrase: "&&(1..=512).contains(&manifest.max_length)&&manifest.parity_max_abs_error<2e-4&&manifest.single_parity_max_abs_error<2e-4,"wrong or unverified FRIDA export; run tools/export_frida.py");
        let mut tokenizer=tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e|anyhow!(e.to_string()))?;
        tokenizer.with_padding(None);
        tokenizer.with_truncation(Some(tokenizers::TruncationParams{max_length:manifest.max_length,..Default::default()})).map_err(|e|anyhow!(e.to_string()))?;
        let session=ort::session::Session::builder()?.with_intra_threads(threads.max(1))?.commit_from_file(dir.join("model.onnx"))?;
        Ok(Self{tokenizer,session,manifest,inference_calls:0})
    }
}
#[cfg(feature="onnx")]
impl crate::Embedder for Frida {
    fn native_inference_calls(&self)->Option<u64>{Some(self.inference_calls)}
    fn encode(&mut self,texts:&[String])->anyhow::Result<Vec<Vec<f32>>>{
        use anyhow::{ensure,anyhow};use ort::value::Tensor;
        let mut rows=Vec::with_capacity(texts.len());
        for text in texts {
            let e=self.tokenizer.encode(format!("{}{text}",self.manifest.prefix),true).map_err(|e|anyhow!(e.to_string()))?;
            ensure!(e.len()>0,"empty FRIDA tokenization");
            let tensor=|v:&[u32]|Tensor::from_array(([1usize,e.len()],v.iter().map(|&x|x as i64).collect::<Vec<_>>()));
            self.inference_calls+=1;
            let out=self.session.run(ort::inputs!["input_ids"=>tensor(e.get_ids())?,"attention_mask"=>tensor(e.get_attention_mask())?])?;
            let(shape,data)=out["embedding"].try_extract_tensor::<f32>()?;
            ensure!(shape.len()==2&&shape[0]==1&&shape[1]==self.manifest.dimension as i64&&data.len()==self.manifest.dimension&&data.iter().all(|x|x.is_finite()),"unexpected FRIDA embedding");
            rows.push(data.to_vec());
        }
        Ok(rows)
    }
}
#[cfg(any(feature="gliner",feature="gliclass"))]
mod semantic;
#[cfg(any(feature="gliner",feature="gliclass"))]
pub use semantic::*;

/// Official mMARCO multilingual MiniLM ONNX relevance scorer. Not an identity-trained matcher.
/// The caller must independently calibrate and evaluate relevance scores for matching.
#[cfg(feature="onnx")]
pub struct MmarcoCrossEncoder {tokenizer:tokenizers::Tokenizer,session:ort::session::Session}
#[cfg(feature="onnx")]
impl MmarcoCrossEncoder {
    pub fn open(dir:&std::path::Path,threads:usize)->anyhow::Result<Self>{
        use anyhow::anyhow;
        let mut tokenizer=tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e|anyhow!(e.to_string()))?;
        tokenizer.with_padding(None);tokenizer.with_truncation(Some(tokenizers::TruncationParams{max_length:256,..Default::default()})).map_err(|e|anyhow!(e.to_string()))?;
        let session=ort::session::Session::builder()?.with_intra_threads(threads.max(1))?.commit_from_file(dir.join("onnx/model.onnx"))?;
        Ok(Self{tokenizer,session})
    }
}
#[cfg(feature="onnx")]
impl crate::PairScorer for MmarcoCrossEncoder {
    fn score_pair(&mut self,left:&str,right:&str)->anyhow::Result<f64>{
        use anyhow::{ensure,anyhow};use ort::value::Tensor;
        let e=self.tokenizer.encode((left,right),true).map_err(|e|anyhow!(e.to_string()))?;ensure!(e.len()>0,"empty cross encoding");
        let tensor=|v:&[u32]|Tensor::from_array(([1usize,e.len()],v.iter().map(|&x|x as i64).collect::<Vec<_>>()));
        let out=self.session.run(ort::inputs!["input_ids"=>tensor(e.get_ids())?,"attention_mask"=>tensor(e.get_attention_mask())?])?;
        let (_,data)=out["logits"].try_extract_tensor::<f32>()?;ensure!(data.len()==1&&data[0].is_finite(),"unexpected cross encoder logits");Ok(1./(1.+(-data[0] as f64).exp()))
    }
}

#[cfg(feature="onnx")]
mod conditional_onnx;
#[cfg(feature="onnx")]
pub use conditional_onnx::*;
