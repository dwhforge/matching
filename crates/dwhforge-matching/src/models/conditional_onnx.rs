//! Qwen raw pooled embedding and binary reranker. No generation loop, no Python runtime.
use anyhow::{anyhow,ensure,Result};
use std::path::Path;
use ort::{session::Session,value::Tensor};
use tokenizers::Tokenizer;

struct Graph {tokenizer:Tokenizer,session:Session,position_ids:bool,forwards:u64,max_tokens:usize}
impl Graph {
    fn open(dir:&Path,threads:usize,max_tokens:usize)->Result<Self>{
        let mut tokenizer=Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e|anyhow!(e.to_string()))?;
        tokenizer.with_padding(None);tokenizer.with_truncation(None).map_err(|e|anyhow!(e.to_string()))?;
        let session=Session::builder()?.with_intra_threads(threads.max(1))?.commit_from_file(dir.join("model.onnx"))?;
        let names=session.inputs().iter().map(|x|x.name()).collect::<Vec<_>>();
        ensure!(names.contains(&"input_ids")&&names.contains(&"attention_mask")&&names.iter().all(|x|matches!(*x,"input_ids"|"attention_mask"|"position_ids")),"unsupported ONNX input signature: {:?}",names);
        let position_ids=names.contains(&"position_ids");
        Ok(Self{tokenizer,session,position_ids,forwards:0,max_tokens})
    }
    fn run(&mut self,prompt:&str,special:bool,output:&str,kind:OutputKind)->Result<Vec<f32>>{
        let e=self.tokenizer.encode(prompt,special).map_err(|e|anyhow!(e.to_string()))?;
        let n=e.len();ensure!(n>0&&n<=self.max_tokens,"token count {n} exceeds configured budget {} (no silent truncation)",self.max_tokens);
        let tensor=|v:&[u32]|Tensor::from_array(([1usize,n],v.iter().map(|&x|x as i64).collect::<Vec<_>>()));
        let ids=tensor(e.get_ids())?;let mask=tensor(e.get_attention_mask())?;
        self.forwards+=1;
        let out=if self.position_ids{let pos=Tensor::from_array(([1usize,n],(0..n as i64).collect::<Vec<_>>()))?;self.session.run(ort::inputs!["input_ids"=>ids,"attention_mask"=>mask,"position_ids"=>pos])?}else{self.session.run(ort::inputs!["input_ids"=>ids,"attention_mask"=>mask])?};
        let value=out.get(output).ok_or_else(||anyhow!("ONNX output {output} not found"))?;
        let converted;
        let (shape,data)=match value.try_extract_tensor::<f32>() {Ok((s,d))=>(s,d),Err(_) => {let (s,d)=value.try_extract_tensor::<half::f16>()?;converted=d.iter().map(|x|x.to_f32()).collect::<Vec<_>>();(s,converted.as_slice())}};
        let result=match kind{
            OutputKind::Hidden=>{ensure!(shape.len()==3&&shape[0]==1&&shape[1]==n as i64&&shape[2]==1024,"unexpected raw hidden shape {:?}",shape);data[(n-1)*1024..n*1024].to_vec()},
            OutputKind::YesNo(yes,no)=>{ensure!(shape.len()==3&&shape[0]==1&&shape[1]>=1&&shape[2]>yes.max(no) as i64,"unexpected logits shape {:?}",shape);let width=shape[2] as usize;let offset=(shape[1] as usize-1)*width;vec![data[offset+yes],data[offset+no]]}
        };
        ensure!(result.iter().all(|v|v.is_finite()),"nonfinite ONNX output");Ok(result)
    }
}
enum OutputKind {Hidden,YesNo(usize,usize)}
pub struct QwenRawEmbedding(Graph);
impl QwenRawEmbedding {pub fn open(dir:&Path,threads:usize)->Result<Self>{Ok(Self(Graph::open(dir,threads,512)?))}}
impl crate::Embedder for QwenRawEmbedding {
    fn native_inference_calls(&self)->Option<u64>{Some(self.0.forwards)}
    fn encode(&mut self,texts:&[String])->Result<Vec<Vec<f32>>>{texts.iter().map(|s|self.0.run(s,true,"last_hidden_state",OutputKind::Hidden)).collect()}
}
pub struct QwenConditionalReranker {graph:Graph,yes:usize,no:usize}
impl QwenConditionalReranker {
    pub fn open(dir:&Path,threads:usize)->Result<Self>{let graph=Graph::open(dir,threads,512)?;let token=|s:&str|->Result<usize>{let e=graph.tokenizer.encode(s,false).map_err(|e|anyhow!(e.to_string()))?;ensure!(e.len()==1,"expected one token for {s}");Ok(e.get_ids()[0] as usize)};let yes=token("yes")?;let no=token("no")?;ensure!(yes!=no,"binary tokens equal");Ok(Self{graph,yes,no})}
    pub fn native_inference_calls(&self)->u64{self.graph.forwards}
    pub fn score(&mut self,left:&str,right:&str,condition:&str)->Result<f64>{
        self.score_with_direction(left,right,condition,false)
    }
    pub fn score_directed(&mut self,left:&str,right:&str,condition:&str)->Result<f64>{
        self.score_with_direction(left,right,condition,true)
    }
    fn score_with_direction(&mut self,left:&str,right:&str,condition:&str,directed:bool)->Result<f64>{
        ensure!([left,right,condition].iter().all(|s|!s.trim().is_empty()&&!s.contains("<|")&&!s.contains("<think>")&&!s.contains("</think>")),"empty input or reserved chat marker");
        let instruction=if directed {format!("Judge whether the directed relation from Query to Document holds: {condition}. Answer no if the relation does not hold or there is insufficient evidence.")} else {format!("Judge whether Query and Document denote the same value under this condition only: {condition}. Answer no if the required value differs or evidence is insufficient.")};
        let prompt=format!("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n<Instruct>: {instruction}\n<Query>: {left}\n<Document>: {right}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        let logits=self.graph.run(&prompt,false,"logits",OutputKind::YesNo(self.yes,self.no))?;
        Ok(1./(1.+(logits[1] as f64-logits[0] as f64).exp()))
    }
}
