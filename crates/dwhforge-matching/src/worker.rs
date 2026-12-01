//! Process boundary for optional knowledge inference. No native model in the host process.
use crate::{Alias, ContextRequest, Example, KnowledgeProvider, MatchingContext};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{ffi::OsString, io::{Read, Write}, path::PathBuf, process::{Command, Stdio}, thread, time::{Duration, Instant}};

#[derive(Serialize, Deserialize)]
#[serde(tag="operation", rename_all="snake_case")]
pub enum KnowledgeRequest {
    Context { request: ContextRequest },
    Aliases { context: MatchingContext, training: Vec<Example> },
}

/// The executable must read one KnowledgeRequest from stdin and return one JSON value on stdout.
/// stderr is inherited for diagnostics. A failed or timed-out request never returns partial knowledge.
pub struct IsolatedKnowledgeProvider {
    executable: PathBuf,
    args: Vec<OsString>,
    timeout: Duration,
}
impl IsolatedKnowledgeProvider {
    pub fn new(executable: PathBuf, args: Vec<OsString>, timeout: Duration) -> Result<Self> {
        ensure!(!timeout.is_zero(), "worker timeout must be positive");
        Ok(Self { executable, args, timeout })
    }
    fn request<T:DeserializeOwned>(&self, request:KnowledgeRequest)->Result<T> {
        const LIMIT:u64=8*1024*1024;
        let bytes=serde_json::to_vec(&request)?;
        ensure!(bytes.len() as u64<=LIMIT,"knowledge request exceeds 8 MiB");
        let start=Instant::now();
        let mut child=Command::new(&self.executable).args(&self.args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::inherit()).spawn().context("start knowledge worker")?;
        let mut stdin=child.stdin.take().expect("piped stdin");
        let stdout=child.stdout.take().expect("piped stdout");
        let writer=thread::spawn(move||stdin.write_all(&bytes));
        let reader=thread::spawn(move||{let mut bytes=Vec::new();stdout.take(LIMIT+1).read_to_end(&mut bytes).map(|_|bytes)});
        let status=loop {
            match child.try_wait() {
                Ok(Some(status))=>break Ok(status),
                Ok(None) if start.elapsed()<self.timeout=>thread::sleep(Duration::from_millis(20)),
                Ok(None)=>{let _=child.kill();let _=child.wait();break Err(anyhow::anyhow!("knowledge worker timeout after {:?}",self.timeout));},
                Err(e)=>{let _=child.kill();let _=child.wait();break Err(e.into());}
            }
        };
        let written=writer.join().map_err(|_|anyhow::anyhow!("worker input thread panicked"))?;
        let output=reader.join().map_err(|_|anyhow::anyhow!("worker output thread panicked"))?;
        let status=status?;
        if !status.success(){bail!("knowledge worker failed: {status}");}
        written.context("write knowledge request")?;
        let output=output.context("read knowledge response")?;
        ensure!(output.len() as u64<=LIMIT,"knowledge response exceeds 8 MiB");
        serde_json::from_slice(&output).context("invalid knowledge worker response")
    }
}
impl KnowledgeProvider for IsolatedKnowledgeProvider {
    fn propose_context(&mut self,request:&ContextRequest)->Result<MatchingContext>{self.request(KnowledgeRequest::Context{request:request.clone()})}
    fn propose_aliases(&mut self,context:&MatchingContext,training:&[Example])->Result<Vec<Alias>>{self.request(KnowledgeRequest::Aliases{context:context.clone(),training:training.to_vec()})}
}

/// Entry point shared by standalone workers and hosts with a private worker subcommand.
pub fn serve_knowledge_request(provider:&mut dyn KnowledgeProvider, input:impl Read, output:impl Write)->Result<()> {
    let request:KnowledgeRequest=serde_json::from_reader(input.take(8*1024*1024+1))?;
    match request {
        KnowledgeRequest::Context{request}=>serde_json::to_writer(output,&crate::compile_context(provider,&request)?)?,
        KnowledgeRequest::Aliases{context,training}=>serde_json::to_writer(output,&provider.propose_aliases(&context,&training)?)?,
    }
    Ok(())
}
