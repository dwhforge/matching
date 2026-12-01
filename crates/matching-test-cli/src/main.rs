mod assisted_bench;
mod composite_bench;
mod conditional_bench;
mod commands;
mod experiment;
mod research_bench;
use anyhow::{bail,Context,Result};use dwhforge_matching::*;use serde::de::DeserializeOwned;use std::{fs,path::Path};
fn read<T:DeserializeOwned>(p:&str)->Result<T>{Ok(serde_json::from_slice(&fs::read(p).with_context(||format!("read {p}"))?)?)}
fn print<T:serde::Serialize>(value:&T)->Result<()>{println!("{}",serde_json::to_string_pretty(value)?);Ok(())}
fn main()->Result<()>{let a:Vec<String>=std::env::args().skip(1).collect();match a.first().map(String::as_str){
Some("compile-assisted") if a.len()==4=>{let req:CompileRequest=read(&a[1])?;let proposal:ContextProposalV10=read(&a[2])?;print(&AssistedPlan::compile(req,proposal,a[3].clone())?)},
Some("assisted") if a.len()==3=>assisted_bench::run(&a[1],&a[2]),
Some("conditional") if a.len()==4=>conditional_bench::run(&a[1],&a[2],&a[3]),
Some("composite") if a.len()==4=>composite_bench::run(&a[1],&a[2],&a[3]),
Some("research-scale") if a.len()==3=>research_bench::scale(a[1].parse()?,a[2].parse()?),
Some("research") if a.len()==4=>research_bench::run(&a[1],&a[2],&a[3]),
Some("compile-intent") if a.len()==4=>{let req:MatchingIntent=read(&a[1])?;let proposal:IntentProposal=read(&a[2])?;print(&IntentPlan::compile(req,proposal,a[3].clone())?)},
Some("benchmark-intent") if a.len()==3=>experiment::benchmark_intent(&a[1],&a[2]),
Some("activate-intent") if a.len()==4=>{let plan:IntentPlan=read(&a[1])?;let approved:IntentPlan=read(&a[2])?;anyhow::ensure!(!Path::new(&a[3]).exists(),"state already exists");commands::save(&a[3],&plan.activate(&approved)?)},
Some("compile-proposal") if a.len()==4=>{let req:ContextRequest=read(&a[1])?;let proposal:ContextProposal=read(&a[2])?;print(&CompiledPlan::compile(&req,proposal,a[3].clone())?)},
Some("activate-plan") if a.len()==4=>{let plan:CompiledPlan=read(&a[1])?;let approved:MatchingContext=read(&a[2])?;anyhow::ensure!(!Path::new(&a[3]).exists(),"state already exists");commands::save(&a[3],&plan.activate(&approved)?)},
Some("benchmark-plan") if a.len()==3=>experiment::benchmark_plan(&a[1],&a[2]),
Some("experiment") if a.len()==3=>experiment::run(&a[1],&a[2]),
Some("reference-plan") if a.len()==3=>experiment::reference_with_plan(&a[2],Some(&a[1])),
Some("reference") if a.len()==2=>experiment::reference(&a[1]),
Some("scale") if a.len()==3=>experiment::scale(a[1].parse()?,a[2].parse()?),
Some("suite") if a.len()==2=>commands::suite(&a[1]),
Some("learn") if a.len()==6=>commands::learn(&a),
Some("check") if a.len()==3=>commands::check(&a),
Some("projection-check") if a.len()==3=>commands::projection_check(&a),
Some("search") if a.len()==5=>commands::search(&a),
Some("rollback") if a.len()==2=>{let mut s:MappingState=read(&a[1])?;s.rollback()?;commands::save(&a[1],&s)},
#[cfg(feature="llm")] Some("compile-context") if a.len()==3=>commands::context(&a),
#[cfg(feature="llm")] Some("llm-worker") if a.len()==2=>commands::llm_worker(&a[1]),
_=>bail!("compile-intent INTENT PROPOSAL COMPILER | activate-intent PLAN APPROVED_PLAN STATE | benchmark-intent PLAN HOLDOUT | experiment MANIFEST OUT_DIR | reference CORPUS | scale SIZE QUERIES | suite CASES | learn CONTEXT STATE FEEDBACK VALIDATION CONFIG | check STATE CHECKS | projection-check STATE CHECKS | search STATE LEFT RIGHT K | rollback STATE | compile-context REQUEST GGUF"),}}
