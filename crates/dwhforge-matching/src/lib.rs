//! CPU-only contextual record matching. Shared by LCI, DWHQ and the test CLI.
mod context;
mod engine;
mod record;
mod state;
mod learning;
mod projection;
mod extraction;
mod retrieval;
pub mod models;
pub use context::*;
pub use engine::*;
pub use record::*;
pub use state::*;
pub use learning::*;
pub use projection::*;
pub use extraction::*;
pub use retrieval::*;
#[cfg(feature="llm")]
mod local_llm;
#[cfg(feature="llm")]
pub use local_llm::LocalLlm;

mod worker;
pub use worker::*;

mod decision;
pub use decision::*;

mod compiled;
pub use compiled::*;

mod intent;
pub use intent::*;

mod research;
pub use research::*;

mod conditional;
pub use conditional::*;

mod composite;
pub use composite::*;

mod assisted;
pub use assisted::*;

mod quantity;
pub use quantity::*;
