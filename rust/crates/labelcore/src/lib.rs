//! Pipeline core. Stages are checked against oracle outputs recorded from the reference app (rea/evidence).
pub mod detect;
pub mod export;
pub mod pipeline;
pub mod preprocess;
pub mod segment;
pub mod text;

use anyhow::Result;
use ort::{
    environment::Environment,
    session::{builder::SessionBuilder, Session},
};

/// Session builder honouring `LABEL_EP=cuda` (GPU) or the default CPU provider.
pub fn session_builder(env: &Environment) -> Result<SessionBuilder> {
    let b = Session::builder(env)?;
    if std::env::var("LABEL_EP").map(|v| v.eq_ignore_ascii_case("cuda")).unwrap_or(false) {
        return b.with_execution_providers([ort::ep::CUDA::default().build()]).map_err(|e| anyhow::anyhow!("{e}"));
    }
    Ok(b)
}
