// src/inference.rs
//
// Backend: llama_cpp = "0.3.2"
// Works with GGUF models (incl. Phi-3.5). Uses the crate’s StandardSampler
// and streaming completion API.
//
// Cargo.toml (relevant):
// [dependencies]
// llama_cpp = "0.3.2"
// anyhow = "1"
// rand = "0.8"

use anyhow::{Context, Result};
use rand::{rngs::StdRng, SeedableRng};
use std::time::Instant;

use llama_cpp::{
    LlamaModel, LlamaParams, LlamaSession, SessionParams,
    standard_sampler::{StandardSampler, SamplerStage},
};

#[derive(Clone, Copy)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub n_predict: usize,
}

#[derive(Clone, Copy)]
pub struct Timing {
    pub gen_ms: u128,
    pub total_ms: u128,
}

pub struct ModelCtx {
    pub model: LlamaModel,
    pub session: LlamaSession,
    pub n_threads: usize,
}

impl ModelCtx {
    /// Load a GGUF model and create an inference session.
    /// `n_ctx` and `n_threads` are applied via `SessionParams` on 0.3.2.
    pub fn load(model_path: &str, n_ctx: usize, n_threads: usize, seed: Option<u64>) -> Result<Self> {
        // Model-level params (not where n_ctx/n_threads live in 0.3.2)
        let mut mp = LlamaParams::default();
        mp.use_mmap = true;   // faster loads on macOS; leave mp.use_mlock=false unless you know you want it

        let model = LlamaModel::load_from_file(model_path, mp)
            .with_context(|| format!("failed to load GGUF model at {}", model_path))?;

        // Session-level params (this is where context and threads are set)
        let mut sp = SessionParams::default();
        sp.n_ctx = n_ctx as u32;
        sp.n_threads = n_threads as u32;
        sp.seed = seed.unwrap_or(42) as u32;

        let session = model.create_session(sp).context("failed to create llama session")?;

        Ok(Self { model, session, n_threads })
    }

    /// Generate text for a prompt using StandardSampler with Temperature / TopK / TopP.
    /// Returns the full generated string and simple timing info.
    pub fn generate(&mut self, prompt: &str, samp: &Sampling, seed: Option<u64>) -> Result<(String, Timing)> {
        let t0 = Instant::now();

        // 1) Feed the prompt tokens into the context
        self.session
            .advance_context(prompt)
            .context("advance_context failed")?;

        // 2) Build a sampler chain to reflect temperature / top-k / top-p
        let mut stages = Vec::new();
        stages.push(SamplerStage::Temperature(samp.temperature));
        if samp.top_k > 0 {
            stages.push(SamplerStage::TopK(samp.top_k as i32));
        }
        if samp.top_p > 0.0 {
            stages.push(SamplerStage::TopP(samp.top_p));
        }
        // You can add more stages here (RepetitionPenalty, Typical, TailFree, etc.)
        let sampler = StandardSampler::new_softmax(stages, /*min_keep=*/ 1);

        // 3) Start a completion handle (usize for max tokens on 0.3.2)
        let max_new_tokens = samp.n_predict;
        let handle = self
            .session
            .start_completing_with(sampler, max_new_tokens)
            .context("start_completing_with failed")?;

        // 4) Stream decoded token strings and collect
        // (Optional) deterministic RNG at the app layer; the crate samples internally.
        let _rng = StdRng::seed_from_u64(seed.unwrap_or(42));

        let mut token_stream = handle.into_strings();
        let mut decoded = 0usize;
        let mut output = String::new();

        while let Some(piece) = token_stream.next() {
            output.push_str(&piece);
            decoded += 1;
            if decoded >= max_new_tokens {
                break;
            }
        }

        let t1 = Instant::now();
        Ok((
            output,
            Timing {
                gen_ms: (t1 - t0).as_millis(),
                total_ms: (t1 - t0).as_millis(),
            },
        ))
    }
}

