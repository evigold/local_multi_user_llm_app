mod inference;

use anyhow ::Result;
use clap::Parser;
use std::time::Instant;

use crate::inference::{ModelCtx, Sampling};

#[derive(Parser, Debug)]
struct Args {
	/// Path to .gguf model file
	#[arg(long, default_value = "~/models/mistral-7b-v0.1.Q4_K_M.gguf")]
	model: String,

	/// Prompt text
	#[arg(long, default_value = "Hello!")]
	prompt: String,

	/// Number of tokens to generate
	#[arg(long, default_value_t = 64)]
	n_predict: usize,

	/// Print timing info
	#[arg(long, default_value_t = false)]
	measure: bool,

	/// Optional RNG seed (for reproducibility)
	#[arg(long)]
	seed: Option<u64>,

	// Sampling params
	#[arg(long, default_value_t = 0.7)]
	temperature: f32,
	#[arg(long, default_value_t = 40)]
	top_k: u32,
	#[arg(long, default_value_t = 0.95)]
	top_p: f32,

	/// Threads (default to all CPUs)
	#[arg(long)]
	n_threads: Option<usize>,

	/// Context size (tokens)
	#[arg(long, default_value_t = 4096)]
	n_ctx: usize,
}

fn main() -> Result<()> {
	let args = Args::parse();
	
	let n_threads = args.n_threads.unwrap_or_else(num_cpus::get);

	let t0 = Instant::now();
	let mut ctx = ModelCtx::load(&args.model, args.n_ctx, n_threads, args.seed)?;
	let t_loaded = Instant::now();

	println!("Running with {} threads", n_threads);

	let samp = Sampling {
		temperature: args.temperature,
		top_k: args.top_k,
		top_p: args.top_p,
		n_predict: args.n_predict,
	};
	
	let (out1, _t1) = ctx.generate(&args.prompt, &samp, args.seed)?;
	println!("{out1}");

	let t_done1 = Instant::now();

	let (out2, _t2) = ctx.generate("Say one fun Rust Fact.", &samp, args.seed)?;
	println!("\n---\n{out2}");
	
	let t_done2 = Instant::now();

	if args.measure {
		println!("\n=== timing ===");
		println!("load/init:	{:.2?}", t_loaded - t0);
		println!("gen1:		{:.2?}", t_done1 - t_loaded);
		println!("warm gen2:	{:.2?}", t_done2 - t_done1);
		println!("total:	{:.1?}", t_done2 - t0);
		
        	println!("gen1 (reported by app):  {} ms (total {})", _t1.gen_ms, _t1.total_ms);
	        println!("gen2 (reported by app):  {} ms (total {})", _t2.gen_ms, _t2.total_ms);
	}
	Ok(())
}
