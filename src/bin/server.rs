use std::net::SocketAddr;

use anyhow::Result;
use axum::{
    routing::{get, post},
    Json, Router,
};
use clap::Parser;
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;
use tracing::info;
use tracing_subscriber::{prelude::*, EnvFilter};

use tower_http::{
    cors::{Any, CorsLayer},
    compression::CompressionLayer,
    trace::TraceLayer,
};

use axum_prometheus::PrometheusMetricLayer;
use utoipa::{OpenApi, ToSchema};
use utoipa_swagger_ui::SwaggerUi;

/// Command-line arguments
#[derive(Parser, Debug)]
#[command(name = "llm-server", version, about = "LLM API server")]
struct Args {
    /// Bind address, e.g. 127.0.0.1:3000 or 0.0.0.0:8080
    #[arg(long, default_value = "127.0.0.1:3000")]
    bind: String,

    /// Optional log directives (overrides RUST_LOG), e.g. "info" or "debug,axum=trace"
    #[arg(long)]
    log: Option<String>,
}

#[derive(Debug, Deserialize, ToSchema)]
struct InferRequest {
    /// The input text to generate from
    prompt: String,
    /// Optional sampling parameters
    #[serde(default)]
    sampling: Option<Sampling>,
}

#[derive(Debug, Serialize, ToSchema)]
struct InferResponse {
    /// The generated output text
    output: String,
}

#[derive(Debug, Clone, Deserialize, Serialize, ToSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Sampling {
    Greedy,
    TopK { k: u32 },
    TopP { p: f32 },
}

#[tokio::main]
async fn main() -> Result<()> {
    // Init logging
    let args = Args::parse();
    let filter = if let Some(d) = args.log {
        EnvFilter::new(d)
    } else {
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"))
    };
    tracing_subscriber::registry()
        .with(tracing_subscriber::fmt::layer().with_target(false))
        .with(filter)
        .init();

    // Prometheus metrics layer + handle (type elided; we capture the handle in a closure)
    let (prom_layer, prom_handle) = PrometheusMetricLayer::pair();

    // REPLACE your current Router build with this minimal one
    let app = Router::new()
    .route("/healthz", get(|| async { "ok" }))
    .route("/v1/infer", post(infer));
    // Base router with routes
    // let app = Router::new()
    //     .route("/healthz", get(|| async { "ok" }))
    //     .route("/readyz", get(|| async { "ready" }))
    //     .route(
    //         "/metrics",
    //         get({
    //             let prom_handle = prom_handle.clone();
    //             || async move { prom_handle.render() }
    //         }),
    //     )
    //     .route("/v1/infer", post(infer));

    // OpenAPI + Swagger UI
    let openapi = ApiDoc::openapi();
    // let app = app.merge(
    //     SwaggerUi::new("/docs") // UI at /docs
    //         .url("/api-docs/openapi.json", openapi), // spec at /api-docs/openapi.json
    // );

    // // Layers (order: metrics/trace early; then CORS/compression)
    // let app = app
    //     .layer(prom_layer)
    //     .layer(TraceLayer::new_for_http())
    //     .layer(CorsLayer::new().allow_origin(Any).allow_methods(Any).allow_headers(Any))
    //     .layer(CompressionLayer::new());

    // Bind + serve
    let addr: SocketAddr = args.bind.parse()?;
    let listener = TcpListener::bind(addr).await?;
    info!(%addr, "listening");

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

#[utoipa::path(
    post,
    path = "/v1/infer",
    request_body = InferRequest,
    responses(
        (status = 200, description = "OK", body = InferResponse),
        (status = 400, description = "Bad Request", body = String),
        (status = 500, description = "Internal Server Error", body = String),
    )
)]
async fn infer(
    Json(req): Json<InferRequest>,
) -> Result<Json<InferResponse>, axum::http::StatusCode> {
    if req.prompt.trim().is_empty() {
        return Err(axum::http::StatusCode::BAD_REQUEST);
    }
    // read sampling to avoid dead-code warnings and show how you'd use it
    let _sampling = req.sampling.unwrap_or(Sampling::Greedy);

    Ok(Json(InferResponse {
        output: format!("(stubbed) {}", req.prompt),
    }))
}

#[derive(OpenApi)]
#[openapi(
    paths(infer),
    components(schemas(InferRequest, InferResponse, Sampling)),
    tags((name = "llm", description = "LLM inference API"))
)]
struct ApiDoc;

#[cfg(not(unix))]
async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    info!("received Ctrl-C, shutting down");
}

#[cfg(unix)]
async fn shutdown_signal() {
    use tokio::signal::unix::{signal, SignalKind};
    let mut term = signal(SignalKind::terminate()).expect("install SIGTERM handler");
    tokio::select! {
        _ = tokio::signal::ctrl_c() => { info!("received Ctrl-C, shutting down"); }
        _ = term.recv() => { info!("received SIGTERM, shutting down"); }
    }
}
