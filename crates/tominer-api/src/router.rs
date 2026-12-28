//! Axum router assembly separating public health probes from authenticated endpoints.

use std::sync::Arc;
use std::time::Duration;

use axum::extract::{DefaultBodyLimit, Request};
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::routing::{delete, get, post};
use axum::Router;
use http::StatusCode;
use tokio::sync::Semaphore;

use crate::auth;
use crate::routes::{self, json_error};
use crate::state::ApiState;

/// Hard cap on inbound HTTP API request body size (`64 KiB`).
pub const MAX_API_BODY_BYTES: usize = 64 * 1024;

/// Maximum concurrent in-flight requests on authenticated/control routes.
/// Keeping this bounded and separate from `/health` & `/readyz` ensures request floods
/// cannot starve liveness/readiness probes.
pub const MAX_PROTECTED_IN_FLIGHT_REQUESTS: usize = 32;

/// Per-request execution/body-read timeout for authenticated/control routes.
pub const API_REQUEST_TIMEOUT: Duration = Duration::from_secs(15);

/// Per-request timeout for public `/health` and `/readyz` probes.
pub const PUBLIC_REQUEST_TIMEOUT: Duration = Duration::from_secs(5);

async fn request_timeout(timeout: Duration, req: Request, next: Next) -> Response {
    match tokio::time::timeout(timeout, next.run(req)).await {
        Ok(resp) => resp,
        Err(_) => json_error(StatusCode::REQUEST_TIMEOUT, "request timed out"),
    }
}

async fn concurrency_limit(sem: Arc<Semaphore>, req: Request, next: Next) -> Response {
    let Ok(_permit) = sem.try_acquire_owned() else {
        return json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "too many concurrent API requests",
        );
    };
    next.run(req).await
}

/// Constructs the complete [`Router`] for `tominer-api`.
///
/// `/health` and `/readyz` are mounted outside the API-key middleware and protected concurrency
/// cap so probes remain public and responsive under load. All telemetry, configuration, and control
/// routes pass through [`auth::require_api_key`], a bounded concurrency limit, and a request timeout.
pub fn build_router(state: Arc<ApiState>) -> Router {
    let public_routes = Router::new()
        .route("/health", get(routes::health::health))
        .route("/readyz", get(routes::health::readyz))
        .layer(middleware::from_fn(|req, next| {
            request_timeout(PUBLIC_REQUEST_TIMEOUT, req, next)
        }));

    let protected_sem = Arc::new(Semaphore::new(MAX_PROTECTED_IN_FLIGHT_REQUESTS));
    let protected_routes = Router::new()
        .route("/summary", get(routes::summary::summary))
        .route("/metrics", get(routes::metrics::metrics))
        .route("/stats", get(routes::stats::stats_html))
        .route(
            "/config",
            get(routes::config::get_config).put(routes::config::put_config),
        )
        .route(
            "/config/overlay",
            delete(routes::config::delete_config_overlay),
        )
        .route("/control/state", get(routes::control::control_state))
        .route("/control/pause", post(routes::control::pause_gpus))
        .route("/control/resume", post(routes::control::resume_gpus))
        .route("/control/pool", post(routes::control::switch_pool))
        .route(
            "/control/oc",
            get(routes::oc::get_all_oc)
                .put(routes::oc::put_all_oc)
                .patch(routes::oc::patch_all_oc)
                .delete(routes::oc::delete_all_oc),
        )
        .route(
            "/control/oc/{gpu}",
            get(routes::oc::get_gpu_oc)
                .put(routes::oc::put_gpu_oc)
                .patch(routes::oc::patch_gpu_oc)
                .delete(routes::oc::delete_gpu_oc),
        )
        .layer(middleware::from_fn_with_state(
            state.clone(),
            auth::require_api_key,
        ))
        .layer(middleware::from_fn(|req, next| {
            request_timeout(API_REQUEST_TIMEOUT, req, next)
        }))
        .layer(middleware::from_fn(move |req, next| {
            concurrency_limit(Arc::clone(&protected_sem), req, next)
        }));

    public_routes
        .merge(protected_routes)
        .layer(DefaultBodyLimit::max(MAX_API_BODY_BYTES))
        .layer(middleware::from_fn(auth::require_trusted_host))
        .with_state(state)
}
