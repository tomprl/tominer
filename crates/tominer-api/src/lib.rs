//! Axum HTTP telemetry and control-plane server for `tominer`.

pub mod auth;
pub mod ratelimit;
pub mod router;
pub mod routes;
pub mod state;

use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::ConnectInfo;
use axum::Extension;
use hyper::server::conn::http1;
use hyper_util::rt::{TokioIo, TokioTimer};
use hyper_util::service::TowerToHyperService;
use thiserror::Error;
use tokio::net::TcpListener;
use tokio::sync::{watch, Semaphore};
use tokio::task::JoinSet;

pub use router::{
    build_router, API_REQUEST_TIMEOUT, MAX_API_BODY_BYTES, MAX_PROTECTED_IN_FLIGHT_REQUESTS,
    PUBLIC_REQUEST_TIMEOUT,
};
pub use state::{
    ApiState, ConfigValidatorCallback, ControlBridge, ControlError, ControlStateResponse,
    DefaultControlBridge, GpuOcStatus, GpuPauseStatus, OcApplyCallback, OcApplyResponse,
    OcFanSetting, OcMutationPayload, OcResetCallback, OcStateResponse, PoolSwitchAction,
    PoolSwitchRequest, PoolSwitchResponse, OC_COOLDOWN_SECS, PAUSE_COOLDOWN_SECS,
    POOL_SWITCH_COOLDOWN_SECS,
};

/// Hard cap on simultaneously accepted TCP connections to prevent descriptor exhaustion.
pub const MAX_API_CONNECTIONS: usize = 64;

/// Maximum time allowed to read HTTP request headers before closing a slowloris connection.
pub const API_HEADER_READ_TIMEOUT: Duration = Duration::from_secs(5);

/// Maximum lifetime of a single HTTP/1.1 connection (including idle keep-alive).
pub const API_CONNECTION_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum time spent draining in-flight HTTP connections after shutdown is signaled.
const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

/// Errors returned by the HTTP API server listener.
#[derive(Debug, Error)]
pub enum ApiError {
    #[error("failed to bind API listener on {addr}: {source}")]
    Bind {
        addr: SocketAddr,
        #[source]
        source: std::io::Error,
    },
    #[error("API server exited with I/O error: {0}")]
    Serve(#[from] std::io::Error),
}

/// Binds `bind_addr` and serves the Axum API until `shutdown` resolves.
pub async fn serve<F>(
    bind_addr: SocketAddr,
    state: Arc<ApiState>,
    shutdown: F,
) -> Result<(), ApiError>
where
    F: Future<Output = ()> + Send + 'static,
{
    let listener = TcpListener::bind(bind_addr)
        .await
        .map_err(|source| ApiError::Bind {
            addr: bind_addr,
            source,
        })?;
    serve_listener(listener, state, shutdown).await
}

/// Serves the Axum API on a pre-bound [`TcpListener`] until `shutdown` resolves,
/// enforcing bounded concurrent connections, header-read timeouts, and per-connection lifetimes.
pub async fn serve_listener<F>(
    listener: TcpListener,
    state: Arc<ApiState>,
    shutdown: F,
) -> Result<(), ApiError>
where
    F: Future<Output = ()> + Send + 'static,
{
    let local_addr = listener.local_addr()?;
    if !local_addr.ip().is_loopback() {
        if state.api_key.as_deref().is_none_or(str::is_empty) {
            tracing::warn!(
                addr = %local_addr,
                "HTTP API bound to non-loopback address without --api-key; telemetry endpoints are unauthenticated on the network"
            );
        }
        if state.api_control.is_any_enabled() {
            tracing::warn!(
                addr = %local_addr,
                control = ?state.api_control.to_vec(),
                "HTTP API --api-control is enabled on a non-loopback cleartext HTTP listener; bind to 127.0.0.1 or front with TLS/VPN"
            );
        }
    }
    tracing::info!(addr = %local_addr, "HTTP telemetry & control API listening");

    let app = build_router(state);
    let conn_sem = Arc::new(Semaphore::new(MAX_API_CONNECTIONS));
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let mut tasks = JoinSet::new();
    tokio::pin!(shutdown);

    loop {
        while tasks.try_join_next().is_some() {}

        let (stream, peer_addr) = tokio::select! {
            _ = &mut shutdown => break,
            res = listener.accept() => match res {
                Ok(pair) => pair,
                Err(err) => {
                    tracing::warn!(error = %err, "HTTP API accept error");
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    continue;
                }
            },
        };

        let Ok(permit) = Arc::clone(&conn_sem).try_acquire_owned() else {
            tracing::debug!(peer = %peer_addr, limit = MAX_API_CONNECTIONS, "HTTP API connection limit reached; dropping connection");
            drop(stream);
            continue;
        };

        let svc = TowerToHyperService::new(app.clone().layer(Extension(ConnectInfo(peer_addr))));
        let mut conn_shutdown_rx = shutdown_rx.clone();

        tasks.spawn(async move {
            let _permit = permit;
            let io = TokioIo::new(stream);
            let builder = {
                let mut b = http1::Builder::new();
                b.timer(TokioTimer::new())
                    .header_read_timeout(API_HEADER_READ_TIMEOUT)
                    .keep_alive(true);
                b
            };
            let conn = builder.serve_connection(io, svc);
            tokio::pin!(conn);

            let deadline = tokio::time::sleep(API_CONNECTION_TIMEOUT);
            tokio::pin!(deadline);

            let mut graceful_started = false;
            loop {
                tokio::select! {
                    res = &mut conn => {
                        if let Err(err) = res {
                            tracing::debug!(peer = %peer_addr, error = %err, "HTTP API connection closed with error");
                        }
                        break;
                    }
                    changed = conn_shutdown_rx.changed(), if !graceful_started => {
                        graceful_started = true;
                        let _ = changed;
                        conn.as_mut().graceful_shutdown();
                    }
                    _ = &mut deadline => {
                        tracing::debug!(peer = %peer_addr, "HTTP API connection lifetime timeout reached");
                        break;
                    }
                }
            }
        });
    }

    let _ = shutdown_tx.send(true);
    let drain = tokio::time::timeout(SHUTDOWN_DRAIN_TIMEOUT, async {
        while tasks.join_next().await.is_some() {}
    });
    if drain.await.is_err() {
        tasks.abort_all();
    }

    Ok(())
}
