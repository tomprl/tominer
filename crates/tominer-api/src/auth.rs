//! Constant-time HTTP API authentication middleware (`X-API-Key` and `Authorization: Bearer`).

use std::net::IpAddr;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::middleware::Next;
use axum::response::Response;
use http::uri::Authority;
use http::{header, HeaderMap, HeaderValue, StatusCode};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

use crate::routes::json_error;
use crate::state::ApiState;

fn ct_eq_sha256(provided: &str, expected: &str) -> bool {
    let provided_digest = Sha256::digest(provided.as_bytes());
    let expected_digest = Sha256::digest(expected.as_bytes());
    bool::from(provided_digest.ct_eq(&expected_digest))
}

/// Verifies `X-API-Key` or `Authorization: Bearer <secret>` in constant time over fixed-length
/// SHA-256 digests so key length is never leaked via timing.
pub fn is_authorized(headers: &HeaderMap, expected_secret: &str) -> bool {
    if let Some(provided) = headers.get("x-api-key").and_then(|v| v.to_str().ok()) {
        if ct_eq_sha256(provided, expected_secret) {
            return true;
        }
    }

    if let Some(auth_val) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    {
        if auth_val.len() >= 7 && auth_val[..7].eq_ignore_ascii_case("bearer ") {
            let token = &auth_val[7..];
            if ct_eq_sha256(token, expected_secret) {
                return true;
            }
        }
    }

    false
}

/// Axum middleware enforcing constant-time API key authentication on protected routes.
///
/// When `api_key` is unset (`None` or empty), requests pass through unauthenticated.
/// Public health routes (`/health`, `/readyz`) must be mounted outside this layer.
pub async fn require_api_key(
    State(state): State<Arc<ApiState>>,
    req: Request,
    next: Next,
) -> Response {
    if let Some(ref secret) = state.api_key {
        if !secret.is_empty() && !is_authorized(req.headers(), secret) {
            tracing::debug!(
                path = %req.uri().path(),
                "rejected unauthorized API request"
            );
            return unauthorized_response();
        }
    }

    next.run(req).await
}

fn is_trusted_host(host: &HeaderValue) -> bool {
    let Ok(authority) = Authority::try_from(host.as_bytes()) else {
        return false;
    };
    let name = authority.host();
    name.eq_ignore_ascii_case("localhost")
        || name.trim_matches(['[', ']']).parse::<IpAddr>().is_ok()
}

/// Rejects requests whose `Host` is a DNS name other than `localhost`, so a web page cannot use
/// DNS rebinding to read this API through the user's browser. Browsers always send `Host`.
pub async fn require_trusted_host(req: Request, next: Next) -> Response {
    if req.headers().get(header::HOST).is_some_and(|h| !is_trusted_host(h)) {
        return json_error(
            StatusCode::FORBIDDEN,
            "use an IP address or localhost to reach this API",
        );
    }
    next.run(req).await
}

fn unauthorized_response() -> Response {
    Response::builder()
        .status(StatusCode::UNAUTHORIZED)
        .header(header::WWW_AUTHENTICATE, "Bearer")
        .header(header::CONTENT_LENGTH, "0")
        .body(Body::empty())
        .expect("valid 401 unauthorized response")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_ip_and_localhost_hosts_are_trusted() {
        for ok in ["127.0.0.1:4068", "192.168.1.5", "[::1]:4068", "localhost", "LOCALHOST:4068"] {
            assert!(is_trusted_host(&HeaderValue::from_static(ok)), "{ok}");
        }
        for bad in ["evil.example:4068", "localhost.evil.example", "127.0.0.1.evil.example", ""] {
            assert!(!is_trusted_host(&HeaderValue::from_static(bad)), "{bad}");
        }
    }

    #[test]
    fn constant_time_header_matching() {
        let mut h = HeaderMap::new();
        assert!(!is_authorized(&h, "topsecret"));

        h.insert("X-API-Key", "wrong".parse().unwrap());
        assert!(!is_authorized(&h, "topsecret"));

        h.insert("X-API-Key", "topsecret".parse().unwrap());
        assert!(is_authorized(&h, "topsecret"));

        h.remove("X-API-Key");
        h.insert(header::AUTHORIZATION, "Basic dG9wc2VjcmV0".parse().unwrap());
        assert!(!is_authorized(&h, "topsecret"));

        h.insert(header::AUTHORIZATION, "Bearer topsecret".parse().unwrap());
        assert!(is_authorized(&h, "topsecret"));
    }
}
