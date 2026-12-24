//! Pure-Rust `rustls 0.23` TLS configuration with explicit `ring` CryptoProvider,
//! `webpki-roots` + OS native trust store, optional test roots, and `stratum+ssl-insecure://` support.

use std::net::IpAddr;
use std::sync::{Arc, OnceLock};

use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::ring::default_provider;
use rustls::crypto::{verify_tls12_signature, verify_tls13_signature, WebPkiSupportedAlgorithms};
use rustls::{ClientConfig, DigitallySignedStruct, Error as RustlsError, RootCertStore, SignatureScheme};
use rustls_pki_types::{CertificateDer, ServerName, UnixTime};
use tokio_rustls::TlsConnector;

use super::NetError;

/// Process-wide cached trust store combining bundled `webpki-roots` and OS native certificates,
/// loaded at most once so TLS handshakes never repeat synchronous certificate-store disk I/O.
static BASE_ROOT_STORE: OnceLock<Arc<RootCertStore>> = OnceLock::new();

/// Process-wide cached default verified [`TlsConnector`] (when no `extra_root_certs` are added).
static DEFAULT_VERIFIED_CONNECTOR: OnceLock<TlsConnector> = OnceLock::new();

fn base_root_store() -> &'static Arc<RootCertStore> {
    BASE_ROOT_STORE.get_or_init(|| {
        let mut roots = RootCertStore::empty();
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());

        let native = rustls_native_certs::load_native_certs();
        for cert in native.certs {
            let _ = roots.add(cert);
        }
        Arc::new(roots)
    })
}

/// Options controlling TLS certificate verification for a connection.
#[derive(Debug, Clone)]
pub struct TlsOptions {
    /// `true` for `stratum+ssl://`, `stratum+tls://`, and DoH; `false` for `stratum+ssl-insecure://`.
    pub verify: bool,
    /// Additional trusted root certificates (e.g., loopback IP-SAN `rcgen` certs in offline tests).
    pub extra_root_certs: Vec<CertificateDer<'static>>,
}

impl Default for TlsOptions {
    fn default() -> Self {
        Self {
            verify: true,
            extra_root_certs: Vec::new(),
        }
    }
}

/// Builds a [`TlsConnector`] using the explicit `ring` CryptoProvider (never panics on missing
/// process-global provider) and process-wide cached native root certificates.
pub fn build_tls_connector(opts: &TlsOptions) -> Result<TlsConnector, NetError> {
    if opts.verify && opts.extra_root_certs.is_empty() {
        if let Some(cached) = DEFAULT_VERIFIED_CONNECTOR.get() {
            return Ok(cached.clone());
        }
        let provider = Arc::new(default_provider());
        let config = ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|e| {
                NetError::TlsError(format!("failed to configure TLS protocol versions: {e}"))
            })?
            .with_root_certificates(Arc::clone(base_root_store()))
            .with_no_client_auth();
        let connector = TlsConnector::from(Arc::new(config));
        let _ = DEFAULT_VERIFIED_CONNECTOR.set(connector.clone());
        return Ok(connector);
    }

    let provider = Arc::new(default_provider());
    let builder = ClientConfig::builder_with_provider(Arc::clone(&provider))
        .with_safe_default_protocol_versions()
        .map_err(|e| NetError::TlsError(format!("failed to configure TLS protocol versions: {e}")))?;

    let config = if opts.verify {
        let mut roots = (**base_root_store()).clone();
        for cert in &opts.extra_root_certs {
            roots
                .add(cert.clone())
                .map_err(|e| NetError::TlsError(format!("invalid extra root certificate: {e}")))?;
        }

        builder.with_root_certificates(roots).with_no_client_auth()
    } else {
        builder
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(NoCertificateVerification {
                algs: provider.signature_verification_algorithms,
            }))
            .with_no_client_auth()
    };

    Ok(TlsConnector::from(Arc::new(config)))
}

/// Async variant of [`build_tls_connector`] that offloads the one-time cold OS certificate-store
/// load to `tokio::task::spawn_blocking` so Tokio worker threads never block on filesystem I/O.
pub async fn build_tls_connector_async(opts: &TlsOptions) -> Result<TlsConnector, NetError> {
    if opts.verify && BASE_ROOT_STORE.get().is_none() {
        tokio::task::spawn_blocking(|| {
            let _ = base_root_store();
        })
        .await
        .map_err(|e| NetError::TlsError(format!("TLS native root loader task failed: {e}")))?;
    }
    build_tls_connector(opts)
}

/// Converts a pool or DoH host string into a `rustls` [`ServerName`] supporting both
/// DNS SNI and IPv4/IPv6 IP-SAN verification.
pub fn server_name_for_host(host: &str) -> Result<ServerName<'static>, NetError> {
    if let Ok(ip) = host.parse::<IpAddr>() {
        Ok(ServerName::IpAddress(ip.into()))
    } else {
        ServerName::try_from(host.to_string())
            .map_err(|e| NetError::TlsError(format!("invalid TLS server name '{host}': {e}")))
    }
}

/// Danger verifier used exclusively for `stratum+ssl-insecure://`.
#[derive(Debug)]
struct NoCertificateVerification {
    algs: WebPkiSupportedAlgorithms,
}

impl ServerCertVerifier for NoCertificateVerification {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, RustlsError> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, RustlsError> {
        verify_tls12_signature(message, cert, dss, &self.algs)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, RustlsError> {
        verify_tls13_signature(message, cert, dss, &self.algs)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.algs.supported_schemes()
    }
}
