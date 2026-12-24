//! Cross-platform `PRLI` IPC transport between supervisor/broker and worker processes.
//!
//! - On Unix (`#[cfg(unix)]`): inherits an anonymous `AF_UNIX` `SOCK_STREAM` `socketpair` FD.
//! - On Windows (`#[cfg(windows)]`): binds an authenticated localhost TCP listener (`127.0.0.1:0`)
//!   with a 256-bit random hex token passed via `TOMINER_INTERNAL_IPC_ADDR` and
//!   `TOMINER_INTERNAL_IPC_TOKEN`, verified in constant time during the initial handshake.

use std::io;

/// Environment variable carrying the supervisor loopback IPC address (`127.0.0.1:<port>`).
#[cfg(any(windows, test))]
pub const ENV_INTERNAL_IPC_ADDR: &str = "TOMINER_INTERNAL_IPC_ADDR";

/// Environment variable carrying the 256-bit (64 hex chars) per-worker IPC auth token.
#[cfg(any(windows, test))]
pub const ENV_INTERNAL_IPC_TOKEN: &str = "TOMINER_INTERNAL_IPC_TOKEN";

/// 256-bit token length in raw bytes (`32 B` = `64` lowercase hex characters).
#[cfg(any(windows, test))]
pub const IPC_TOKEN_BYTES: usize = 32;

#[cfg(any(windows, test))]
const AUTH_MAGIC: &[u8; 4] = b"PRLA";
#[cfg(any(windows, test))]
const AUTH_HEX_LEN: usize = IPC_TOKEN_BYTES * 2;
#[cfg(any(windows, test))]
const AUTH_ACK_OK: u8 = 0x01;
#[cfg(any(windows, test))]
const AUTH_ACK_ERR: u8 = 0x00;
/// Maximum concurrent unauthenticated loopback peers allowed during worker IPC handshake.
#[cfg(any(windows, test))]
const MAX_CONCURRENT_AUTH_PEERS: usize = 16;
/// Maximum per-peer read/write I/O timeout during worker IPC authentication handshake.
#[cfg(any(windows, test))]
const PEER_AUTH_IO_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(2);
/// Bounded timeout for best-effort rejection ack writes to unauthorized peers.
#[cfg(any(windows, test))]
const REJECT_ACK_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(250);

/// Converts a standard Unix domain stream socket into non-blocking Tokio `UnixStream`.
#[cfg(unix)]
pub fn attach_unix_stream(
    stream: std::os::unix::net::UnixStream,
) -> io::Result<tokio::net::UnixStream> {
    stream.set_nonblocking(true)?;
    tokio::net::UnixStream::from_std(stream)
}

/// Creates a connected `AF_UNIX` `SOCK_STREAM` socketpair (`FD_CLOEXEC` set on both ends).
#[cfg(unix)]
#[allow(dead_code)]
pub fn create_unix_socketpair(
) -> io::Result<(std::os::unix::net::UnixStream, std::os::unix::net::UnixStream)> {
    std::os::unix::net::UnixStream::pair()
}

/// Authenticated localhost TCP listener for Windows `PRLI` worker IPC.
#[cfg(any(windows, test))]
pub struct LoopbackTokenListener {
    listener: std::net::TcpListener,
    addr: std::net::SocketAddr,
    token_hex: String,
}

/// Binds `127.0.0.1:0` with `SO_EXCLUSIVEADDRUSE` on Windows so no other local process can
/// steal or share the ephemeral loopback IPC port via `SO_REUSEADDR`.
#[cfg(windows)]
fn bind_exclusive_loopback_listener() -> io::Result<std::net::TcpListener> {
    use std::ffi::c_void;
    use std::os::windows::io::{FromRawSocket, RawSocket};

    const AF_INET: i32 = 2;
    const SOCK_STREAM: i32 = 1;
    const IPPROTO_TCP: i32 = 6;
    const SOL_SOCKET: i32 = 0xFFFF;
    const SO_EXCLUSIVEADDRUSE: i32 = !0x0004i32; // -5
    const INVALID_SOCKET: usize = usize::MAX;

    #[repr(C)]
    struct SockAddrIn {
        sin_family: u16,
        sin_port: u16,
        sin_addr: [u8; 4],
        sin_zero: [u8; 8],
    }
    const _: () = assert!(std::mem::size_of::<SockAddrIn>() == 16);

    #[link(name = "ws2_32")]
    extern "system" {
        fn socket(af: i32, sock_type: i32, protocol: i32) -> usize;
        fn setsockopt(
            s: usize,
            level: i32,
            optname: i32,
            optval: *const c_void,
            optlen: i32,
        ) -> i32;
        fn bind(s: usize, name: *const SockAddrIn, namelen: i32) -> i32;
        fn listen(s: usize, backlog: i32) -> i32;
        fn closesocket(s: usize) -> i32;
        fn WSAGetLastError() -> i32;
    }

    // Ensure std has initialized WinSock (`WSAStartup`) cleanly.
    let _wsa_init = std::net::UdpSocket::bind("127.0.0.1:0")?;

    // SAFETY: Standard WinSock2 TCP socket creation + `SO_EXCLUSIVEADDRUSE` + loopback bind/listen.
    // On any error prior to `TcpListener::from_raw_socket`, `sock` is closed via `closesocket`.
    unsafe {
        let sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if sock == INVALID_SOCKET {
            return Err(io::Error::from_raw_os_error(WSAGetLastError()));
        }

        let exclusive: i32 = 1;
        if setsockopt(
            sock,
            SOL_SOCKET,
            SO_EXCLUSIVEADDRUSE,
            (&exclusive as *const i32).cast::<c_void>(),
            std::mem::size_of::<i32>() as i32,
        ) != 0
        {
            let err = io::Error::from_raw_os_error(WSAGetLastError());
            closesocket(sock);
            return Err(err);
        }

        let addr = SockAddrIn {
            sin_family: AF_INET as u16,
            sin_port: 0,
            sin_addr: [127, 0, 0, 1],
            sin_zero: [0; 8],
        };
        if bind(sock, &addr, std::mem::size_of::<SockAddrIn>() as i32) != 0 {
            let err = io::Error::from_raw_os_error(WSAGetLastError());
            closesocket(sock);
            return Err(err);
        }

        if listen(sock, 128) != 0 {
            let err = io::Error::from_raw_os_error(WSAGetLastError());
            closesocket(sock);
            return Err(err);
        }

        Ok(std::net::TcpListener::from_raw_socket(sock as RawSocket))
    }
}

#[cfg(all(not(windows), test))]
fn bind_exclusive_loopback_listener() -> io::Result<std::net::TcpListener> {
    std::net::TcpListener::bind("127.0.0.1:0")
}

#[cfg(any(windows, test))]
impl LoopbackTokenListener {
    /// Binds `127.0.0.1:0` (with `SO_EXCLUSIVEADDRUSE` on Windows) and generates a fresh 256-bit
    /// CSPRNG hex authentication token.
    pub fn bind() -> io::Result<Self> {
        let token_hex = generate_token_256_hex()?;
        let listener = bind_exclusive_loopback_listener()?;
        let addr = listener.local_addr()?;
        Ok(Self {
            listener,
            addr,
            token_hex,
        })
    }

    /// Returns the bound loopback socket address (`127.0.0.1:<port>`).
    pub fn addr(&self) -> std::net::SocketAddr {
        self.addr
    }

    /// Returns the 64-character hex 256-bit authentication token.
    pub fn token(&self) -> &str {
        &self.token_hex
    }

    /// Accepts a single authenticated worker connection within `timeout`.
    ///
    /// Peer authentication runs concurrently in bounded worker threads so slow or silent
    /// unauthorized loopback probes cannot starve the legitimate worker handshake.
    #[cfg(any(windows, test))]
    pub fn accept_authenticated_once(
        &self,
        timeout: std::time::Duration,
    ) -> io::Result<std::net::TcpStream> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{mpsc, Arc};

        struct ActivePeerGuard(Arc<AtomicUsize>);
        impl Drop for ActivePeerGuard {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }

        self.listener.set_nonblocking(true)?;
        let deadline = std::time::Instant::now() + timeout;
        let active_peers = Arc::new(AtomicUsize::new(0));
        let (ok_tx, ok_rx) = mpsc::channel::<std::net::TcpStream>();

        loop {
            if let Ok(stream) = ok_rx.try_recv() {
                return Ok(stream);
            }

            let now = std::time::Instant::now();
            if now >= deadline {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "timed out waiting for worker IPC connection",
                ));
            }
            let remaining = deadline.saturating_duration_since(now);

            match self.listener.accept() {
                Ok((mut stream, peer)) => {
                    if !peer.ip().is_loopback() {
                        let _ = stream.shutdown(std::net::Shutdown::Both);
                        continue;
                    }
                    let prev = active_peers.fetch_add(1, Ordering::AcqRel);
                    if prev >= MAX_CONCURRENT_AUTH_PEERS {
                        active_peers.fetch_sub(1, Ordering::AcqRel);
                        let _ = stream.shutdown(std::net::Shutdown::Both);
                        continue;
                    }
                    let guard = ActivePeerGuard(Arc::clone(&active_peers));
                    let expected = self.token_hex.clone();
                    let tx = ok_tx.clone();
                    let io_timeout = remaining.min(PEER_AUTH_IO_TIMEOUT);
                    // If thread spawning fails, dropping the closure drops `guard` (decrementing
                    // `active_peers`) and closes `stream`.
                    let _ = std::thread::Builder::new()
                        .name("tominer-ipc-auth".to_string())
                        .spawn(move || {
                            let _guard = guard;
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_nodelay(true);
                            let _ = stream.set_read_timeout(Some(io_timeout));
                            let _ = stream.set_write_timeout(Some(io_timeout));
                            match verify_client_greeting_sync(&mut stream, &expected) {
                                Ok(()) => {
                                    let _ = stream.set_read_timeout(None);
                                    let _ = stream.set_write_timeout(None);
                                    if let Err(mpsc::SendError(s)) = tx.send(stream) {
                                        let _ = s.shutdown(std::net::Shutdown::Both);
                                    }
                                }
                                Err(_) => {
                                    let _ = stream.shutdown(std::net::Shutdown::Both);
                                }
                            }
                        });
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    let wait = remaining.min(std::time::Duration::from_millis(5));
                    match ok_rx.recv_timeout(wait) {
                        Ok(stream) => return Ok(stream),
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => {
                            return Err(io::Error::new(
                                io::ErrorKind::TimedOut,
                                "timed out waiting for worker IPC connection",
                            ));
                        }
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Converts this listener into an async Tokio listener preserving its 256-bit auth token.
    pub fn into_async(self) -> io::Result<AsyncLoopbackTokenListener> {
        self.listener.set_nonblocking(true)?;
        let listener = tokio::net::TcpListener::from_std(self.listener)?;
        Ok(AsyncLoopbackTokenListener {
            listener,
            token_hex: self.token_hex,
        })
    }
}

/// Async authenticated localhost TCP listener for the `--isolate-gpus` broker.
#[cfg(any(windows, test))]
pub struct AsyncLoopbackTokenListener {
    listener: tokio::net::TcpListener,
    token_hex: String,
}

#[cfg(any(windows, test))]
impl AsyncLoopbackTokenListener {
    /// Accepts and authenticates the worker connection within `timeout`.
    ///
    /// Authenticates loopback peers concurrently under a strict concurrency cap with bounded
    /// read AND write timeouts so silent/slow rogue clients cannot starve a legitimate worker.
    pub async fn accept_authenticated_async(
        &self,
        timeout: std::time::Duration,
    ) -> io::Result<tokio::net::TcpStream> {
        use std::sync::Arc;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::sync::{mpsc, Semaphore};
        use tokio::task::JoinSet;

        let deadline = tokio::time::Instant::now() + timeout;
        let permits = Arc::new(Semaphore::new(MAX_CONCURRENT_AUTH_PEERS));
        let (ok_tx, mut ok_rx) = mpsc::channel::<tokio::net::TcpStream>(1);
        let mut auth_tasks: JoinSet<()> = JoinSet::new();

        loop {
            let now = tokio::time::Instant::now();
            let remaining = deadline.saturating_duration_since(now);
            if remaining.is_zero() {
                auth_tasks.abort_all();
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "timed out waiting for authenticated worker TCP IPC connection",
                ));
            }

            tokio::select! {
                biased;

                Some(stream) = ok_rx.recv() => {
                    auth_tasks.abort_all();
                    return Ok(stream);
                }

                // Reap finished auth tasks so JoinSet stays bounded.
                Some(_) = auth_tasks.join_next(), if !auth_tasks.is_empty() => {}

                accept_res = tokio::time::timeout_at(deadline, self.listener.accept()) => {
                    let (mut stream, peer) = match accept_res {
                        Ok(Ok(pair)) => pair,
                        Ok(Err(e)) => {
                            auth_tasks.abort_all();
                            return Err(e);
                        }
                        Err(_) => {
                            auth_tasks.abort_all();
                            return Err(io::Error::new(
                                io::ErrorKind::TimedOut,
                                "timed out waiting for worker TCP IPC accept",
                            ));
                        }
                    };

                    if !peer.ip().is_loopback() {
                        let _ = stream.shutdown().await;
                        continue;
                    }
                    let Ok(permit) = Arc::clone(&permits).try_acquire_owned() else {
                        let _ = stream.shutdown().await;
                        continue;
                    };

                    let expected = self.token_hex.clone();
                    let tx = ok_tx.clone();
                    let io_timeout = deadline
                        .saturating_duration_since(tokio::time::Instant::now())
                        .min(PEER_AUTH_IO_TIMEOUT);

                    auth_tasks.spawn(async move {
                        let _permit = permit;
                        let _ = stream.set_nodelay(true);
                        let mut buf = [0u8; 4 + AUTH_HEX_LEN];
                        let read_res =
                            tokio::time::timeout(io_timeout, stream.read_exact(&mut buf)).await;
                        let valid = matches!(read_res, Ok(Ok(_)))
                            && &buf[..4] == AUTH_MAGIC
                            && constant_time_eq(&buf[4..], expected.as_bytes());
                        if valid {
                            let ack_res = tokio::time::timeout(io_timeout, async {
                                stream.write_all(&[AUTH_ACK_OK]).await?;
                                stream.flush().await
                            })
                            .await;
                            if matches!(ack_res, Ok(Ok(()))) {
                                if let Err(mpsc::error::TrySendError::Full(mut s))
                                | Err(mpsc::error::TrySendError::Closed(mut s)) =
                                    tx.try_send(stream)
                                {
                                    let _ = s.shutdown().await;
                                }
                                return;
                            }
                        } else {
                            let _ = tokio::time::timeout(
                                REJECT_ACK_TIMEOUT.min(io_timeout),
                                async {
                                    let _ = stream.write_all(&[AUTH_ACK_ERR]).await;
                                    let _ = stream.flush().await;
                                },
                            )
                            .await;
                        }
                        let _ = stream.shutdown().await;
                    });
                }
            }
        }
    }
}

/// Connects a worker subprocess to the supervisor's authenticated localhost TCP IPC endpoint
/// using `TOMINER_INTERNAL_IPC_ADDR` and `TOMINER_INTERNAL_IPC_TOKEN`.
#[cfg(any(windows, test))]
pub fn connect_worker_from_env() -> io::Result<std::net::TcpStream> {
    let addr = std::env::var(ENV_INTERNAL_IPC_ADDR).map_err(|_| {
        io::Error::new(
            io::ErrorKind::NotFound,
            format!("missing {ENV_INTERNAL_IPC_ADDR}"),
        )
    })?;
    let token = std::env::var(ENV_INTERNAL_IPC_TOKEN).map_err(|_| {
        io::Error::new(
            io::ErrorKind::NotFound,
            format!("missing {ENV_INTERNAL_IPC_TOKEN}"),
        )
    })?;
    connect_worker_with(&addr, &token)
}

/// Connects and authenticates to `addr` using a 256-bit hex `token`.
#[cfg(any(windows, test))]
pub fn connect_worker_with(addr: &str, token: &str) -> io::Result<std::net::TcpStream> {
    use std::io::{Read, Write};

    let parsed: std::net::SocketAddr = addr.trim().parse().map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid IPC addr '{addr}': {e}"),
        )
    })?;
    if !parsed.ip().is_loopback() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("refusing non-loopback IPC addr {parsed}"),
        ));
    }

    let token_trimmed = token.trim();
    if token_trimmed.len() != AUTH_HEX_LEN || !token_trimmed.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "IPC token must be a 256-bit (64 hex character) string",
        ));
    }

    let mut stream = std::net::TcpStream::connect_timeout(&parsed, std::time::Duration::from_secs(5))?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));

    let mut greeting = [0u8; 4 + AUTH_HEX_LEN];
    greeting[..4].copy_from_slice(AUTH_MAGIC);
    greeting[4..].copy_from_slice(token_trimmed.as_bytes());
    stream.write_all(&greeting)?;
    stream.flush()?;

    let mut ack = [0u8; 1];
    match stream.read_exact(&mut ack) {
        Ok(()) if ack[0] == AUTH_ACK_OK => {
            let _ = stream.set_read_timeout(None);
            Ok(stream)
        }
        Ok(_) => Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "supervisor rejected IPC authentication token",
        )),
        Err(e) => Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("IPC authentication handshake failed: {e}"),
        )),
    }
}

#[cfg(any(windows, test))]
fn verify_client_greeting_sync(stream: &mut std::net::TcpStream, expected_hex: &str) -> io::Result<()> {
    use std::io::{Read, Write};

    let mut buf = [0u8; 4 + AUTH_HEX_LEN];
    stream.read_exact(&mut buf)?;
    if &buf[..4] != AUTH_MAGIC || !constant_time_eq(&buf[4..], expected_hex.as_bytes()) {
        let _ = stream.write_all(&[AUTH_ACK_ERR]);
        let _ = stream.flush();
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "invalid IPC authentication token",
        ));
    }
    stream.write_all(&[AUTH_ACK_OK])?;
    stream.flush()?;
    Ok(())
}

#[cfg(any(windows, test))]
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    use subtle::ConstantTimeEq;
    match (
        <&[u8; AUTH_HEX_LEN]>::try_from(a),
        <&[u8; AUTH_HEX_LEN]>::try_from(b),
    ) {
        (Ok(lhs), Ok(rhs)) => bool::from(lhs.ct_eq(rhs)),
        _ => false,
    }
}

#[cfg(any(windows, test))]
fn generate_token_256_hex() -> io::Result<String> {
    let mut raw = [0u8; IPC_TOKEN_BYTES];
    fill_os_csprng(&mut raw)?;
    let mut hex = String::with_capacity(AUTH_HEX_LEN);
    for b in raw {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

#[cfg(all(unix, test))]
fn fill_os_csprng(buf: &mut [u8]) -> io::Result<()> {
    use std::io::Read;
    let mut f = std::fs::File::open("/dev/urandom")?;
    f.read_exact(buf)
}

#[cfg(windows)]
fn fill_os_csprng(buf: &mut [u8]) -> io::Result<()> {
    use std::ffi::c_void;
    const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;

    #[link(name = "bcrypt")]
    extern "system" {
        fn BCryptGenRandom(
            h_algorithm: *mut c_void,
            pb_buffer: *mut u8,
            cb_buffer: u32,
            dw_flags: u32,
        ) -> i32;
    }

    // SAFETY: `buf` is a valid mutable byte slice of length `buf.len()`, `h_algorithm` is null
    // as required with `BCRYPT_USE_SYSTEM_PREFERRED_RNG`, and `BCryptGenRandom` writes at most
    // `cb_buffer` bytes.
    let status = unsafe {
        BCryptGenRandom(
            std::ptr::null_mut(),
            buf.as_mut_ptr(),
            buf.len() as u32,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        )
    };
    if status < 0 {
        return Err(io::Error::other(format!(
            "BCryptGenRandom failed with NTSTATUS 0x{status:08x}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::sync::Mutex;
    use std::time::Duration;
    use tominer_core::ipc::{read_frame, write_frame, IpcEnvelope, SupervisorToWorker};

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn generates_unique_256_bit_hex_tokens() {
        let t1 = generate_token_256_hex().unwrap();
        let t2 = generate_token_256_hex().unwrap();
        assert_eq!(t1.len(), 64);
        assert_eq!(t2.len(), 64);
        assert!(t1.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
        assert_ne!(t1, t2);
    }

    #[test]
    fn loopback_tcp_authenticates_valid_256_bit_token_and_passes_prli() {
        let _guard = ENV_LOCK.lock().unwrap();
        let listener = LoopbackTokenListener::bind().unwrap();
        let addr_str = listener.addr().to_string();
        let token = listener.token().to_string();

        let srv = std::thread::spawn(move || listener.accept_authenticated_once(Duration::from_secs(3)));

        std::env::set_var(ENV_INTERNAL_IPC_ADDR, &addr_str);
        std::env::set_var(ENV_INTERNAL_IPC_TOKEN, &token);
        let client_res = connect_worker_from_env();
        std::env::remove_var(ENV_INTERNAL_IPC_ADDR);
        std::env::remove_var(ENV_INTERNAL_IPC_TOKEN);

        let mut client = client_res.expect("worker connects with valid 256-bit token");
        let mut server = srv.join().unwrap().expect("server accepts valid token");

        let env = IpcEnvelope {
            seq: 1,
            sent_at_ms: 42,
            body: SupervisorToWorker::Ping { nonce: 0xDEAD_BEEF },
        };
        write_frame(&mut server, &env, 0).unwrap();
        let (_, got): (_, IpcEnvelope<SupervisorToWorker>) = read_frame(&mut client).unwrap();
        assert_eq!(got.body, SupervisorToWorker::Ping { nonce: 0xDEAD_BEEF });
    }

    #[test]
    fn loopback_tcp_rejects_invalid_token_and_continues_accepting_valid_worker() {
        let listener = LoopbackTokenListener::bind().unwrap();
        let addr = listener.addr();
        let valid_token = listener.token().to_string();
        let bad_token = "0".repeat(64);
        assert_ne!(bad_token, valid_token);

        let srv =
            std::thread::spawn(move || listener.accept_authenticated_once(Duration::from_secs(3)));

        // Rogue probe must be rejected without aborting the listener.
        let client_err = connect_worker_with(&addr.to_string(), &bad_token).unwrap_err();
        assert_eq!(client_err.kind(), io::ErrorKind::PermissionDenied);

        // Legitimate worker connecting afterward must still succeed.
        let valid_client = connect_worker_with(&addr.to_string(), &valid_token);
        assert!(valid_client.is_ok());
        assert!(srv.join().unwrap().is_ok());
    }

    #[test]
    fn loopback_tcp_rejects_bad_magic_and_times_out_if_no_valid_worker() {
        let listener = LoopbackTokenListener::bind().unwrap();
        let addr = listener.addr();
        let valid_token = listener.token().to_string();

        let srv = std::thread::spawn(move || {
            listener.accept_authenticated_once(Duration::from_millis(250))
        });
        let mut rogue = std::net::TcpStream::connect(addr).unwrap();
        let mut bad_greeting = [0u8; 4 + AUTH_HEX_LEN];
        bad_greeting[..4].copy_from_slice(b"NOPE");
        bad_greeting[4..].copy_from_slice(valid_token.as_bytes());
        rogue.write_all(&bad_greeting).unwrap();
        let mut ack = [0u8; 1];
        let _ = rogue.read_exact(&mut ack);
        assert_eq!(ack[0], AUTH_ACK_ERR);
        assert_eq!(
            srv.join().unwrap().unwrap_err().kind(),
            io::ErrorKind::TimedOut
        );

        let non_loopback = connect_worker_with("192.0.2.1:4068", &valid_token).unwrap_err();
        assert_eq!(non_loopback.kind(), io::ErrorKind::PermissionDenied);
    }

    #[tokio::test]
    async fn async_loopback_listener_ignores_rogue_client_then_accepts_valid_worker() {
        let listener = LoopbackTokenListener::bind().unwrap();
        let addr = listener.addr();
        let token = listener.token().to_string();
        let async_listener = listener.into_async().unwrap();

        let accept_task = tokio::spawn(async move {
            async_listener
                .accept_authenticated_async(Duration::from_secs(3))
                .await
        });

        let rogue_res = tokio::task::spawn_blocking(move || {
            connect_worker_with(&addr.to_string(), &"f".repeat(64))
        })
        .await
        .unwrap();
        assert_eq!(rogue_res.unwrap_err().kind(), io::ErrorKind::PermissionDenied);

        let valid_res = tokio::task::spawn_blocking(move || {
            connect_worker_with(&addr.to_string(), &token)
        })
        .await
        .unwrap();
        assert!(valid_res.is_ok());
        assert!(accept_task.await.unwrap().is_ok());
    }

    #[test]
    fn sync_loopback_listener_not_starved_by_silent_rogue_peers() {
        let listener = LoopbackTokenListener::bind().unwrap();
        let addr = listener.addr();
        let token = listener.token().to_string();

        let srv = std::thread::spawn(move || {
            listener.accept_authenticated_once(Duration::from_secs(3))
        });

        // Open 4 silent rogue connections that send zero bytes (would stall serial auth 8 s).
        let _rogues: Vec<std::net::TcpStream> = (0..4)
            .map(|_| std::net::TcpStream::connect(addr).unwrap())
            .collect();
        std::thread::sleep(Duration::from_millis(30));

        let t0 = std::time::Instant::now();
        let valid_client = connect_worker_with(&addr.to_string(), &token);
        let elapsed = t0.elapsed();
        assert!(valid_client.is_ok(), "legitimate worker should authenticate despite stalled peers");
        assert!(srv.join().unwrap().is_ok());
        assert!(
            elapsed < Duration::from_millis(500),
            "legitimate worker handshake took too long ({elapsed:?}), starved by silent peers"
        );
    }

    #[tokio::test]
    async fn async_loopback_listener_not_starved_by_silent_rogue_peers() {
        let listener = LoopbackTokenListener::bind().unwrap();
        let addr = listener.addr();
        let token = listener.token().to_string();
        let async_listener = listener.into_async().unwrap();

        let accept_task = tokio::spawn(async move {
            async_listener
                .accept_authenticated_async(Duration::from_secs(3))
                .await
        });

        let mut rogues = Vec::new();
        for _ in 0..4 {
            rogues.push(tokio::net::TcpStream::connect(addr).await.unwrap());
        }
        tokio::time::sleep(Duration::from_millis(30)).await;

        let t0 = std::time::Instant::now();
        let valid_res = tokio::task::spawn_blocking(move || {
            connect_worker_with(&addr.to_string(), &token)
        })
        .await
        .unwrap();
        let elapsed = t0.elapsed();
        assert!(valid_res.is_ok());
        assert!(accept_task.await.unwrap().is_ok());
        assert!(
            elapsed < Duration::from_millis(500),
            "async worker handshake took too long ({elapsed:?}), starved by silent peers"
        );
        drop(rogues);
    }

    #[cfg(unix)]
    #[test]
    fn unix_socketpair_roundtrip() {
        let (mut a, mut b) = create_unix_socketpair().unwrap();
        let env = IpcEnvelope {
            seq: 7,
            sent_at_ms: 99,
            body: SupervisorToWorker::Ping { nonce: 1234 },
        };
        write_frame(&mut a, &env, 0).unwrap();
        let (_, got): (_, IpcEnvelope<SupervisorToWorker>) = read_frame(&mut b).unwrap();
        assert_eq!(got.body, SupervisorToWorker::Ping { nonce: 1234 });
    }
}
