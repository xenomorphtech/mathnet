//! Keeps a network in memory and runs commands for others over a Unix socket.
//!
//! The file stays the source of truth: the server writes through to it and
//! notices what others append, so it can be killed at any time, and commands
//! work the same without it.
//!
//! One JSON object per line each way; a connection can carry many requests:
//!   {"args": ["propose"], "source": "let y = 1", "agent": "alice"}
//!   {"code": 0, "out": "...", "err": "", "file": null}
//!
//! Over TCP the first line is {"token": "..."} and gets no answer of its own.
//! Nothing a client sends makes the server read or write any file but the
//! network. The traffic is not encrypted.
use crate::commands::{Cli, Cmd, Reply, execute};
use clap::Parser;
use mathnet::cache;
use mathnet::eval::mix;
use mathnet::store::Store;
use mathnet::{Error, Result, err};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::Duration;

/// Observed and probed expressions stay in memory as unnamed nodes. After this
/// many, the network is loaded afresh.
const MAX_LEFTOVER: usize = 5_000_000;

/// Longest request line. One batch of formulas is one line.
const MAX_LINE: u64 = 64 << 20;
const MAX_REMOTE: usize = 1024;
/// A machine that disappeared never closes its connection.
const IDLE: Duration = Duration::from_secs(3600);

#[derive(Serialize, Deserialize)]
struct Hello {
    token: String,
}

#[derive(Serialize, Deserialize)]
pub struct Request {
    pub args: Vec<String>,
    /// statements for `prove` and `propose`
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub agent: Option<String>,
}

#[derive(Serialize, Deserialize)]
pub struct Response {
    pub code: u8,
    pub out: String,
    pub err: String,
    /// what `render` drew
    pub file: Option<String>,
}

impl Response {
    pub fn new(r: Result<Reply>, json: bool) -> Response {
        match r {
            Ok(r) => Response {
                code: !r.ok as u8,
                out: String::from_utf8_lossy(&r.out).into(),
                err: String::new(),
                file: r.file,
            },
            Err(e) if json => {
                Response { code: 2, out: format!("{}\n", serde_json::json!({ "error": e.0 })), err: String::new(), file: None }
            }
            Err(e) => Response { code: 2, out: String::new(), err: format!("error: {e}\n"), file: None },
        }
    }
}

pub fn socket_path(net: &Path) -> Result<PathBuf> {
    // the same file must give the same socket from any directory
    let mut p = std::fs::canonicalize(net)
        .map_err(|e| Error(format!("cannot open {}: {e} (create one with `mathnet init`)", net.display())))?
        .into_os_string();
    p.push(".sock");
    Ok(p.into())
}

/// `HOST:PORT` if the network is on another machine.
pub fn remote(net: &Path) -> Option<&str> {
    net.to_str()?.strip_prefix("tcp://").map(|a| a.trim_end_matches('/'))
}

/// Send a command to the server, if there is one.
pub fn forward(net: &Path, req: &Request) -> Result<Option<Response>> {
    if let Some(address) = remote(net) {
        let token = std::env::var("MATHNET_TOKEN")
            .map_err(|_| Error("set MATHNET_TOKEN to the server's token (NETWORK.token on that machine)".into()))?;
        let failed = |e: std::io::Error| Error(format!("cannot reach the server at {address}: {e}"));
        let mut last = None;
        for a in address.to_socket_addrs().map_err(failed)? {
            match TcpStream::connect_timeout(&a, Duration::from_secs(5)) {
                Ok(s) => {
                    s.set_nodelay(true)?;
                    let hello = Hello { token: token.trim().into() };
                    return ask(s, Some(hello), req).map(Some);
                }
                Err(e) => last = Some(e),
            }
        }
        return Err(last.map_or_else(|| Error(format!("no address for {address}")), failed));
    }
    let Ok(path) = socket_path(net) else { return Ok(None) };
    let Ok(s) = UnixStream::connect(path) else { return Ok(None) };
    ask(s, None, req).map(Some)
}

fn ask(mut s: impl Read + Write, hello: Option<Hello>, req: &Request) -> Result<Response> {
    let gone = |e: String| Error(format!("the server went away ({e}); repeating the command is safe"));
    let mut lines = vec![];
    if let Some(h) = hello {
        serde_json::to_writer(&mut lines, &h).unwrap();
        lines.push(b'\n');
    }
    serde_json::to_writer(&mut lines, req).unwrap();
    lines.push(b'\n');
    // A server that refuses the token answers and hangs up, so read regardless.
    let sent = s.write_all(&lines);
    let mut reply = String::new();
    BufReader::new(s).read_line(&mut reply).map_err(|e| gone(e.to_string()))?;
    if reply.is_empty() {
        return Err(gone(sent.err().map_or("no answer".into(), |e| e.to_string())));
    }
    serde_json::from_str(&reply).map_err(|e| gone(e.to_string()))
}

/// The token next to the network file, made up on first use.
fn token(net: &Path) -> Result<(PathBuf, String)> {
    use std::os::unix::fs::OpenOptionsExt;
    let mut path = std::fs::canonicalize(net)?.into_os_string();
    path.push(".token");
    let path = PathBuf::from(path);
    match std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&path) {
        Ok(mut f) => {
            let mut bytes = [0u8; 24];
            std::fs::File::open("/dev/urandom")?.read_exact(&mut bytes)?;
            let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
            f.write_all(format!("{hex}\n").as_bytes())?;
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(e) => return err(format!("cannot create {}: {e}", path.display())),
    }
    let token = std::fs::read_to_string(&path)?.trim().to_string();
    if token.len() < 16 {
        return err(format!("the token in {} is too short", path.display()));
    }
    Ok((path, token))
}

/// Takes the same time wherever the first difference is.
fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0, |d, (x, y)| d | (x ^ y)) == 0
}

struct Server {
    net: PathBuf,
    socket: PathBuf,
    store: Mutex<Store>,
    /// Held for reading by every request. Taken for writing to swap the store,
    /// because running requests remember node ids.
    gate: RwLock<()>,
    /// nodes right after loading
    loaded: Mutex<usize>,
    token: String,
    remotes: AtomicUsize,
}

/// Changes with every build: another one may compute slightly different values.
fn program_version() -> Result<u64> {
    let exe = std::fs::read("/proc/self/exe").or_else(|_| std::fs::read(std::env::current_exe()?))?;
    Ok(exe.chunks(8).fold(exe.len() as u64, |h, c| {
        let mut b = [0; 8];
        b[..c.len()].copy_from_slice(c);
        mix(h ^ u64::from_le_bytes(b))
    }))
}

/// `disk` is how many bytes of samples to keep in NETWORK.cache, or 0.
pub fn serve(net: &Path, listen: Option<&str>, disk: u64) -> Result<()> {
    if remote(net).is_some() {
        return err("run `serve` on the machine that has the network file");
    }
    let socket = socket_path(net)?;
    if UnixStream::connect(&socket).is_ok() {
        return err(format!("a server is already running for {}", net.display()));
    }
    let mut kept = String::new();
    if disk > 0 {
        let mut dir = std::fs::canonicalize(net)?.into_os_string();
        dir.push(".cache");
        match program_version().and_then(|v| cache::open_disk(Path::new(&dir), disk, v)) {
            Ok(n) => kept = format!(", {n} samples kept"),
            Err(e) => eprintln!("not keeping samples on disk: {e}"),
        }
    }
    let store = Store::open(net)?;
    let listener = match UnixListener::bind(&socket) {
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {
            if UnixStream::connect(&socket).is_ok() {
                return err(format!("a server is already running for {}", net.display()));
            }
            // left behind by a server that was killed
            std::fs::remove_file(&socket)?;
            UnixListener::bind(&socket)?
        }
        r => r.map_err(|e| Error(format!("cannot listen on {}: {e}", socket.display())))?,
    };
    std::fs::set_permissions(&socket, std::fs::Permissions::from_mode(0o600))?;
    let mut key = String::new();
    let mut tcp = None;
    if let Some(address) = listen {
        let l = TcpListener::bind(address).map_err(|e| Error(format!("cannot listen on {address}: {e}")));
        let l = l.inspect_err(|_| drop(std::fs::remove_file(&socket)))?;
        let (file, t) = token(net)?;
        println!("listening on tcp://{} (token in {})", l.local_addr()?, file.display());
        (key, tcp) = (t, Some(l));
    }
    println!("serving {} ({} formulas{kept})", net.display(), store.net.defs.len());
    let loaded = Mutex::new(store.net.len());
    let net = std::fs::canonicalize(net)?;
    let sv = Server {
        net, socket, store: Mutex::new(store), gate: RwLock::new(()), loaded, token: key, remotes: AtomicUsize::new(0),
    };
    // deeply nested formulas need more than the default stack
    let thread = || std::thread::Builder::new().stack_size(16 << 20);
    std::thread::scope(|scope| {
        let sv = &sv;
        if let Some(tcp) = tcp {
            scope.spawn(move || {
                for conn in tcp.incoming() {
                    let Ok(conn) = conn else {
                        std::thread::sleep(Duration::from_millis(50));
                        continue;
                    };
                    if sv.remotes.fetch_add(1, Ordering::Relaxed) >= MAX_REMOTE {
                        sv.remotes.fetch_sub(1, Ordering::Relaxed);
                        continue; // closes it
                    }
                    let run = move || {
                        sv.talk_remote(conn);
                        sv.remotes.fetch_sub(1, Ordering::Relaxed);
                    };
                    if thread().spawn_scoped(scope, run).is_err() {
                        sv.remotes.fetch_sub(1, Ordering::Relaxed);
                    }
                }
            });
        }
        for conn in listener.incoming() {
            let Ok(conn) = conn else {
                // e.g. out of file handles: let some connections finish
                std::thread::sleep(Duration::from_millis(50));
                continue;
            };
            let _ = thread().spawn_scoped(scope, move || {
                if let Ok(to) = conn.try_clone() {
                    sv.talk(BufReader::new(conn), to, false);
                }
            });
        }
    });
    Ok(())
}

/// One line, or `None` at the end or if it is too long.
fn line(from: &mut impl BufRead, most: u64) -> Option<String> {
    let mut l = String::new();
    from.take(most).read_line(&mut l).ok()?;
    l.ends_with('\n').then_some(l)
}

impl Server {
    fn talk_remote(&self, conn: TcpStream) {
        let _ = conn.set_nodelay(true);
        let _ = conn.set_read_timeout(Some(Duration::from_secs(10)));
        let Ok(mut to) = conn.try_clone() else { return };
        let mut from = BufReader::new(conn);
        // little is read before we know who it is
        let hello = line(&mut from, 4096).and_then(|l| serde_json::from_str::<Hello>(&l).ok());
        if !hello.is_some_and(|h| same(&h.token, &self.token)) {
            std::thread::sleep(Duration::from_millis(200));
            let no = Response::new(err("wrong or missing token"), false);
            let _ = to.write_all(format!("{}\n", serde_json::to_string(&no).unwrap()).as_bytes());
            return;
        }
        let _ = to.set_read_timeout(Some(IDLE));
        self.talk(from, to, true);
    }

    fn talk(&self, mut from: impl BufRead, mut to: impl Write, is_remote: bool) {
        while let Some(line) = line(&mut from, MAX_LINE) {
            let (response, stop) = self.respond(&line, is_remote);
            let mut bytes = serde_json::to_vec(&response).unwrap();
            bytes.push(b'\n');
            let sent = to.write_all(&bytes);
            if stop {
                cache::flush();
                std::process::exit(0);
            }
            if sent.is_err() {
                return;
            }
        }
    }

    fn respond(&self, line: &str, is_remote: bool) -> (Response, bool) {
        let fail = |e: String| (Response::new(Err(Error(e)), false), false);
        let req: Request = match serde_json::from_str(line) {
            Ok(r) => r,
            Err(e) => return fail(format!("bad request: {e}")),
        };
        let args = std::iter::once("mathnet".to_string()).chain(req.args);
        let mut cli = match Cli::try_parse_from(args) {
            Ok(c) => c,
            Err(e) => return fail(e.to_string()),
        };
        if let Some(a) = req.agent {
            cli.agent = a;
        }
        if let Cmd::Stop = cli.cmd {
            if is_remote {
                return fail("the server can only be stopped on its own machine".into());
            }
            // let running commands finish; the lock is kept until exit
            std::mem::forget(self.gate.write());
            let _ = std::fs::remove_file(&self.socket);
            return (Response { code: 0, out: "stopped\n".into(), err: String::new(), file: None }, true);
        }
        if let Err(e) = self.reload_if_needed() {
            return (Response::new(Err(e), cli.json), false);
        }
        let _running = self.gate.read().unwrap_or_else(|e| e.into_inner());
        let r = catch_unwind(AssertUnwindSafe(|| execute(&cli, req.source, &mut &self.store)));
        let r = r.unwrap_or_else(|_| err("internal error; see the server's output"));
        (Response::new(r, cli.json), false)
    }

    fn reload_if_needed(&self) -> Result<()> {
        let stale = || match self.store.lock() {
            Ok(s) => !s.is_current() || s.net.len() > *self.loaded.lock().unwrap() * 2 + MAX_LEFTOVER,
            // a command crashed while changing it
            Err(_) => true,
        };
        if !stale() {
            return Ok(());
        }
        let _alone = self.gate.write().unwrap_or_else(|e| e.into_inner());
        if stale() {
            let fresh = Store::open(&self.net)?;
            *self.loaded.lock().unwrap() = fresh.net.len();
            self.store.clear_poison();
            *self.store.lock().unwrap() = fresh;
        }
        Ok(())
    }
}
