//! What a command and a server say to each other, and the command's side of it.
//! The server itself is in `daemon`.
//!
//! One JSON object per line each way; a connection can carry many requests:
//!   {"args": ["propose"], "source": "let y = 1", "agent": "alice"}
//!   {"code": 0, "out": "...", "err": "", "file": null}
//!
//! Over TCP the first line is {"token": "..."} and gets no answer of its own.
use crate::commands::Reply;
use mathnet::{Error, Result};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::Path;
use std::time::Duration;

#[derive(Serialize, Deserialize)]
pub struct Hello {
    pub token: String,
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

#[cfg(unix)]
pub fn socket_path(net: &Path) -> Result<std::path::PathBuf> {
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
    #[cfg(unix)]
    if let Ok(path) = socket_path(net)
        && let Ok(s) = std::os::unix::net::UnixStream::connect(path)
    {
        return ask(s, None, req).map(Some);
    }
    Ok(None)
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
