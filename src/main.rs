mod commands;
#[cfg(unix)]
mod daemon;
mod server;

use clap::Parser;
use commands::{Cli, Cmd, Source, execute, guide, work_once};
use mathnet::store::Store;
use mathnet::{Error, Result, err};
use server::{Request, Response, forward, remote};
use std::io::{Read, Write};
use std::process::ExitCode;

fn main() -> ExitCode {
    let cli = Cli::parse();
    let r = run(&cli).unwrap_or_else(|e| Response::new(Err(e), cli.json));
    // a closed pipe, as in `mathnet list | head`, is not an error
    let _ = std::io::stdout().write_all(r.out.as_bytes());
    let _ = std::io::stderr().write_all(r.err.as_bytes());
    ExitCode::from(r.code)
}

fn read(s: &Source) -> Result<Option<String>> {
    let Some(path) = &s.file else { return Ok(None) };
    if path.as_os_str() == "-" {
        let mut t = String::new();
        std::io::stdin().read_to_string(&mut t)?;
        return Ok(Some(t));
    }
    let text = std::fs::read_to_string(path);
    text.map(Some).map_err(|e| Error(format!("cannot read {}: {e}", path.display())))
}

fn say(text: String) -> Result<Response> {
    Ok(Response { code: 0, out: text, err: String::new(), file: None })
}

fn run(cli: &Cli) -> Result<Response> {
    if remote(&cli.net).is_some() && matches!(cli.cmd, Cmd::Init { .. } | Cmd::Work { watch: true }) {
        return err("this has to be run on the machine that has the network file");
    }
    // without a server this only helps within one command, such as a search
    mathnet::cache::set_limit(256 << 20);
    match &cli.cmd {
        Cmd::Init { min_runs, seed, proven_only, bare } => {
            let mut st = Store::create(&cli.net, *min_runs, *seed, *proven_only)?;
            if !bare {
                st.add_std("std")?;
            }
            return say(if cli.json {
                format!("{}\n", serde_json::json!({ "created": cli.net }))
            } else {
                format!("created {}\n", cli.net.display())
            });
        }
        Cmd::Guide { topic } => return say(guide(topic.as_deref())?),
        Cmd::Serve { listen, cache, cache_disk } => {
            #[cfg(unix)]
            {
                mathnet::cache::set_limit(cache << 20);
                daemon::serve(&cli.net, listen.as_deref(), if *cache > 0 { cache_disk << 20 } else { 0 })?;
                return say(String::new());
            }
            #[cfg(not(unix))]
            {
                let _ = (listen, cache, cache_disk);
                return err("the server does not run on Windows; every other command works without it, or with one on another machine");
            }
        }
        Cmd::Work { watch: true } => {
            let mut st = Store::open(&cli.net)?;
            let mut out = std::io::stdout();
            loop {
                if !work_once(&mut st, &cli.agent, cli.json, &mut out)? {
                    std::thread::sleep(std::time::Duration::from_millis(200));
                }
                out.flush()?;
            }
        }
        _ => {}
    }
    let source = match &cli.cmd {
        Cmd::Prove(s) | Cmd::Propose(s) => read(s)?,
        _ => None,
    };
    let args: Option<Vec<String>> = std::env::args_os().skip(1).map(|a| a.into_string().ok()).collect();
    let mut answer = None;
    if args.is_none() && remote(&cli.net).is_some() {
        return err("arguments must be valid text");
    }
    if let Some(args) = args {
        let req = Request { args, source: source.clone(), agent: Some(cli.agent.clone()) };
        answer = forward(&cli.net, &req)?;
    }
    let answer = match answer {
        Some(a) => a,
        None if matches!(cli.cmd, Cmd::Stop) => return err("no server is running for this network"),
        None => Response::new(execute(cli, source, &mut Store::open(&cli.net)?), cli.json),
    };
    if let (Cmd::Render { out, .. }, Some(svg)) = (&cli.cmd, &answer.file) {
        std::fs::write(out, svg).map_err(|e| Error(format!("cannot write {}: {e}", out.display())))?;
    }
    Ok(answer)
}
