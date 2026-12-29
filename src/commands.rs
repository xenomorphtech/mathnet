//! The commands. They run the same way directly on a file or inside a server.
use clap::{Args, Parser, Subcommand};
use mathnet::eval::{Summary, compile, mix, summarize};
use mathnet::net::{Kind, NodeId};
use mathnet::parse::{Point, expand_sweep, parse_expr, parse_expr_with};
use mathnet::render::{View, num, prepare};
use mathnet::search::{Goal, search};
use mathnet::store::{Access, Mode, Outcome, Probe, Store, answer, audit, test, transact, work};
use mathnet::verify::Verdict;
use mathnet::{Result, err};
use serde_json::json;
use std::io::Write;
use std::path::PathBuf;

/// A shared, append-only network of formulas. Start with `mathnet guide`.
///
/// Exit codes: 0 ok, 1 a contract failed, 2 error.
#[derive(Parser)]
#[command(version)]
pub struct Cli {
    /// Network file, or tcp://HOST:PORT of a server (its token in MATHNET_TOKEN)
    #[arg(long, global = true, env = "MATHNET", default_value = "network.mnet")]
    pub net: PathBuf,
    /// Who is making the change
    #[arg(long, global = true, env = "MATHNET_AGENT", default_value = "anonymous")]
    pub agent: String,
    /// Machine-readable output
    #[arg(long, global = true)]
    pub json: bool,
    #[command(subcommand)]
    pub cmd: Cmd,
}

#[derive(Args)]
pub struct Source {
    /// File with statements, or `-` for stdin
    #[arg(required_unless_present = "expr")]
    pub file: Option<PathBuf>,
    /// Statements given inline
    #[arg(short, long, conflicts_with = "file")]
    pub expr: Option<String>,
}

#[derive(Args)]
pub struct Sampling {
    #[arg(long, default_value_t = 20_000)]
    runs: usize,
    /// Defaults to the network's own observation seed
    #[arg(long)]
    seed: Option<u64>,
}

#[derive(Subcommand)]
pub enum Cmd {
    /// How to use mathnet, in brief; add a topic for more
    Guide { topic: Option<String> },
    /// Create an empty network
    Init {
        /// Fewest runs any contract may ask for
        #[arg(long, default_value_t = 20_000)]
        min_runs: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Refuse proposals entirely
        #[arg(long)]
        proven_only: bool,
        /// Leave out the standard library
        #[arg(long)]
        bare: bool,
    },
    /// Add standard functions an existing network does not have yet
    Std,
    /// Keep the network in memory and answer other `mathnet` commands on this
    /// machine; they find it by themselves
    Serve {
        /// Also accept other machines, e.g. 0.0.0.0:7117. They need the token
        /// from NETWORK.token (created if missing)
        #[arg(long, value_name = "ADDRESS")]
        listen: Option<String>,
        /// Memory for samples of formulas already computed; 0 for none
        #[arg(long, value_name = "MB", default_value_t = 1024)]
        cache: usize,
        /// Disk space for the slower ones, in NETWORK.cache, so that they
        /// survive a restart; 0 for none
        #[arg(long, value_name = "MB", default_value_t = 4096)]
        cache_disk: u64,
    },
    /// Ask a running server to finish and exit
    Stop,
    /// Append only if every formula's contracts pass (all or nothing)
    Prove(Source),
    /// Append as proposals, to be tested later
    Propose(Source),
    /// Test proposals and record the results; no names = all untested ones
    Test {
        names: Vec<String>,
        /// Then promote every proposal that passed
        #[arg(long)]
        promote: bool,
    },
    /// Turn proposals into verified formulas by proving their contracts
    Promote {
        #[arg(required = true)]
        names: Vec<String>,
    },
    /// Re-check all verified formulas on a fresh sample, changing nothing
    Audit {
        #[arg(long)]
        seed: Option<u64>,
    },
    /// Show statistics of formulas or of any expression, e.g. "y - reference"
    Observe {
        #[arg(required = true)]
        exprs: Vec<String>,
        /// Conditions, e.g. "x = 0.5" or "x ~ uniform(0, 1)"; may be repeated
        #[arg(long)]
        with: Vec<String>,
        #[command(flatten)]
        s: Sampling,
    },
    /// Ask whether a claim holds, optionally under conditions:
    /// "always y < 2 with x = 0.5, b ~ uniform(0, 1) over 100k".
    /// A range asks once per value: "always y < 2 with x in 0..1 step 0.1"
    Probe {
        #[arg(required = true)]
        claims: Vec<String>,
        /// Leave them for a worker instead of running them now
        #[arg(long)]
        queue: bool,
    },
    /// Find the best value of a formula:
    /// "smallest n in 1..50 where always y < 2" or
    /// "rate in 0..1 minimizing E(loss)". Several at once:
    /// "smallest n in 1..50, rate in 0..1 where CLAIM"
    Search {
        query: String,
        /// Add the result as new, proven formulas named PREFIX.NAME
        #[arg(long, value_name = "PREFIX")]
        commit_as: Option<String>,
    },
    /// Answer queued probes
    Work {
        /// Keep waiting for new ones
        #[arg(long)]
        watch: bool,
    },
    /// List probes and their answers
    Probes {
        /// Only those still waiting
        #[arg(long)]
        open: bool,
    },
    /// Draw the part of the network around some formulas as SVG
    Render {
        #[arg(required = true)]
        names: Vec<String>,
        #[arg(short, long, default_value = "network.svg")]
        out: PathBuf,
        /// Steps back towards the inputs
        #[arg(long, default_value_t = 3)]
        up: usize,
        /// Steps forward to formulas that use these
        #[arg(long, default_value_t = 0)]
        down: usize,
        /// One box per operation instead of per formula
        #[arg(long)]
        ops: bool,
        /// Only sample these formulas (comma separated)
        #[arg(long, value_delimiter = ',')]
        observe: Option<Vec<String>>,
        /// Conditions, e.g. "x = 0.5"; altered formulas show their usual mean too
        #[arg(long)]
        with: Vec<String>,
        #[command(flatten)]
        s: Sampling,
    },
    /// Show one formula and its contracts
    Show { name: String },
    /// List formulas
    List {
        /// input, proposed, passed, refuted, verified or function
        #[arg(long)]
        status: Option<String>,
        /// Only names starting with this
        #[arg(long, default_value = "")]
        prefix: String,
        #[arg(long, default_value_t = 200)]
        limit: usize,
    },
}

fn verdict_lines(vs: &[Verdict]) -> String {
    let line = |v: &Verdict| {
        let mark = if v.passed { "PASS" } else { "FAIL" };
        format!("{mark}  {}: {}\n      {}\n", v.formula, v.contract, v.evidence)
    };
    vs.iter().map(line).collect()
}

fn outcome(out: &mut impl Write, o: &Outcome, json: bool, word: &str) -> Result<bool> {
    if json {
        writeln!(out, "{}", serde_json::to_string(o).unwrap())?;
    } else {
        write!(out, "{}", verdict_lines(&o.verdicts))?;
        if o.accepted {
            if !o.inputs.is_empty() {
                writeln!(out, "inputs: {}", o.inputs.join(", "))?;
            }
            if !o.functions.is_empty() {
                writeln!(out, "functions: {}", o.functions.join(", "))?;
            }
            if !o.formulas.is_empty() || (o.functions.is_empty() && o.inputs.is_empty()) {
                writeln!(out, "{word}: {}", if o.formulas.is_empty() { "ok".into() } else { o.formulas.join(", ") })?;
            }
        } else {
            writeln!(out, "rejected: nothing was changed")?;
        }
    }
    Ok(o.accepted)
}

fn mark(passed: Option<bool>) -> &'static str {
    match passed {
        Some(true) => "HOLDS",
        Some(false) => "FAILS",
        None => "OPEN ",
    }
}

fn show_sweep(out: &mut impl Write, claim: &str, points: &[Point], probes: &[&Probe], json: bool) -> Result<()> {
    if json {
        let points: Vec<_> = points
            .iter()
            .zip(probes)
            .map(|(p, r)| {
                let at: serde_json::Map<_, _> = p.at.iter().map(|(n, x)| (n.clone(), json!(x))).collect();
                json!({ "at": at, "probe": r.id, "passed": r.passed, "evidence": r.evidence })
            })
            .collect();
        writeln!(out, "{}", json!({ "sweep": claim, "points": points }))?;
        return Ok(());
    }
    writeln!(out, "{claim}")?;
    for (p, r) in points.iter().zip(probes) {
        let at: Vec<String> = p.at.iter().map(|(n, x)| format!("{n} = {x}")).collect();
        // the part every line would repeat
        let short = r.evidence.split(" over ").next().unwrap().split(" (failure").next().unwrap();
        writeln!(out, "  {} {:<16} {short}", mark(r.passed), at.join(", "))?;
    }
    let holds = probes.iter().filter(|r| r.passed == Some(true)).count();
    writeln!(out, "holds at {holds} of {} points", points.len())?;
    // where a one-dimensional sweep changes its answer
    if points[0].at.len() == 1 {
        for (p, r) in points.windows(2).zip(probes.windows(2)) {
            if let (Some(a), Some(b)) = (r[0].passed, r[1].passed)
                && a != b
            {
                let verb = if b { "starts holding" } else { "stops holding" };
                writeln!(out, "{verb} between {} = {} and {}", p[0].at[0].0, p[0].at[0].1, p[1].at[0].1)?;
            }
        }
    }
    Ok(())
}

pub fn show_probe(out: &mut impl Write, p: &Probe, json: bool) -> Result<()> {
    if json {
        writeln!(out, "{}", serde_json::to_string(p).unwrap())?;
        return Ok(());
    }
    writeln!(out, "{} #{} {}", mark(p.passed), p.id, p.text)?;
    if !p.evidence.is_empty() {
        writeln!(out, "      {}", p.evidence)?;
    }
    Ok(())
}

fn spark(h: &[usize]) -> String {
    let most = h.iter().copied().max().unwrap_or(1).max(1);
    h.iter().map(|&n| if n == 0 { ' ' } else { ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'][n * 7 / most] }).collect()
}

#[derive(Default)]
pub struct Reply {
    pub ok: bool,
    pub out: Vec<u8>,
    /// contents for the file the command writes
    pub file: Option<String>,
}

/// Run one command. `source` is the text of the statements, already read by
/// whoever has the user's working directory. The store is only held briefly,
/// never while sampling.
pub fn execute(cli: &Cli, source: Option<String>, st: &mut impl Access) -> Result<Reply> {
    let mut out = vec![];
    let mut file = None;
    st.with(|s| s.refresh())?;
    let ok = run(cli, source, st, &mut out, &mut file)?;
    Ok(Reply { ok, out, file })
}

fn run(
    cli: &Cli, source: Option<String>, st: &mut impl Access, out: &mut Vec<u8>, file: &mut Option<String>,
) -> Result<bool> {
    let agent = cli.agent.as_str();
    let source = |s: &Source| match s.expr.clone().or(source) {
        Some(t) => Ok(t),
        None => err("a server cannot read your files; send the text"),
    };
    match &cli.cmd {
        Cmd::Init { .. } | Cmd::Guide { .. } | Cmd::Serve { .. } | Cmd::Stop | Cmd::Work { watch: true } => err("this has to be run on the machine that has the network file"),
        Cmd::Std => {
            let new = st.with(|s| s.add_std(agent))?;
            if cli.json {
                writeln!(out, "{}", json!({ "added": new }))?;
            } else {
                writeln!(out, "added {} functions", new.len())?;
            }
            Ok(true)
        }
        Cmd::Prove(s) => {
            let o = transact(st, agent, Mode::Prove, &source(s)?, &[])?;
            outcome(out, &o, cli.json, "verified")
        }
        Cmd::Propose(s) => {
            let o = transact(st, agent, Mode::Propose, &source(s)?, &[])?;
            outcome(out, &o, cli.json, "proposed")
        }
        Cmd::Promote { names } => {
            let o = transact(st, agent, Mode::Prove, "", names)?;
            outcome(out, &o, cli.json, "verified")
        }
        Cmd::Test { names, promote } => {
            let verdicts = test(st, agent, names)?;
            let ok = verdicts.iter().all(|v| v.passed);
            let mut promoted = vec![];
            if *promote {
                let p = st.with(|s| s.promotable());
                if !p.is_empty() {
                    promoted = transact(st, agent, Mode::Prove, "", &p)?.formulas;
                }
            }
            if cli.json {
                writeln!(out, "{}", json!({ "passed": ok, "verdicts": verdicts, "promoted": promoted }))?;
            } else {
                write!(out, "{}", verdict_lines(&verdicts))?;
                if verdicts.is_empty() {
                    writeln!(out, "nothing to test")?;
                }
                if *promote {
                    writeln!(out, "verified: {}", if promoted.is_empty() { "none".into() } else { promoted.join(", ") })?;
                }
            }
            Ok(ok)
        }
        Cmd::Audit { seed } => {
            let seed = seed.unwrap_or_else(fresh);
            let verdicts = audit(st, seed)?;
            let failed: Vec<Verdict> = verdicts.iter().filter(|v| !v.passed).cloned().collect();
            if cli.json {
                writeln!(out, "{}", json!({ "seed": seed, "checked": verdicts.len(), "failed": failed }))?;
            } else {
                write!(out, "{}", verdict_lines(&failed))?;
                writeln!(out, "{} contracts re-checked with seed {seed}, {} failed", verdicts.len(), failed.len())?;
            }
            Ok(failed.is_empty())
        }
        Cmd::Observe { exprs, with, s } => {
            let with = with.join(", ");
            let (program, types) = st.with(|st| {
                let root = |e: &String| {
                    if with.is_empty() { parse_expr(&mut st.net, e) } else { parse_expr_with(&mut st.net, e, &with) }
                };
                let roots = exprs.iter().map(root).collect::<Result<Vec<NodeId>>>()?;
                let types: Vec<_> = roots.iter().map(|r| st.net.ty(*r)).collect();
                mathnet::Result::Ok((compile(&st.net, &roots, s.runs, s.seed.unwrap_or(st.config.seed)), types))
            })?;
            let values = program.run()?;
            let mut rows: Vec<(String, Kind, Summary)> = vec![];
            for ((e, ty), v) in exprs.iter().zip(&types).zip(&values) {
                if ty.size() > 1 && ty.size() <= 16 {
                    for k in 0..ty.size() {
                        let (i, j) = (k / ty.cols as usize, k % ty.cols as usize);
                        let name = if ty.cols == 1 { format!("({e})[{i}]") } else { format!("({e})[{i},{j}]") };
                        rows.push((name, ty.kind, summarize(v.iter().skip(k).step_by(ty.size()).copied())));
                    }
                } else {
                    let name = if ty.size() > 1 { format!("{e} (all {} elements)", ty.size()) } else { e.clone() };
                    rows.push((name, ty.kind, summarize(v.iter().copied())));
                }
            }
            if cli.json {
                let rows: Vec<_> = rows.iter().map(|(n, _, s)| json!({ "expr": n, "stats": s })).collect();
                writeln!(out, "{}", json!(rows))?;
                return Ok(true);
            }
            for (name, kind, t) in rows {
                writeln!(out, "{name}")?;
                if kind == Kind::Bool {
                    writeln!(out, "  true in {}% of {} runs", num(t.mean * 100.0), t.samples)?;
                } else {
                    writeln!(out, "  mean {}  sd {}  |{}|", num(t.mean), num(t.sd), spark(&t.hist))?;
                    let q = [t.min, t.p5, t.p50, t.p95, t.max].map(num);
                    writeln!(out, "  min {}  p5 {}  p50 {}  p95 {}  max {}", q[0], q[1], q[2], q[3], q[4])?;
                }
                if t.undefined > 0 {
                    writeln!(out, "  undefined in {} of {}", t.undefined, t.samples)?;
                }
            }
            Ok(true)
        }
        Cmd::Probe { claims, queue } => {
            let sweeps = claims.iter().map(|c| expand_sweep(c)).collect::<Result<Vec<_>>>()?;
            let texts: Vec<&str> = sweeps.iter().flatten().map(|p| p.probe.as_str()).collect();
            let ids = st.with(|s| s.dispatch_all(agent, &texts))?;
            if !queue {
                answer(st, agent, &ids)?;
            }
            let all: Vec<Probe> = st.with(|s| ids.iter().map(|&i| s.probes[i].clone()).collect());
            let mut rest = all.as_slice();
            for (claim, points) in claims.iter().zip(&sweeps) {
                let (mine, others) = rest.split_at(points.len());
                rest = others;
                let probes: Vec<&Probe> = mine.iter().collect();
                if points[0].at.is_empty() {
                    show_probe(out, probes[0], cli.json)?;
                } else {
                    show_sweep(out, claim, points, &probes, cli.json)?;
                }
            }
            Ok(all.iter().all(|p| p.passed != Some(false)))
        }
        Cmd::Search { query, commit_as } => {
            let f = search(st, query, commit_as.as_deref())?;
            let committed = match &f.source {
                Some(src) => Some((src, transact(st, agent, Mode::Prove, src, &[])?)),
                None => None,
            };
            let ok = f.found.is_some() && committed.as_ref().is_none_or(|c| c.1.accepted);
            if cli.json {
                let c = committed.as_ref().map(|(src, o)| json!({ "source": src, "result": o }));
                writeln!(out, "{}", json!({ "found": f.found.as_ref().map(|v| v.iter().cloned().collect::<std::collections::BTreeMap<_, _>>()), "evidence": f.evidence, "current": f.current,
                    "steps": f.steps, "tried": f.tried, "notes": f.notes, "commit": c }))?;
                return Ok(ok);
            }
            let show = |at: &[(String, f64)]| at.iter().map(|(n, x)| format!("{n} = {x}")).collect::<Vec<_>>().join(", ");
            match (&f.found, f.goal) {
                (None, Goal::Smallest | Goal::Largest) => writeln!(out, "no value tried makes this hold")?,
                (None, _) => writeln!(out, "undefined at every value tried")?,
                (Some(x), g) => {
                    let what = match g {
                        Goal::Smallest => "is the smallest that holds",
                        Goal::Largest => "is the largest that holds",
                        Goal::Minimize => "gives the lowest value",
                        Goal::Maximize => "gives the highest value",
                    };
                    writeln!(out, "{} {what}\n  {}", show(x), f.evidence)?;
                }
            }
            if let Some(c) = &f.current {
                writeln!(out, "  currently {c}")?;
            }
            let steps: Vec<String> = f.steps.iter().map(|s| num(*s)).collect();
            writeln!(out, "  tried {} values, to the nearest {}", f.tried, steps.join(", "))?;
            for n in &f.notes {
                writeln!(out, "  note: {n}")?;
            }
            if let Some((src, o)) = &committed {
                writeln!(out, "\n{src}\n")?;
                outcome(out, o, false, "verified")?;
            }
            Ok(ok)
        }
        Cmd::Work { .. } => {
            loop {
                let done = work_once(st, agent, cli.json, out)?;
                if !done {
                    return Ok(true);
                }
            }
        }
        Cmd::Probes { open } => st.with(|s| {
            for p in s.probes.iter().filter(|p| !open || p.passed.is_none()) {
                show_probe(out, p, cli.json)?;
            }
            Ok(true)
        }),
        Cmd::Render { names, out: path, up, down, ops, observe, with, s } => {
            let drawing = st.with(|st| {
                let ids = |v: &[String]| v.iter().map(|n| st.id(n)).collect::<Result<Vec<_>>>();
                let view = View {
                    targets: ids(names)?,
                    up: *up,
                    down: *down,
                    ops: *ops,
                    observe: observe.as_deref().map(ids).transpose()?,
                    with: with.join(", "),
                    runs: s.runs,
                    seed: s.seed.unwrap_or(st.config.seed),
                };
                prepare(&mut st.net, &view)
            })?;
            *file = Some(drawing.finish()?);
            if cli.json {
                writeln!(out, "{}", json!({ "written": path }))?;
            } else {
                writeln!(out, "wrote {}", path.display())?;
            }
            Ok(true)
        }
        Cmd::Show { name } => st.with(|st| show(st, name, cli.json, out)),
        Cmd::List { status, prefix, limit } => st.with(|st| list(st, status.as_deref(), prefix, *limit, cli.json, out)),
    }
}

/// A different number every time.
fn fresh() -> u64 {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap();
    mix(t.as_nanos() as u64 ^ ((std::process::id() as u64) << 32))
}

/// Answer one batch of queued probes; false when there were none.
pub fn work_once(st: &mut impl Access, agent: &str, json: bool, out: &mut impl Write) -> Result<bool> {
    let done = work(st, agent, fresh())?;
    let done: Vec<Probe> = st.with(|s| done.iter().map(|&i| s.probes[i].clone()).collect());
    for p in &done {
        show_probe(out, p, json)?;
    }
    Ok(!done.is_empty())
}

fn show(st: &Store, name: &str, json: bool, out: &mut impl Write) -> Result<bool> {
    if let Some(f) = st.net.funcs.get(name) {
        if json {
            writeln!(out, "{}", json!({ "name": f.name, "params": f.params, "text": f.body, "status": "function", "agent": f.agent }))?;
        } else {
            writeln!(out, "{}({}) = {}\n  function (by {})", f.name, f.params.join(", "), f.body, f.agent)?;
        }
        return Ok(true);
    }
    let d = st.net.def(st.id(name)?);
    let deps: Vec<&str> = d.deps.iter().map(|i| st.net.def(*i).name.as_str()).collect();
    let contracts: Vec<String> = d.contracts.iter().map(|c| format!("{} ({} runs)", c.text, c.runs)).collect();
    let ty = st.net.ty(d.root).to_string();
    if json {
        let j = json!({ "name": d.name, "type": ty, "text": d.text, "status": d.status, "agent": d.agent, "uses": deps, "contracts": contracts });
        writeln!(out, "{j}")?;
    } else {
        writeln!(out, "{} : {ty} = {}\n  {} (by {})", d.name, d.text, d.status, d.agent)?;
        if !deps.is_empty() {
            writeln!(out, "  uses {}", deps.join(", "))?;
        }
        for c in contracts {
            writeln!(out, "  contract {c}")?;
        }
    }
    Ok(true)
}

fn list(st: &Store, status: Option<&str>, prefix: &str, limit: usize, json: bool, out: &mut impl Write) -> Result<bool> {
    if let Some(s) = status
        && !["input", "proposed", "passed", "refuted", "verified", "function"].contains(&s)
    {
        return err(format!("no status `{s}`"));
    }
    let hit = |d: &&mathnet::net::Def| {
        status.is_none_or(|s| d.status.to_string() == s) && d.name.starts_with(prefix)
    };
    // (status, name, what follows the name, text)
    let mut rows: Vec<(String, String, String, &str)> = vec![];
    // the standard library would bury the formulas
    let show_funcs = status == Some("function") || (status.is_none() && !prefix.is_empty());
    if show_funcs {
        let funcs = st.net.funcs.values().filter(|f| f.name.starts_with(prefix));
        rows.extend(funcs.map(|f| ("function".into(), f.name.clone(), format!("({})", f.params.join(", ")), f.body.as_str())));
    }
    let formulas = st.net.defs.iter().filter(hit);
    rows.extend(formulas.map(|d| (d.status.to_string(), d.name.clone(), format!(" : {}", st.net.ty(d.root)), d.text.as_str())));
    if json {
        let v: Vec<_> = rows
            .iter()
            .take(limit)
            .map(|(s, n, t, x)| json!({ "name": n, "type": t.trim_start_matches(" : "), "text": x, "status": s }))
            .collect();
        writeln!(out, "{}", json!({ "total": rows.len(), "formulas": v }))?;
        return Ok(true);
    }
    for (s, n, t, x) in rows.iter().take(limit) {
        writeln!(out, "{s:<9} {n}{t} = {x}")?;
    }
    if rows.len() > limit {
        writeln!(out, "... {} more (use --limit or --prefix)", rows.len() - limit)?;
    }
    if status.is_none() && !show_funcs && !st.net.funcs.is_empty() {
        writeln!(out, "and {} functions (--status function)", st.net.funcs.len())?;
    }
    Ok(true)
}

/// The manual, one topic at a time so that agents read only what they need.
pub fn guide(topic: Option<&str>) -> Result<String> {
    let topic = topic.unwrap_or("start").trim_end_matches('.');
    let sections = include_str!("guide.md").split("\n# ").map(|s| s.trim_start_matches("# "));
    let mut names = vec![];
    for s in sections {
        let (name, text) = s.split_once('\n').unwrap();
        if name == topic {
            return Ok(format!("{}\n", text.trim_end()));
        }
        names.push(name);
    }
    if topic == "builtins" {
        return Ok(format!(
            "{}\nElementwise unless about vectors or matrices. min and max also take one vector.\n\
             slice(v, from, to) includes both ends; row, col, slice count from 0; sort: smallest first; eigvals: symmetric, largest first;\n\
             solve(A, b); approx(a, b, tolerance); num(bool); gammainc(a, x); betainc(x, a, b); probit(p) = normal quantile\n",
            wrap(mathnet::parse::BUILTINS.iter().map(|s| s.to_string()))
        ));
    }
    // the library: groups, then signatures
    let defs: Vec<(&str, &str)> = mathnet::STD
        .lines()
        .filter_map(|l| l.strip_prefix("def ")?.split_once(" = ")?.0.split_once('.'))
        .collect();
    if topic == "std" {
        let mut out = String::from("Call as group.name(...). Signatures: mathnet guide GROUP. Definition: mathnet show group.name\n");
        for group in defs.chunk_by(|a, b| a.0 == b.0) {
            out += &format!("\n{}.\n", group[0].0);
            out += &wrap(group.iter().map(|d| d.1.split('(').next().unwrap().to_string()));
        }
        return Ok(out);
    }
    let found: Vec<String> = defs.iter().filter(|d| d.0 == topic).map(|d| format!("{}.{}", d.0, d.1)).collect();
    if found.is_empty() {
        return err(format!("no topic `{topic}`; there are {}, builtins, std and the library groups", names[1..].join(", ")));
    }
    Ok(found.join("\n") + "\n")
}

fn wrap(words: impl Iterator<Item = String>) -> String {
    let (mut out, mut width) = (String::new(), 0);
    for w in words {
        if width + w.len() > 95 {
            out.push('\n');
            width = 0;
        } else if width > 0 {
            out.push(' ');
        }
        width += w.len() + 1;
        out += &w;
    }
    out + "\n"
}
