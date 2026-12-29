//! The shared network file: an append-only log that any number of agents
//! (threads or processes) can commit to.
//!
//! Existing definitions never change, so a contract checked against an older
//! view is still valid against a newer one. Agents therefore verify without
//! holding the lock, and take it only to re-check names and write one line.
use crate::eval::mix;
use crate::net::*;
use crate::parse::{Staged, is_builtin, is_constant, parse, parse_probe};
use crate::verify::{Contract, Verdict, check};
use crate::{Error, Result, err};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const FORMAT: u32 = 1;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Config {
    pub mathnet: u32,
    pub min_runs: usize,
    pub seed: u64,
    /// Refuse proposals: everything must be proven to get in.
    pub proven_only: bool,
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Debug)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Propose,
    Prove,
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum Record {
    Commit {
        agent: String,
        time: u64,
        mode: Mode,
        source: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        promote: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        evidence: Vec<Verdict>,
    },
    Test {
        agent: String,
        time: u64,
        results: Vec<TestResult>,
    },
    Probe {
        agent: String,
        time: u64,
        text: String,
    },
    Answers {
        agent: String,
        time: u64,
        answers: Vec<Answer>,
    },
}

#[derive(Serialize, Deserialize, Debug)]
struct Answer {
    probe: usize,
    passed: bool,
    evidence: String,
}

/// A question about the network. It never changes a formula or its status.
#[derive(Serialize, Clone, Debug)]
pub struct Probe {
    pub id: usize,
    pub text: String,
    pub agent: String,
    /// `None` while it waits for a worker
    pub passed: Option<bool>,
    pub evidence: String,
}

#[derive(Serialize, Deserialize, Debug)]
struct TestResult {
    formula: String,
    /// how many contracts it had; a later contract makes the result stale
    contracts: usize,
    passed: bool,
}

#[derive(Debug, Serialize)]
pub struct Outcome {
    pub accepted: bool,
    /// formulas that were added or promoted
    pub formulas: Vec<String>,
    pub functions: Vec<String>,
    pub inputs: Vec<String>,
    pub verdicts: Vec<Verdict>,
}

/// How an operation reaches the store: directly, or through a server's lock.
/// Operations hold it for bookkeeping only, never while sampling.
pub trait Access {
    fn with<T>(&mut self, f: impl FnOnce(&mut Store) -> T) -> T;
}

impl Access for Store {
    fn with<T>(&mut self, f: impl FnOnce(&mut Store) -> T) -> T {
        f(self)
    }
}

impl Access for &Mutex<Store> {
    fn with<T>(&mut self, f: impl FnOnce(&mut Store) -> T) -> T {
        f(&mut self.lock().unwrap())
    }
}

/// Lets commits that are waiting for the disk at the same time share one sync.
/// It runs after the store is released. A sync covers the whole file, so
/// nothing can become durable before something it was built on.
struct Syncer {
    file: File,
    written: AtomicU64,
    synced: Mutex<u64>,
}

impl Syncer {
    /// Returns once everything before `offset` is on disk.
    fn wait(&self, offset: u64) -> Result<()> {
        let mut synced = self.synced.lock().unwrap_or_else(|e| e.into_inner());
        if *synced < offset {
            let upto = self.written.load(Ordering::Acquire);
            self.file.sync_data()?;
            *synced = upto;
        }
        Ok(())
    }
}

pub struct Store {
    path: PathBuf,
    sync: Arc<Syncer>,
    file: File,
    offset: u64,
    pub config: Config,
    pub net: Net,
    pub probes: Vec<Probe>,
    probe_ids: HashMap<String, usize>,
}

struct Pending {
    formulas: Vec<String>,
    functions: Vec<String>,
    inputs: Vec<String>,
    obligations: Vec<(String, Contract)>,
    changes: bool,
}

#[cfg(unix)]
fn same_file(_: &Path, there: &std::fs::Metadata, open: &File) -> bool {
    use std::os::unix::fs::MetadataExt;
    open.metadata().is_ok_and(|b| (there.dev(), there.ino()) == (b.dev(), b.ino()))
}

#[cfg(windows)]
fn same_file(path: &Path, _: &std::fs::Metadata, open: &File) -> bool {
    use same_file::Handle;
    let open = open.try_clone().and_then(Handle::from_file);
    matches!((Handle::from_path(path), open), (Ok(a), Ok(b)) if a == b)
}

/// Held while committing. It only keeps out others who want the lock.
#[cfg(unix)]
mod lock {
    use std::{fs::File, io::Result};
    pub fn take(f: &File) -> Result<()> {
        f.lock()
    }
    pub fn release(f: &File) -> Result<()> {
        f.unlock()
    }
}

/// Windows does not let anyone read or write what is locked, so the lock is on
/// a byte that will never be reached.
#[cfg(windows)]
mod lock {
    use std::os::windows::io::AsRawHandle;
    use std::{fs::File, io::Error, io::Result};
    use windows_sys::Win32::Storage::FileSystem::{LOCKFILE_EXCLUSIVE_LOCK, LockFileEx, UnlockFileEx};
    use windows_sys::Win32::System::IO::OVERLAPPED;

    fn far() -> OVERLAPPED {
        let mut at = OVERLAPPED::default();
        at.Anonymous.Anonymous.OffsetHigh = 0x4000_0000;
        at
    }
    pub fn take(f: &File) -> Result<()> {
        // SAFETY: the handle is open, and it waits, so `far` outlives the call
        let ok = unsafe { LockFileEx(f.as_raw_handle(), LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &mut far()) };
        if ok == 0 { Err(Error::last_os_error()) } else { Ok(()) }
    }
    pub fn release(f: &File) -> Result<()> {
        // SAFETY: as above
        let ok = unsafe { UnlockFileEx(f.as_raw_handle(), 0, 1, 0, &mut far()) };
        if ok == 0 { Err(Error::last_os_error()) } else { Ok(()) }
    }
}

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

impl Store {
    pub fn create(path: &Path, min_runs: usize, seed: u64, proven_only: bool) -> Result<Store> {
        if min_runs < 2 {
            return err("min-runs must be at least 2");
        }
        let config = Config { mathnet: FORMAT, min_runs, seed, proven_only };
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|e| Error(format!("cannot create {}: {e}", path.display())))?;
        f.write_all(format!("{}\n", serde_json::to_string(&config).unwrap()).as_bytes())?;
        f.sync_all()?;
        Store::open(path)
    }

    pub fn open(path: &Path) -> Result<Store> {
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(|e| Error(format!("cannot open {}: {e} (create one with `mathnet init`)", path.display())))?;
        let mut head = vec![];
        let mut byte = [0];
        while file.read(&mut byte)? == 1 && byte[0] != b'\n' && head.len() < 4096 {
            head.push(byte[0]);
        }
        let config: Config = serde_json::from_slice(&head)
            .map_err(|e| Error(format!("{} is not a mathnet file: {e}", path.display())))?;
        if config.mathnet != FORMAT {
            return err(format!("file format {} is not supported", config.mathnet));
        }
        let sync = Arc::new(Syncer { file: file.try_clone()?, written: AtomicU64::new(0), synced: Mutex::new(0) });
        let mut s = Store { path: path.into(), sync, file, offset: head.len() as u64 + 1, config, net: Net::default(), probes: vec![], probe_ids: HashMap::new() };
        s.refresh()?;
        Ok(s)
    }

    /// False if the file was deleted or replaced since it was opened.
    pub fn is_current(&self) -> bool {
        let Ok(there) = std::fs::metadata(&self.path) else { return false };
        there.len() >= self.offset && same_file(&self.path, &there, &self.file)
    }

    /// Contracts are checked on their own sample. What agents explore with
    /// (`observe`, probes, search) uses others, so tuning a formula does not
    /// tune it to the test.
    pub fn verify_seed(&self) -> u64 {
        mix(self.config.seed ^ 0x7665726966790000)
    }

    pub fn probe_seed(&self) -> u64 {
        mix(self.config.seed ^ 0x70726f6265000000)
    }

    /// Pick up what other agents committed. Returns true if anything was new.
    pub fn refresh(&mut self) -> Result<bool> {
        self.file.seek(SeekFrom::Start(self.offset))?;
        let mut new = vec![];
        self.file.read_to_end(&mut new)?;
        // An unfinished last line is a write in progress, or a crashed one.
        let Some(end) = new.iter().rposition(|b| *b == b'\n') else { return Ok(false) };
        for line in new[..=end].split_inclusive(|b| *b == b'\n') {
            let pos = self.offset;
            let bad = |e: String| Error(format!("log is damaged at byte {pos}: {e}"));
            let record: Record = serde_json::from_slice(line).map_err(|e| bad(e.to_string()))?;
            self.apply(record).map_err(|e| bad(e.0))?;
            self.offset += line.len() as u64;
        }
        Ok(true)
    }

    fn apply(&mut self, record: Record) -> Result<()> {
        match record {
            Record::Commit { agent, mode, source, promote, .. } => {
                let staged = parse(&mut self.net, &source, self.config.min_runs)?;
                for mut f in staged.funcs {
                    f.agent = agent.clone();
                    self.net.funcs.entry(f.name.clone()).or_insert(f);
                }
                let mut touched = promote;
                for d in staged.defs {
                    if !d.is_input {
                        touched.push(d.name.clone());
                    }
                    if self.net.lookup(&d.name).is_none() {
                        let deps = d.deps.iter().map(|n| self.net.lookup(n).unwrap()).collect();
                        let status = if d.is_input { Status::Input } else { Status::Proposed };
                        self.net.add_def(Def {
                            name: d.name, root: d.root, text: d.text, deps, agent: agent.clone(), status,
                            contracts: vec![],
                        });
                    }
                }
                for (subject, c, _) in staged.contracts {
                    let id = self.id(&subject)?;
                    let def = &mut self.net.defs[id as usize];
                    if !def.contracts.contains(&c) {
                        def.contracts.push(c);
                        if def.status != Status::Verified {
                            def.status = Status::Proposed;
                        }
                    }
                    touched.push(subject);
                }
                if mode == Mode::Prove {
                    for name in touched {
                        let id = self.id(&name)?;
                        self.net.defs[id as usize].status = Status::Verified;
                    }
                }
            }
            Record::Probe { agent, text, .. } => {
                let id = self.probes.len();
                self.probe_ids.insert(text.clone(), id);
                self.probes.push(Probe { id, text, agent, passed: None, evidence: String::new() });
            }
            Record::Answers { answers, .. } => {
                for a in answers {
                    let p = self.probes.get_mut(a.probe).ok_or_else(|| Error(format!("no probe {}", a.probe)))?;
                    (p.passed, p.evidence) = (Some(a.passed), a.evidence);
                }
            }
            Record::Test { results, .. } => {
                for r in results {
                    let id = self.id(&r.formula)?;
                    let d = &mut self.net.defs[id as usize];
                    if d.status != Status::Verified && d.contracts.len() == r.contracts {
                        d.status = if r.passed { Status::Passed } else { Status::Refuted };
                    }
                }
            }
        }
        Ok(())
    }

    pub fn id(&self, name: &str) -> Result<DefId> {
        self.net.lookup(name).ok_or_else(|| Error(format!("no formula named `{name}`")))
    }

    /// Append under the lock. The caller has just refreshed while holding it.
    fn write(&mut self, record: &Record) -> Result<()> {
        self.write_all(std::slice::from_ref(record))
    }

    fn write_all(&mut self, records: &[Record]) -> Result<()> {
        let mut lines = vec![];
        for r in records {
            serde_json::to_writer(&mut lines, r).unwrap();
            lines.push(b'\n');
        }
        // Cut off what a crashed writer may have left behind.
        self.file.set_len(self.offset)?;
        self.file.seek(SeekFrom::Start(self.offset))?;
        self.file.write_all(&lines)?;
        self.refresh()?;
        self.sync.written.store(self.offset, Ordering::Release);
        Ok(())
    }

    fn locked<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        lock::take(&self.file)?;
        let r = self.refresh().and_then(|_| f(self));
        lock::release(&self.file)?;
        r
    }

    /// Add formulas and contracts in one atomic batch.
    pub fn commit(&mut self, agent: &str, mode: Mode, source: &str) -> Result<Outcome> {
        transact(self, agent, mode, source, &[])
    }

    /// Turn proposals into verified formulas.
    pub fn promote(&mut self, agent: &str, names: &[String]) -> Result<Outcome> {
        transact(self, agent, Mode::Prove, "", names)
    }

    /// Everything that must hold for this batch to be accepted.
    fn plan(&mut self, mode: Mode, source: &str, promote: &[String]) -> Result<Pending> {
        let staged: Staged = parse(&mut self.net, source, self.config.min_runs)?;
        let net = &self.net;
        let new: HashMap<&str, &crate::parse::NewDef> = staged.defs.iter().map(|d| (d.name.as_str(), d)).collect();
        let status = |name: &str| net.lookup(name).map(|d| net.def(d).status);
        let is_input =
            |name: &str| status(name) == Some(Status::Input) || new.get(name).is_some_and(|d| d.is_input);

        let mut formulas: Vec<String> = vec![];
        let mut seen = HashSet::new();
        for p in promote {
            self.id(p)?;
        }
        let names = promote.iter().chain(staged.defs.iter().filter(|d| !d.is_input).map(|d| &d.name));
        for n in names.chain(staged.contracts.iter().map(|c| &c.0)) {
            if is_input(n) {
                return err(format!("`{n}` is an input: its distribution is an assumption and cannot be proven"));
            }
            if seen.insert(n.clone()) {
                formulas.push(n.clone());
            }
        }

        let functions: Vec<String> = staged.funcs.iter().map(|f| f.name.clone()).collect();
        // Checked here and not when loading, so that extending the language
        // cannot make an existing network unreadable.
        if let Some(f) = functions.iter().find(|f| is_builtin(f) && !net.funcs.contains_key(*f)) {
            return err(format!("`{f}` is built in"));
        }
        if let Some(d) = staged.defs.iter().find(|d| is_constant(&d.name) && net.lookup(&d.name).is_none()) {
            return err(format!("`{}` is a constant", d.name));
        }
        let mut changes = staged.defs.iter().any(|d| status(&d.name).is_none())
            || functions.iter().any(|f| !net.funcs.contains_key(f));
        for (subject, c, mentions) in &staged.contracts {
            let known = net.lookup(subject).is_some_and(|d| net.def(d).contracts.contains(c));
            if known {
                continue;
            }
            changes = true;
            if c.runs < self.config.min_runs {
                return err(format!(
                    "contract on `{subject}` asks for {} runs; this network needs at least {}",
                    c.runs, self.config.min_runs
                ));
            }
            // By name, since a loop count or index leaves no node behind.
            let mut seen: HashSet<&str> = mentions.iter().map(|m| m.as_str()).collect();
            let mut stack: Vec<&str> = seen.iter().copied().collect();
            while let Some(n) = stack.pop() {
                let deps: Vec<&str> = match (new.get(n), net.lookup(n)) {
                    (Some(d), _) => d.deps.iter().map(|d| d.as_str()).collect(),
                    (None, Some(id)) => net.def(id).deps.iter().map(|d| net.def(*d).name.as_str()).collect(),
                    _ => vec![],
                };
                stack.extend(deps.into_iter().filter(|d| seen.insert(d)));
            }
            if !seen.contains(subject.as_str()) {
                return err(format!("contract on `{subject}` does not involve `{subject}`: {}", c.text));
            }
            if mode == Mode::Propose && status(subject) == Some(Status::Verified) {
                return err(format!("`{subject}` is verified; a new contract on it must be proven"));
            }
        }

        let mut obligations = vec![];
        if mode == Mode::Prove {
            let solid = |n: &str| seen.contains(n) || is_input(n) || status(n).is_some_and(Status::is_solid);
            for name in &formulas {
                changes |= status(name) != Some(Status::Verified);
                let before = obligations.len();
                let mut deps: Vec<&str> = vec![];
                if let Some(id) = net.lookup(name) {
                    let d = net.def(id);
                    deps.extend(d.deps.iter().map(|i| net.def(*i).name.as_str()));
                    obligations.extend(d.contracts.iter().map(|c| (name.clone(), c.clone())));
                }
                if let Some(d) = new.get(name.as_str()) {
                    deps.extend(d.deps.iter().map(|s| s.as_str()));
                }
                for (_, c, _) in staged.contracts.iter().filter(|c| c.0 == *name) {
                    let o = (name.clone(), c.clone());
                    if !obligations[before..].contains(&o) {
                        obligations.push(o);
                    }
                }
                if obligations.len() == before {
                    return err(format!("`{name}` has no contract, so there is nothing to prove"));
                }
                if let Some(d) = deps.iter().find(|d| !solid(d)) {
                    return err(format!("`{name}` relies on `{d}`, which is not verified"));
                }
            }
        }
        let inputs = staged.defs.iter().filter(|d| d.is_input).map(|d| d.name.clone()).collect();
        Ok(Pending { formulas, functions, inputs, obligations, changes })
    }

    pub fn test(&mut self, agent: &str, names: &[String]) -> Result<Vec<Verdict>> {
        test(self, agent, names)
    }

    /// Add the standard functions this network does not have. Those it has stay
    /// as they are, even if a newer version of mathnet writes them differently.
    pub fn add_std(&mut self, agent: &str) -> Result<Vec<String>> {
        self.refresh()?;
        let missing = |l: &&str| {
            let name = l.strip_prefix("def ").and_then(|l| l.split('(').next());
            name.is_some_and(|n| !self.net.funcs.contains_key(n) && self.net.lookup(n).is_none())
        };
        let new: Vec<&str> = crate::STD.lines().filter(missing).collect();
        if new.is_empty() {
            return Ok(vec![]);
        }
        // functions claim nothing, so there is nothing to check
        Ok(self.commit(agent, Mode::Prove, &new.join("\n"))?.functions)
    }

    fn contracts(&self, ids: &[DefId]) -> Vec<(String, Contract)> {
        let defs = ids.iter().map(|&i| self.net.def(i));
        defs.flat_map(|d| d.contracts.iter().map(|c| (d.name.clone(), c.clone()))).collect()
    }

    /// Proposals that passed and rely only on verified formulas or each other.
    pub fn promotable(&self) -> Vec<String> {
        let mut ok: HashSet<DefId> = HashSet::new();
        for (i, d) in self.net.defs.iter().enumerate() {
            let solid = |x: &DefId| self.net.def(*x).status.is_solid() || ok.contains(x);
            if d.status == Status::Passed && d.deps.iter().all(solid) {
                ok.insert(i as DefId);
            }
        }
        let mut v: Vec<DefId> = ok.into_iter().collect();
        v.sort_unstable();
        v.into_iter().map(|i| self.net.def(i).name.clone()).collect()
    }

    /// Queue a probe for any worker. Asking the same thing again returns the
    /// existing probe, with its answer if there is one: definitions and the
    /// sample are fixed, so the answer cannot change.
    pub fn dispatch(&mut self, agent: &str, text: &str) -> Result<usize> {
        Ok(self.dispatch_all(agent, &[text])?[0])
    }

    /// Queue several probes with one write; if any is invalid, none are queued.
    pub fn dispatch_all(&mut self, agent: &str, texts: &[&str]) -> Result<Vec<usize>> {
        self.refresh()?;
        let texts: Vec<&str> = texts.iter().map(|t| t.trim()).collect();
        for t in &texts {
            if self.probe_ids.contains_key(*t) {
                continue;
            }
            let (runs, min) = (parse_probe(&mut self.net, t, self.config.min_runs)?.runs, self.config.min_runs);
            if runs < min {
                return err(format!("the probe asks for {runs} runs; this network needs at least {min}"));
            }
        }
        self.locked(|s| {
            let mut seen = HashSet::new();
            let new = texts.iter().filter(|t| !s.probe_ids.contains_key(**t) && seen.insert(**t));
            let new: Vec<Record> = new
                .map(|t| Record::Probe { agent: agent.into(), time: now(), text: t.to_string() })
                .collect();
            if !new.is_empty() {
                s.write_all(&new)?;
            }
            Ok(texts.iter().map(|t| s.probe_ids[*t]).collect())
        })
    }

    pub fn answer(&mut self, agent: &str, ids: &[usize]) -> Result<()> {
        answer(self, agent, ids)
    }

    pub fn work(&mut self, agent: &str, spread: u64) -> Result<Vec<usize>> {
        work(self, agent, spread)
    }
}

/// Add formulas and contracts, or promote proposals, in one atomic batch.
pub fn transact(
    store: &mut impl Access, agent: &str, mode: Mode, source: &str, promote: &[String],
) -> Result<Outcome> {
    let mut checked: HashMap<(String, Contract), Verdict> = HashMap::new();
    loop {
        let (mut todo, seed) = store.with(|s| {
            if mode == Mode::Propose && s.config.proven_only {
                return err("this network only accepts proven formulas");
            }
            s.refresh()?;
            Ok((s.plan(mode, source, promote)?.obligations, s.verify_seed()))
        })?;
        todo.retain(|o| !checked.contains_key(o));
        let verdicts = check(store, &todo, seed)?;
        checked.extend(todo.into_iter().zip(verdicts));
        if checked.values().any(|v| !v.passed) {
            let verdicts = checked.into_values().collect();
            return Ok(Outcome { accepted: false, formulas: vec![], functions: vec![], inputs: vec![], verdicts });
        }
        let commit = |s: &mut Store| {
            let p = s.plan(mode, source, promote)?;
            // Someone may have added a contract to a formula we are proving.
            let Some(evidence) =
                p.obligations.iter().map(|o| checked.get(o).cloned()).collect::<Option<Vec<_>>>()
            else {
                return Ok(None);
            };
            if p.changes {
                s.write(&Record::Commit {
                    agent: agent.into(),
                    time: now(),
                    mode,
                    source: source.into(),
                    promote: promote.to_vec(),
                    evidence: evidence.clone(),
                })?;
            }
            Ok(Some(Outcome { accepted: true, formulas: p.formulas, functions: p.functions, inputs: p.inputs, verdicts: evidence }))
        };
        // Even if nothing changed: a repeated commit may still be on its way to
        // the disk. Probes and tests can be worked out again, so they do not wait.
        let done = store.with(|s| -> Result<_> { Ok(s.locked(commit)?.map(|o| (o, s.sync.clone(), s.offset))) })?;
        if let Some((outcome, sync, offset)) = done {
            sync.wait(offset)?;
            return Ok(outcome);
        }
    }
}

/// Check the contracts of proposals and record the result for everyone.
/// With no names, tests every proposal that has contracts and no result yet.
pub fn test(store: &mut impl Access, agent: &str, names: &[String]) -> Result<Vec<Verdict>> {
    let (ids, contracts, seed) = store.with(|s| {
        s.refresh()?;
        let mut ids: Vec<DefId> = vec![];
        if names.is_empty() {
            let open = |d: &Def| d.status == Status::Proposed && !d.contracts.is_empty();
            ids.extend((0..s.net.defs.len() as u32).filter(|&i| open(s.net.def(i))));
        }
        for n in names {
            let id = s.id(n)?;
            if s.net.def(id).contracts.is_empty() {
                return err(format!("`{n}` has no contracts to test"));
            }
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        // remember how many contracts were tested: more may arrive meanwhile
        let counted: Vec<(DefId, usize)> = ids.iter().map(|&i| (i, s.net.def(i).contracts.len())).collect();
        Ok((counted, s.contracts(&ids), s.verify_seed()))
    })?;
    let verdicts = check(store, &contracts, seed)?;
    let failed: HashSet<&str> = verdicts.iter().filter(|v| !v.passed).map(|v| v.formula.as_str()).collect();
    store.with(|s| {
        s.locked(|s| {
            let results: Vec<TestResult> = ids
                .iter()
                .map(|&(i, contracts)| (s.net.def(i), contracts))
                .filter(|(d, _)| d.status != Status::Verified)
                .map(|(d, contracts)| TestResult {
                    formula: d.name.clone(),
                    contracts,
                    passed: !failed.contains(d.name.as_str()),
                })
                .collect();
            if results.is_empty() { Ok(()) } else { s.write(&Record::Test { agent: agent.into(), time: now(), results }) }
        })
    })?;
    Ok(verdicts)
}

/// Re-check everything verified with another seed, recording nothing.
pub fn audit(store: &mut impl Access, seed: u64) -> Result<Vec<Verdict>> {
    let contracts = store.with(|s| {
        let n = s.net.defs.len() as DefId;
        let ids: Vec<DefId> = (0..n).filter(|&i| s.net.def(i).status == Status::Verified).collect();
        s.contracts(&ids)
    });
    check(store, &contracts, seed)
}

/// Run these probes and record the answers.
pub fn answer(store: &mut impl Access, agent: &str, ids: &[usize]) -> Result<()> {
    let (open, seed) = store.with(|s| -> Result<_> {
        let mut open = vec![];
        for &id in ids {
            let p = s.probes.get(id).ok_or_else(|| Error(format!("no probe {id}")))?;
            if p.passed.is_none() {
                let text = p.text.clone();
                open.push((id.to_string(), parse_probe(&mut s.net, &text, s.config.min_runs)?));
            }
        }
        Ok((open, s.probe_seed()))
    })?;
    if open.is_empty() {
        return Ok(());
    }
    let verdicts = check(store, &open, seed)?;
    store.with(|s| {
        s.locked(|s| {
            // someone else may have been quicker
            let answers: Vec<Answer> = verdicts
                .into_iter()
                .map(|v| Answer { probe: v.formula.parse().unwrap(), passed: v.passed, evidence: v.evidence })
                .filter(|a| s.probes[a.probe].passed.is_none())
                .collect();
            if answers.is_empty() { Ok(()) } else { s.write(&Record::Answers { agent: agent.into(), time: now(), answers }) }
        })
    })
}

/// Take some open probes and answer them. Workers start at different places
/// in the queue (`spread`) so they rarely repeat each other; if they do, the
/// answer is the same. Returns the probes answered, empty when none are open.
pub fn work(store: &mut impl Access, agent: &str, spread: u64) -> Result<Vec<usize>> {
    let mut open: Vec<usize> = store.with(|s| -> Result<_> {
        s.refresh()?;
        Ok(s.probes.iter().filter(|p| p.passed.is_none()).map(|p| p.id).collect())
    })?;
    open.sort_by_key(|&id| mix(spread ^ id as u64));
    open.truncate(32);
    answer(store, agent, &open)?;
    Ok(open)
}
