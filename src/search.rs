//! Finds a value for one formula, by probing many. Nothing is recorded: the
//! result only counts once it is proven, on a sample the search has not seen.
use crate::net::*;
use crate::parse::{Tok, conditions, grid, lex, mentions, parse_probe, rename};
use crate::store::Access;
use crate::verify::{Claim, Contract, Estimate, Stat, score, slack_node};
use crate::{Error, Result, err};
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Goal {
    Smallest,
    Largest,
    Minimize,
    Maximize,
}

struct Dim {
    name: String,
    lo: f64,
    hi: f64,
    step: Option<f64>,
}

/// `[smallest|largest] NAME in LO..HI [step S], ... where|minimizing|maximizing REST`
struct Query {
    goal: Goal,
    dims: Vec<Dim>,
    /// the claim, or the statistic to optimize
    claim: String,
    /// further conditions
    with: Option<String>,
    /// `over N`, or empty
    over: String,
}

pub struct Found {
    pub goal: Goal,
    pub found: Option<Vec<(String, f64)>>,
    pub evidence: String,
    /// the statistic as things are now
    pub current: Option<String>,
    pub steps: Vec<f64>,
    pub tried: usize,
    pub notes: Vec<String>,
    /// statements that add the result to the network, if asked for
    pub source: Option<String>,
}

const SHAPE: &str = "a search looks like `smallest n in 1..50 where CLAIM` or `rate in 0..1 minimizing E(loss)`; several: `smallest n in 1..50, rate in 0..1 where CLAIM`";

impl Query {
    fn parse(src: &str) -> Result<Query> {
        let toks = lex(src)?;
        let mut i = 0;
        let bad = || Error(SHAPE.into());
        let word = |i: usize| match &toks[i.min(toks.len() - 1)].tok {
            Tok::Id(s) => s.as_str(),
            _ => "",
        };
        let extreme = match (word(0), word(1)) {
            // unless it is the name of the formula
            ("smallest", w) if w != "in" => Some(Goal::Smallest),
            ("largest", w) if w != "in" => Some(Goal::Largest),
            _ => None,
        };
        i += extreme.is_some() as usize;
        let number = |i: &mut usize| {
            let neg = toks[*i].tok == Tok::Sym("-");
            *i += neg as usize;
            let Tok::Num(x) = toks[*i].tok else { return Err(bad()) };
            *i += 1;
            Ok(if neg { -x } else { x })
        };
        let mut dims: Vec<Dim> = vec![];
        loop {
            let name = word(i).to_string();
            if name.is_empty() || word(i + 1) != "in" {
                return Err(bad());
            }
            if dims.iter().any(|d| d.name == name) {
                return err(format!("`{name}` is given twice"));
            }
            i += 2;
            let lo = number(&mut i)?;
            if toks[i].tok != Tok::Sym("..") {
                return Err(bad());
            }
            i += 1;
            let hi = number(&mut i)?;
            let mut step = None;
            if word(i) == "step" {
                i += 1;
                step = Some(number(&mut i)?);
            }
            if !(lo < hi) || step.is_some_and(|s| !(s > 0.0 && s <= hi - lo)) {
                return err("a range must go up, with a positive step that fits in it");
            }
            dims.push(Dim { name, lo, hi, step });
            if toks[i].tok != Tok::Sym(",") {
                break;
            }
            i += 1;
        }
        if dims.len() > 6 {
            return err("a search can vary at most 6 formulas");
        }
        let goal = match (extreme, word(i)) {
            (Some(g), "where") => g,
            (None, "minimizing") => Goal::Minimize,
            (None, "maximizing") => Goal::Maximize,
            (None, "where") => return err("say `smallest` or `largest` before the name"),
            _ => return Err(bad()),
        };
        // split REST at the top-level `with` and `over`
        let start = toks[i].end;
        let (mut nest, mut with, mut over) = (0, None, None);
        for t in &toks[i + 1..] {
            match &t.tok {
                Tok::Sym("(" | "[") => nest += 1,
                Tok::Sym(")" | "]") => nest -= 1,
                Tok::Id(w) if nest == 0 && w == "with" && with.is_none() => with = Some((t.start, t.end)),
                Tok::Id(w) if nest == 0 && w == "over" && over.is_none() => over = Some(t.start),
                _ => {}
            }
        }
        let end = over.unwrap_or(src.len());
        let claim_end = with.map_or(end, |w| w.0);
        if claim_end < start || with.is_some_and(|w| w.1 > end) {
            return Err(bad());
        }
        let claim = src[start..claim_end].trim().to_string();
        let is_stat = ["P", "E", "SD"].iter().any(|s| claim.strip_prefix(s).is_some_and(|r| r.trim_start().starts_with('(')));
        if matches!(goal, Goal::Minimize | Goal::Maximize) && !(is_stat && claim.ends_with(')')) {
            return err("minimizing and maximizing need one P(...), E(...) or SD(...)");
        }
        Ok(Query {
            goal, dims, claim,
            with: with.map(|w| src[w.1..end].trim().to_string()),
            over: src[end..].trim().to_string(),
        })
    }

    fn optimizes(&self) -> bool {
        matches!(self.goal, Goal::Minimize | Goal::Maximize)
    }

    /// The probe for some values, or for the network as it is.
    fn probe(&self, at: Option<&[f64]>) -> String {
        let bound = if self.optimizes() { " < 0" } else { "" };
        let given = at.map(|at| given(&self.dims, at));
        let with: Vec<String> = given.into_iter().chain(self.with.clone()).collect();
        let with = if with.is_empty() { String::new() } else { format!(" with {}", with.join(", ")) };
        format!("{}{bound}{with} {}", self.claim, self.over)
    }
}

fn given(dims: &[Dim], at: &[f64]) -> String {
    dims.iter().zip(at).map(|(d, x)| format!("{} = {x}", d.name)).collect::<Vec<_>>().join(", ")
}

/// What one combination of values gave.
#[derive(Clone)]
struct Point {
    holds: bool,
    /// higher is better, whatever the goal
    score: f64,
    stat: Option<Estimate>,
    evidence: String,
}

/// Position on the grid, one number per searched formula.
type At = Vec<u64>;

struct Searcher<'a, S: Access> {
    store: &'a mut S,
    q: &'a Query,
    steps: Vec<f64>,
    /// last position in each direction
    last: Vec<u64>,
    tried: usize,
}

pub fn search(store: &mut impl Access, query: &str, commit_as: Option<&str>) -> Result<Found> {
    let q = Query::parse(query)?;
    if commit_as.is_some() && q.with.is_some() {
        return err("--commit-as cannot be combined with `with`: a contract has to hold without extra conditions");
    }
    let steps: Vec<f64> = store.with(|s| {
        s.refresh()?;
        q.dims
            .iter()
            .map(|d| {
                let root = s.net.def(s.id(&d.name)?).root;
                let ty = s.net.ty(root);
                if ty.kind != Kind::Real || !ty.is_scalar() {
                    return err(format!("can only search single numbers, but `{}` is {ty}", d.name));
                }
                let whole = d.lo.fract() == 0.0
                    && d.hi.fract() == 0.0
                    && match s.net.op(root) {
                        Op::Const(c) => s.net.const_data(c)[0].fract() == 0.0,
                        Op::Input(i) => matches!(s.net.input_data(i).dist, Dist::Integer(..)),
                        _ => false,
                    };
                Ok(d.step.unwrap_or(if whole { 1.0 } else { (d.hi - d.lo) / 1000.0 }))
            })
            .collect::<Result<_>>()
    })?;
    let last: Vec<f64> = q.dims.iter().zip(&steps).map(|(d, s)| ((d.hi - d.lo) / s + 1e-9).floor()).collect();
    if last.iter().any(|l| *l > 1e12) {
        return err("the step is too small for this range");
    }
    let last = last.into_iter().map(|l| l as u64).collect();
    let mut s = Searcher { store, q: &q, steps, last, tried: 0 };
    let mut notes = vec![];
    let found = match (q.dims.len(), q.optimizes()) {
        (1, _) => s.line(&mut notes)?,
        (_, true) => Some(s.explore(None, &[], true)?),
        (_, false) => s.extreme(&mut notes)?,
    };
    // an optimum has to be defined, a boundary has to hold
    let found = found.filter(|(_, p)| if q.optimizes() { p.stat.is_some() } else { p.holds });

    if let Some((at, _)) = &found {
        for (i, d) in q.dims.iter().enumerate() {
            let at_end = (at[i] == 0 && q.goal != Goal::Largest) || (at[i] == s.last[i] && q.goal != Goal::Smallest);
            if at_end && (i == 0 || q.optimizes()) {
                notes.push(format!("{} is at the end of the range; a better value may lie beyond it", d.name));
            }
        }
    }
    let current = if q.optimizes() { s.try_all(&[q.probe(None)], None)?.pop() } else { None };
    let source = match (commit_as, &found) {
        (Some(prefix), Some((at, _))) => {
            let now = current.as_ref().and_then(|p| p.stat);
            let at = s.values(at);
            Some(s.store.with(|s| successor(&mut s.net, &q, &at, prefix, now))?)
        }
        _ => None,
    };
    Ok(Found {
        goal: q.goal,
        evidence: found.as_ref().map_or(String::new(), |f| f.1.evidence.clone()),
        found: found.map(|(at, _)| q.dims.iter().map(|d| d.name.clone()).zip(s.values(&at)).collect()),
        current: current.map(|p| p.evidence),
        steps: s.steps,
        tried: s.tried,
        notes,
        source,
    })
}

impl<S: Access> Searcher<'_, S> {
    fn values(&self, at: &[u64]) -> Vec<f64> {
        let dims = self.q.dims.iter().zip(&self.steps);
        dims.zip(at).map(|((d, step), k)| grid(d.lo, *step, *k as f64)).collect()
    }

    fn at_all(&mut self, at: &[At], runs: Option<usize>) -> Result<Vec<Point>> {
        self.tried += at.len();
        let probes: Vec<String> = at.iter().map(|a| self.q.probe(Some(&self.values(a)))).collect();
        self.try_all(&probes, runs)
    }

    /// `runs` replaces what the query asks for, for a quick look.
    fn try_all(&mut self, probes: &[String], runs: Option<usize>) -> Result<Vec<Point>> {
        let mut out = vec![];
        for probes in probes.chunks(64) {
            let (claims, slacks, seed) = self.store.with(|s| {
                let min = s.config.min_runs;
                let mut claims =
                    probes.iter().map(|p| parse_probe(&mut s.net, p, min)).collect::<Result<Vec<Contract>>>()?;
                if let Some(c) = claims.iter().find(|c| c.runs < min) {
                    return err(format!("the search asks for {} runs; this network needs at least {min}", c.runs));
                }
                if let Some(r) = runs {
                    claims.iter_mut().for_each(|c| c.runs = c.runs.min(r));
                }
                let slack = |c: &Contract| if matches!(c.claim, Claim::Always | Claim::Stat(Stat::P, ..)) { slack_node(&mut s.net, c.root) } else { None };
                let slacks: Vec<Option<NodeId>> = claims.iter().map(slack).collect();
                Ok((claims, slacks, s.probe_seed()))
            })?;
            for p in score(self.store, &claims, &slacks, seed)? {
                let show = |e: Option<Estimate>| match e {
                    Some(e) => format!("{:.6} in [{:.6}, {:.6}]", e.value, e.lo, e.hi),
                    None => "undefined".into(),
                };
                let value = p.stat.map_or(f64::NEG_INFINITY, |e| e.value + p.hint);
                out.push(Point {
                    holds: p.passed,
                    score: match self.q.goal {
                        Goal::Minimize if p.stat.is_some() => -value,
                        Goal::Minimize | Goal::Maximize => value,
                        _ => p.slack,
                    },
                    evidence: if self.q.optimizes() { show(p.stat) } else { p.evidence },
                    stat: p.stat,
                });
            }
        }
        Ok(out)
    }

    /// One formula: scan its range, then close in.
    fn line(&mut self, notes: &mut Vec<String>) -> Result<Option<(At, Point)>> {
        let goal = self.q.goal;
        let last = self.last[0];
        let mut seen: BTreeMap<u64, Point> = BTreeMap::new();
        let mut todo = between(0, last, 19);
        todo.extend([0, last]);
        while !todo.is_empty() {
            todo.sort_unstable();
            todo.dedup();
            let at: Vec<At> = todo.iter().map(|k| vec![*k]).collect();
            seen.extend(todo.iter().copied().zip(self.at_all(&at, None)?));
            // close in on the best so far
            todo = vec![];
            if let Some(k) = best(goal, &seen) {
                let below = seen.range(..k).next_back().map(|x| *x.0);
                let above = seen.range(k + 1..).next().map(|x| *x.0);
                if goal != Goal::Largest {
                    todo.extend(below.map(|b| between(b, k, 7)).unwrap_or_default());
                }
                if goal != Goal::Smallest {
                    todo.extend(above.map(|a| between(k, a, 7)).unwrap_or_default());
                }
            }
        }
        if !self.q.optimizes() {
            let states: Vec<(u64, bool)> = seen.iter().map(|(k, p)| (*k, p.holds)).collect();
            let at = |k: u64| self.values(&[k])[0];
            let flips: Vec<String> = states
                .windows(2)
                .filter(|w| w[0].1 != w[1].1)
                .map(|w| format!("{} between {} and {}", if w[1].1 { "starts" } else { "stops" }, at(w[0].0), at(w[1].0)))
                .collect();
            if flips.len() > 1 {
                notes.push(format!("the claim changes more than once: {}", flips.join(", ")));
            }
        }
        Ok(best(goal, &seen).map(|k| (vec![k], seen[&k].clone())))
    }

    /// The smallest (or largest) value of the first formula for which some
    /// values of the others make the claim hold.
    fn extreme(&mut self, notes: &mut Vec<String>) -> Result<Option<(At, Point)>> {
        let last = self.last[0];
        // count from the end we want to get close to
        let flip = |k: u64, goal: Goal| if goal == Goal::Smallest { k } else { last - k };
        let goal = self.q.goal;
        let mut hints: Vec<At> = vec![];
        let (mut fails, mut holds) = (None, None);
        // the easy end first, then a few in between if even that fails
        for k in std::iter::once(last).chain(between(0, last, 7).into_iter().rev()) {
            let (at, p) = self.explore(Some(flip(k, goal)), &hints, false)?;
            hints.push(at.clone());
            if p.holds {
                holds = Some((k, at, p));
                break;
            }
        }
        let Some(mut found) = holds else { return Ok(None) };
        while found.0 > 0 && fails != Some(found.0 - 1) {
            let k = fails.map_or(0, |f: u64| f + 1).midpoint(found.0 - 1);
            let (at, p) = self.explore(Some(flip(k, goal)), &hints, false)?;
            hints.push(at.clone());
            if p.holds {
                found = (k, at, p);
            } else {
                fails = Some(k);
            }
        }
        let name = &self.q.dims[0].name;
        if let Some(f) = fails {
            let f = self.values(&[flip(f, goal)])[0];
            notes.push(format!("found nothing that works at {name} = {f}, and assumed the same beyond it"));
        }
        Ok(Some((found.1, found.2)))
    }

    /// Look for the best combination, optionally with the first formula fixed:
    /// spread out, then narrow down around the best few. Most of it uses few
    /// runs; the best candidates get the full number.
    fn explore(&mut self, first: Option<u64>, hints: &[At], polish: bool) -> Result<(At, Point)> {
        const ROUNDS: i32 = 6;
        let free: Vec<usize> = (first.is_some() as usize..self.last.len()).collect();
        let d = free.len();
        let fix = |mut a: At| {
            if let Some(k) = first {
                a[0] = k;
            }
            a
        };
        // an evenly spread sequence in d dimensions (Roberts)
        let g = (0..50).fold(1.5f64, |g, _| (1.0 + g).powf(1.0 / (d as f64 + 1.0)));
        let mut count = 0;
        let mut spread = |center: &[f64], width: f64, last: &[u64]| -> At {
            count += 1;
            let mut a = vec![0; last.len()];
            for (j, &i) in free.iter().enumerate() {
                let u = (0.5 + count as f64 * g.powi(-(j as i32 + 1))).fract();
                let x = (center[i] + (2.0 * u - 1.0) * width).clamp(0.0, 1.0);
                a[i] = (x * last[i] as f64).round() as u64;
            }
            a
        };
        let last = self.last.clone();
        let mut seen: BTreeMap<At, Point> = BTreeMap::new();
        let mut todo: Vec<At> = hints.iter().rev().take(4).cloned().collect();
        todo.extend((0..32 * d).map(|_| spread(&vec![0.5; last.len()], 0.5, &last)));
        for round in 0..=ROUNDS {
            let mut new: Vec<At> = todo.drain(..).map(fix).filter(|a| !seen.contains_key(a)).collect();
            new.sort();
            new.dedup();
            let points = self.at_all(&new, Some(2000))?;
            seen.extend(new.into_iter().zip(points));
            for at in top(&seen, 3) {
                let c: Vec<f64> = at.iter().zip(&last).map(|(a, l)| *a as f64 / (*l).max(1) as f64).collect();
                todo.extend((0..6 * d).map(|_| spread(&c, 0.25 * 0.5f64.powi(round), &last)));
            }
        }
        let finalists = top(&seen, 8);
        let points = self.at_all(&finalists, None)?;
        let mut full: BTreeMap<At, Point> = finalists.into_iter().zip(points).collect();
        let mut here = top(&full, 1).remove(0);
        // walk downhill with all runs, in shrinking strides
        let mut stride = if polish { 64 } else { 0 };
        while stride > 0 {
            let mut near = vec![];
            for i in 0..last.len() {
                let by = (last[i] / (4 * 256 / (stride * 4).min(1024))).max(1);
                for to in [here[i].checked_sub(by), here[i].checked_add(by).filter(|x| *x <= last[i])].into_iter().flatten() {
                    let mut a = here.clone();
                    a[i] = to;
                    if !full.contains_key(&a) && !near.contains(&a) {
                        near.push(a);
                    }
                }
            }
            let points = self.at_all(&near, None)?;
            full.extend(near.into_iter().zip(points));
            let better = top(&full, 1).remove(0);
            if better == here {
                stride /= 4;
            }
            here = better;
        }
        // a claim that holds beats one that nearly does
        let best = full.iter().filter(|p| p.1.holds).map(|p| p.0.clone()).max_by(|a, b| full[a].score.total_cmp(&full[b].score));
        let here = if self.q.optimizes() { here } else { best.unwrap_or(here) };
        let p = full.remove(&here).unwrap();
        Ok((here, p))
    }
}

fn top(seen: &BTreeMap<At, Point>, n: usize) -> Vec<At> {
    let mut v: Vec<(&At, f64)> = seen.iter().map(|(a, p)| (a, p.score)).collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    v.into_iter().take(n).map(|x| x.0.clone()).collect()
}

/// Up to `n` values spread evenly strictly between two others.
fn between(a: u64, b: u64, n: u64) -> Vec<u64> {
    let gap = b - a;
    let n = n.min(gap.saturating_sub(1));
    (1..=n).map(|i| a + (gap as u128 * i as u128 / (n as u128 + 1)) as u64).collect()
}

fn best(goal: Goal, seen: &BTreeMap<u64, Point>) -> Option<u64> {
    match goal {
        Goal::Smallest => seen.iter().find(|x| x.1.holds).map(|x| *x.0),
        Goal::Largest => seen.iter().rev().find(|x| x.1.holds).map(|x| *x.0),
        _ => {
            let stats = seen.iter().filter(|x| x.1.stat.is_some());
            stats.reduce(|a, b| if b.1.score > a.1.score { b } else { a }).map(|x| *x.0)
        }
    }
}

/// Statements for a new version of everything between the searched formula and
/// the claim. Each new formula carries the claim, and the contracts already
/// verified for the one it is based on.
fn successor(net: &mut Net, q: &Query, at: &[f64], prefix: &str, now: Option<Estimate>) -> Result<String> {
    let claim = if q.optimizes() { format!("{} < 0", q.claim) } else { q.claim.clone() };
    let around = mentions(net, &claim)?;
    let changed = conditions(net, &around, &given(&q.dims, at))?;
    let mut ids: Vec<DefId> = changed.nodes.keys().map(|n| net.lookup(n).unwrap()).collect();
    ids.sort_unstable();
    let to: HashMap<String, String> =
        changed.nodes.keys().map(|n| (n.clone(), format!("{prefix}.{n}"))).collect();

    let claim = rename(net, &claim, true, &to)?;
    let claim = if q.optimizes() {
        let new = claim.strip_suffix(" < 0").unwrap();
        let inner = |c: &str| c[c.find('(').unwrap() + 1..c.len() - 1].to_string();
        let (new_in, old_in) = (inner(new), inner(&q.claim));
        let sign = if q.goal == Goal::Minimize { "<" } else { ">" };
        // compare both versions run by run, which cancels most of the noise
        match q.claim.as_bytes()[0] {
            b'E' => format!("E(({new_in}) - ({old_in})) {sign} 0"),
            b'P' => format!("E(num({new_in}) - num({old_in})) {sign} 0"),
            _ => {
                let Some(now) = now else {
                    return err("the current version is undefined, so there is nothing to compare with");
                };
                format!("{new} {sign} {}", if q.goal == Goal::Minimize { now.lo } else { now.hi })
            }
        }
    } else {
        claim
    };
    let claim = format!("{claim} {}", q.over);

    let mut lines = vec![];
    let mut contracts = vec![];
    for id in ids {
        let d = net.def(id).clone();
        let new = &to[&d.name];
        let searched = q.dims.iter().position(|s| s.name == d.name);
        let text = match searched {
            Some(i) => format!("{}", at[i]),
            None => rename(net, &d.text, false, &to)?,
        };
        lines.push(format!("let {new} = {text}"));
        contracts.push(format!("contract {new}: {}", claim.trim()));
        // its own contracts describe the old value, e.g. `rate == 0.3`
        if d.status == Status::Verified && searched.is_none() {
            for c in &d.contracts {
                contracts.push(format!("contract {new}: {}", rename(net, &c.text, true, &to)?));
            }
        }
    }
    let mut seen = std::collections::HashSet::new();
    contracts.retain(|c: &String| seen.insert(c.clone()));
    lines.extend(contracts);
    Ok(lines.join("\n"))
}
