//! Contracts: claims about a formula, checked by sampling.
//!
//! Passing is statistical evidence under the declared input distributions, not
//! a symbolic proof. Bounds on P, E and SD must hold with ~99.5% confidence,
//! not merely in the observed sample.
use crate::Result;
use crate::eval::{compile, mean_sd};
use crate::net::{Bin, Net, NodeId, Op, Red};
use crate::store::Access;
use std::hash::Hash;

const Z: f64 = 2.576;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Stat {
    P,
    E,
    SD,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Cmp {
    Lt,
    Le,
    Gt,
    Ge,
}

/// Hashable so a commit can remember what it has already checked.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Claim {
    /// true in every run
    Always,
    /// the bound is stored as bits
    Stat(Stat, Cmp, u64),
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Contract {
    pub root: NodeId,
    pub claim: Claim,
    pub runs: usize,
    pub text: String,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Verdict {
    pub formula: String,
    pub contract: String,
    pub passed: bool,
    pub evidence: String,
}

/// Sample every contract's expression and hand over the values.
fn each(store: &mut impl Access, contracts: &[&Contract], seed: u64, mut f: impl FnMut(usize, &[f64])) -> Result<()> {
    let mut order: Vec<usize> = (0..contracts.len()).collect();
    order.sort_by_key(|&i| contracts[i].runs);
    // Contracts with equal run counts share one pass; batches bound the memory.
    for group in order.chunk_by(|&a, &b| contracts[a].runs == contracts[b].runs) {
        for batch in group.chunks(128) {
            let roots: Vec<NodeId> = batch.iter().map(|&i| contracts[i].root).collect();
            let runs = contracts[batch[0]].runs;
            let values = store.with(|s| compile(&s.net, &roots, runs, seed)).run()?;
            batch.iter().zip(values).for_each(|(&i, v)| f(i, &v));
        }
    }
    Ok(())
}

pub fn check(store: &mut impl Access, contracts: &[(String, Contract)], seed: u64) -> Result<Vec<Verdict>> {
    let mut out: Vec<Option<Verdict>> = vec![None; contracts.len()];
    each(store, &contracts.iter().map(|c| &c.1).collect::<Vec<_>>(), seed, |i, v| {
        let (formula, c) = &contracts[i];
        let (passed, evidence) = judge(c.claim, v);
        out[i] = Some(Verdict { formula: formula.clone(), contract: c.text.clone(), passed, evidence });
    })?;
    Ok(out.into_iter().map(|v| v.unwrap()).collect())
}

/// A statistic with its confidence interval.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Estimate {
    pub value: f64,
    pub lo: f64,
    pub hi: f64,
}

/// How a claim did, with something to compare near misses by.
pub struct Scored {
    pub passed: bool,
    pub evidence: String,
    /// for P, E and SD, unless ever undefined
    pub stat: Option<Estimate>,
    /// distance to the bound, positive when it holds
    pub slack: f64,
    /// For P(a < b) and the like: a tiny number that grows with b - a. It gives a
    /// search a direction where the probability itself is stuck at 0 or 1.
    pub hint: f64,
}

/// `slacks[i]`, if given, is how far the condition of claim `i` is from failing.
pub fn score(
    store: &mut impl Access, claims: &[Contract], slacks: &[Option<NodeId>], seed: u64,
) -> Result<Vec<Scored>> {
    let extra: Vec<(usize, Contract)> = slacks
        .iter()
        .enumerate()
        .filter_map(|(i, n)| Some((i, Contract { root: (*n)?, ..claims[i].clone() })))
        .collect();
    let all: Vec<&Contract> = claims.iter().chain(extra.iter().map(|e| &e.1)).collect();
    let mut out: Vec<Option<Scored>> = claims.iter().map(|_| None).collect();
    let mut worst = vec![None; claims.len()];
    each(store, &all, seed, |i, v| {
        if i >= claims.len() {
            let k = extra[i - claims.len()].0;
            if claims[k].claim != Claim::Always {
                let known: Vec<f64> = v.iter().copied().filter(|x| !x.is_nan()).collect();
                let mean = if known.is_empty() { f64::NEG_INFINITY } else { mean_sd(&known).0 };
                worst[k] = Some(1e-6 * mean.atan());
                return;
            }
            let least = v.iter().fold(f64::INFINITY, |m, x| if x.is_nan() { f64::NEG_INFINITY } else { m.min(*x) });
            worst[k] = Some(least);
            return;
        }
        let (passed, evidence) = judge(claims[i].claim, v);
        let (stat, slack) = match claims[i].claim {
            Claim::Always => (None, v.iter().filter(|x| **x == 1.0).count() as f64 / v.len() as f64 - 1.0),
            Claim::Stat(..) if v.iter().any(|x| x.is_nan()) => (None, f64::NEG_INFINITY),
            Claim::Stat(stat, cmp, bound) => {
                let (e, bound) = (estimate(stat, v), f64::from_bits(bound));
                let up = matches!(cmp, Cmp::Gt | Cmp::Ge);
                (Some(e), if up { e.lo - bound } else { bound - e.hi })
            }
        };
        out[i] = Some(Scored { passed, evidence, stat, slack, hint: 0.0 });
    })?;
    let out = out.into_iter().zip(worst).zip(claims).map(|((s, w), c)| {
        let mut s = s.unwrap();
        match (c.claim, w) {
            (Claim::Always, Some(w)) => s.slack = w,
            (Claim::Stat(_, cmp, _), Some(w)) => {
                s.hint = w;
                s.slack += if matches!(cmp, Cmp::Gt | Cmp::Ge) { w } else { -w };
            }
            _ => {}
        }
        s
    });
    Ok(out.collect())
}

/// For `always a < b` and the like, a number that is positive while it holds.
pub fn slack_node(net: &mut Net, root: NodeId) -> Option<NodeId> {
    let args = net.args(root).to_vec();
    let made = match net.op(root) {
        Op::Bin(Bin::Lt | Bin::Le) => net.node(Op::Bin(Bin::Sub), &[args[1], args[0]]),
        Op::Bin(Bin::Gt | Bin::Ge) => net.node(Op::Bin(Bin::Sub), &args),
        Op::Bin(Bin::And) => {
            let both = [slack_node(net, args[0])?, slack_node(net, args[1])?];
            net.node(Op::Bin(Bin::Min), &both)
        }
        Op::Red(Red::All) => {
            let inner = slack_node(net, args[0])?;
            net.node(Op::Red(Red::Min), &[inner])
        }
        _ => return None,
    };
    let n = made.ok()?;
    if net.ty(n).is_scalar() { Some(n) } else { net.node(Op::Red(Red::Min), &[n]).ok() }
}

fn estimate(stat: Stat, v: &[f64]) -> Estimate {
    let n = v.len() as f64;
    let undefined = v.iter().filter(|x| x.is_nan()).count();
    let (value, lo, hi) = match stat {
        Stat::P => {
            let yes = v.iter().filter(|x| **x == 1.0).count() as f64;
            let wilson = |k: f64| {
                let (p, z2) = (k / n, Z * Z);
                let mid = p + z2 / (2.0 * n);
                let half = Z * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt();
                ((mid - half) / (1.0 + z2 / n), (mid + half) / (1.0 + z2 / n))
            };
            // undefined runs count against the claim, whichever way it points
            (yes / n, wilson(yes).0, wilson(yes + undefined as f64).1)
        }
        Stat::E => {
            let (m, sd) = mean_sd(v);
            let se = sd / n.sqrt();
            (m, m - Z * se, m + Z * se)
        }
        Stat::SD => {
            let (m, sd) = mean_sd(v);
            let m4 = v.iter().map(|x| (x - m).powi(4)).sum::<f64>() / n;
            let se = if sd > 0.0 { ((m4 - sd.powi(4)).max(0.0) / n).sqrt() / (2.0 * sd) } else { 0.0 };
            (sd, sd - Z * se, sd + Z * se)
        }
    };
    Estimate { value, lo, hi }
}

/// Does a claim hold for these values, one per run? With the evidence.
pub fn judge(claim: Claim, v: &[f64]) -> (bool, String) {
    let n = v.len() as f64;
    let undefined = v.iter().filter(|x| x.is_nan()).count();
    let undef = if undefined > 0 { format!(", {undefined} undefined") } else { String::new() };
    let (stat, cmp, bound) = match claim {
        Claim::Always => {
            let bad = v.iter().filter(|x| **x != 1.0).count();
            if bad == 0 {
                // 99% upper bound on the failure rate after zero failures
                let rate = 1.0 - 0.01f64.powf(1.0 / n);
                return (true, format!("held in all {n} runs (failure rate < {rate:.1e} at 99% confidence)"));
            }
            let first = v.iter().position(|x| *x != 1.0).unwrap();
            return (false, format!("failed in {bad} of {n} runs{undef}, first at run {first}"));
        }
        Claim::Stat(s, c, b) => (s, c, f64::from_bits(b)),
    };
    if undefined > 0 && stat != Stat::P {
        return (false, format!("undefined in {undefined} of {n} runs"));
    }
    let Estimate { value: observed, lo, hi } = estimate(stat, v);
    let passed = match cmp {
        Cmp::Gt => lo > bound,
        Cmp::Ge => lo >= bound,
        Cmp::Lt => hi < bound,
        Cmp::Le => hi <= bound,
    };
    (passed, format!("{stat:?} = {observed:.6} in [{lo:.6}, {hi:.6}] over {n} runs{undef}"))
}
