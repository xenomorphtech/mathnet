//! Sampling: runs the cone of some nodes many times with random inputs.
//!
//! Each random draw is a pure function of (seed, input name, run, element), so
//! results do not depend on thread count, chunking, or what else is in the net.
//!
//! A chunk of runs is computed at a time, one operation after another. Values
//! are laid out element by element, each for all runs of the chunk, so that
//! every operation, small matrix products included, is a loop over runs that
//! the compiler can vectorize.
//!
//! An undefined result (1/0, ln(-1), overflow, singular inverse) is NaN, and it
//! propagates through comparisons and logic as "unknown" rather than turning
//! into true or false. `false and unknown` is false; `select` only looks at the
//! side it picks.
use crate::cache::{self, Key};
use crate::net::*;
use crate::special::*;
use crate::vmath;
use crate::{Result, err};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const NAN: f64 = f64::NAN;

#[inline(always)]
pub fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

/// FNV-1a: must stay stable, since recorded results depend on it.
pub fn stable_hash(s: &str) -> u64 {
    s.bytes().fold(0xcbf29ce484222325, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

/// Uniform in [0, 1).
#[inline(always)]
fn unit(z: u64) -> f64 {
    // The same as (z >> 11) / 2^53, but in two halves placed directly in the
    // digits of a float, since AVX2 cannot convert 64-bit integers.
    let hi = f64::from_bits((z >> 32) | 0x4330 << 48) - 4503599627370496.0;
    let lo = f64::from_bits(((z >> 11) & 0x1fffff) | 0x4330 << 48) - 4503599627370496.0;
    (hi * 2097152.0 + lo) * (1.0 / (1u64 << 53) as f64)
}

#[inline(always)]
fn fin(x: f64) -> f64 {
    if x.is_finite() { x } else { NAN }
}
#[inline(always)]
fn truth(b: bool) -> f64 {
    b as u8 as f64
}
#[inline(always)]
fn and(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 {
        0.0
    } else if a.is_nan() || b.is_nan() {
        NAN
    } else {
        1.0
    }
}
#[inline(always)]
fn not(a: f64) -> f64 {
    1.0 - a // NaN stays NaN
}
#[inline(always)]
fn or(a: f64, b: f64) -> f64 {
    not(and(not(a), not(b)))
}

/// Bit by bit; undefined for anything but whole numbers from 0 up to 2^53.
#[inline(always)]
fn words(a: f64, b: f64, f: impl Fn(u64, u64) -> u64) -> f64 {
    let ok = |x: f64| (0.0..WORDS).contains(&x) && x.trunc() == x;
    if ok(a) && ok(b) { f(a as u64, b as u64) as f64 } else { NAN }
}

/// Most runs in a chunk.
const CHUNK: usize = 512;

struct Step {
    op: Op,
    args: Vec<usize>,
    arg_ty: Vec<Ty>,
    size: usize,
    constant: Vec<f64>,
    /// a constant that some operation needs written out for every run
    spread: bool,
    input: Option<Input>,
    /// May leave an overflow as infinity instead of NaN, because whatever uses
    /// it ends in a check: through +, - and * an infinity stays an infinity or
    /// becomes NaN, but never a number again.
    raw: bool,
    /// already known: copy it from here
    known: Option<Arc<Vec<f64>>>,
}

/// Everything needed to sample some nodes, copied out of the network, so that
/// others can append while it runs.
pub struct Program {
    steps: Vec<Step>,
    /// buffers to recycle after each step
    dead: Vec<Vec<usize>>,
    /// what to return, followed by what to put in the cache
    roots: Vec<usize>,
    store: Vec<(Key, bool)>,
    runs: usize,
    seed: u64,
    /// rough time for one run, in nanoseconds
    cost: f32,
}

/// Rough time to compute a node for one run, in nanoseconds.
fn cost(op: Op, size: usize, arg: Option<Ty>) -> f32 {
    let n = arg.map_or(0.0, |t| t.rows as f32);
    let (size, from) = (size as f32, arg.map_or(0.0, |t| t.size() as f32));
    match op {
        Op::Const(_) => 0.0,
        Op::Input(_) => 4.0 * size,
        Op::Un(Un::Neg | Un::Abs | Un::Sqrt | Un::Floor | Un::Ceil | Un::Not | Un::Num) => 0.4 * size,
        Op::Un(Un::Exp | Un::Ln | Un::Sin | Un::Cos | Un::Tanh | Un::Sigmoid) => 2.0 * size,
        Op::Un(_) | Op::Bin(Bin::Pow | Bin::Mod | Bin::Atan2) => 15.0 * size,
        Op::Bin(Bin::GammaInc) | Op::BetaInc => 100.0 * size,
        Op::Bin(_) | Op::Select | Op::Pack(..) | Op::Slice(..) | Op::Stack | Op::Transpose | Op::CumSum => 0.4 * size,
        Op::Index(..) => 0.2,
        Op::Red(_) => 0.4 * from,
        Op::MatMul => 0.4 * size * arg.map_or(0.0, |t| t.cols as f32),
        Op::Sort => 5.0 * size * (size + 1.0).log2(),
        Op::Cholesky | Op::Det => 20.0 + n * n * n,
        Op::Inv | Op::Solve => 20.0 + n * n * (n + size / n),
        Op::EigVals | Op::EigVecs => 50.0 * n * n * n,
    }
}

/// Prepare to sample `roots`, using what the cache already knows.
pub fn compile(net: &Net, roots: &[NodeId], runs: usize, seed: u64) -> Program {
    let mut guard = cache::lock();
    let Some(cache) = guard.as_mut() else { return build(net, roots, runs, seed, HashMap::new(), &[]) };
    let mut known: HashMap<NodeId, Arc<Vec<f64>>> = HashMap::new();
    let key = |n: NodeId| (net.content(n), seed);
    let cheap = |n: NodeId| matches!(net.op(n), Op::Const(_));
    let order = net.cone_until(roots, |n| {
        if cheap(n) {
            return true;
        }
        let v = cache.get(&key(n), runs);
        let found = v.is_some();
        known.extend(v.map(|v| (n, v)));
        found
    });

    // what is worth keeping, from here up
    let mut above: HashMap<NodeId, f32> = HashMap::with_capacity(order.len());
    let mut top: Vec<(NodeId, bool)> = vec![];
    let mut wanted: std::collections::HashSet<NodeId> = roots.iter().copied().collect();
    for &n in order.iter().filter(|n| !cheap(**n) && !known.contains_key(n)) {
        let was_seen = cache.was_seen(&key(n));
        if !was_seen {
            wanted.extend(net.args(n));
        }
        let args = net.args(n);
        let own = cost(net.op(n), net.ty(n).size(), args.first().map(|a| net.ty(*a)));
        // counts shared parts twice, but only has to tell cheap from expensive
        let total = own + args.iter().map(|a| above.get(a).copied().unwrap_or(0.4 * net.ty(*a).size() as f32)).sum::<f32>();
        above.insert(n, total);
        // reading from a disk takes a few nanoseconds per value
        let slow = total > 20.0 * net.ty(n).size() as f32;
        if was_seen && total > 3.0 * net.ty(n).size() as f32 {
            top.push((n, slow));
        }
    }
    cache.note(order.iter().filter(|n| !cheap(**n)).map(|n| key(*n)));
    let mut room = cache.limit() / 2;
    top.retain(|(n, _)| {
        let bytes = net.ty(*n).size().saturating_mul(runs * 8);
        let keep = wanted.contains(n) && bytes <= room / 2;
        room -= if keep { bytes } else { 0 };
        keep
    });
    drop(guard);
    build(net, roots, runs, seed, known, &top)
}

/// Sample without looking at the cache.
pub fn sample(net: &Net, roots: &[NodeId], runs: usize, seed: u64) -> Result<Vec<Vec<f64>>> {
    build(net, roots, runs, seed, HashMap::new(), &[]).run()
}

/// How far a computation is, in runs, and a way to stop it. For one use.
#[derive(Default)]
pub struct Progress {
    pub done: AtomicUsize,
    pub stop: AtomicBool,
}

/// One run with some nodes set by hand, usually the inputs: the value of each root.
pub fn trace(net: &Net, roots: &[NodeId], given: &HashMap<NodeId, Vec<f64>>) -> Result<Vec<Vec<f64>>> {
    if let Some((n, v)) = given.iter().find(|(n, v)| net.ty(**n).size() != v.len()) {
        return err(format!("{} values given for {}", v.len(), net.ty(*n)));
    }
    let known = given.iter().map(|(n, v)| (*n, Arc::new(v.clone()))).collect();
    build(net, roots, 1, 0, known, &[]).run_on(1)
}

fn build(
    net: &Net, roots: &[NodeId], runs: usize, seed: u64, mut known: HashMap<NodeId, Arc<Vec<f64>>>,
    store: &[(NodeId, bool)],
) -> Program {
    let order = net.cone_until(roots, |n| known.contains_key(&n));
    let slot: HashMap<NodeId, usize> = order.iter().enumerate().map(|(i, n)| (*n, i)).collect();
    let mut total = 0.0;
    let mut steps: Vec<Step> = order
        .iter()
        .map(|&n| {
            let known = known.remove(&n);
            let args = if known.is_some() { &[] } else { net.args(n) };
            let size = net.ty(n).size();
            let arg_ty: Vec<Ty> = args.iter().map(|a| net.ty(*a)).collect();
            total += if known.is_some() { 0.4 * size as f32 } else { 0.1 + cost(net.op(n), size, arg_ty.first().copied()) };
            Step {
                op: net.op(n),
                args: args.iter().map(|a| slot[a]).collect(),
                arg_ty,
                size,
                constant: if let Op::Const(c) = net.op(n) { net.const_data(c).to_vec() } else { vec![] },
                spread: false,
                input: if let Op::Input(i) = net.op(n) { Some(net.input_data(i).clone()) } else { None },
                raw: false,
                known,
            }
        })
        .collect();
    // a node may be both returned and stored
    let roots: Vec<usize> = roots.iter().chain(store.iter().map(|s| &s.0)).map(|r| slot[r]).collect();
    let mut last: Vec<usize> = (0..steps.len()).collect();
    for i in 0..steps.len() {
        let direct = matches!(steps[i].op, Op::Bin(_) | Op::MatMul);
        for a in steps[i].args.clone() {
            last[a] = i;
            steps[a].spread |= !direct;
        }
    }
    for &r in &roots {
        last[r] = usize::MAX;
        steps[r].spread = true;
    }
    // from the end, so that what uses a step is settled before it
    let mut raw: Vec<bool> = (0..steps.len()).map(|i| last[i] != usize::MAX).collect();
    for i in (0..steps.len()).rev() {
        for (k, &a) in steps[i].args.iter().enumerate() {
            raw[a] &= match steps[i].op {
                Op::Bin(Bin::Add | Bin::Sub | Bin::Mul) | Op::Un(Un::Neg) | Op::MatMul => true,
                Op::Red(Red::Sum | Red::Mean | Red::Norm | Red::Prod) => true,
                // x / infinity would be 0
                Op::Bin(Bin::Div) => k == 0,
                // these only move values
                Op::Index(..) | Op::Pack(..) | Op::Slice(..) | Op::Stack | Op::Transpose => raw[i],
                _ => false,
            };
        }
    }
    steps.iter_mut().zip(raw).for_each(|(s, r)| s.raw = r);
    let mut dead = vec![vec![]; steps.len()];
    for (i, &l) in last.iter().enumerate() {
        if l != usize::MAX && !matches!(steps[i].op, Op::Const(_)) {
            dead[l].push(i);
        }
    }
    Program { steps, dead, roots, store: store.iter().map(|(n, slow)| ((net.content(*n), seed), *slow)).collect(), runs, seed, cost: total }
}

impl Program {
    /// Number of operations left to compute.
    pub fn len(&self) -> usize {
        self.steps.len()
    }
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// Values of each root, `runs * size` long, one run after another.
    pub fn run(&self) -> Result<Vec<Vec<f64>>> {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        // Jobs running at the same time share the cores; each gets at least one.
        static BUSY: AtomicUsize = AtomicUsize::new(0);
        struct Share(usize);
        impl Drop for Share {
            fn drop(&mut self) {
                BUSY.fetch_sub(self.0, Ordering::Relaxed);
            }
        }
        let free = cores.saturating_sub(BUSY.load(Ordering::Relaxed)).max(1);
        // Starting a thread costs more than a small job.
        let share = Share(((self.cost * self.runs as f32 / 150_000.0) as usize).clamp(1, free));
        BUSY.fetch_add(share.0, Ordering::Relaxed);
        self.run_on(share.0)
    }

    pub fn run_on(&self, threads: usize) -> Result<Vec<Vec<f64>>> {
        self.run_watched(threads, &Progress::default())
    }

    /// The same, but another thread can follow it and stop it, which is an error.
    pub fn run_watched(&self, threads: usize, progress: &Progress) -> Result<Vec<Vec<f64>>> {
        let runs = self.runs;
        let sizes: Vec<usize> = self.roots.iter().map(|&r| self.steps[r].size).collect();
        let answers = self.roots.len() - self.store.len();
        let total: usize = sizes[..answers].iter().sum();
        if runs == 0 || total.saturating_mul(runs) > 1 << 28 {
            return err(format!("cannot sample {total} values over {runs} runs: need 1..=2^28 in total"));
        }
        let widest = self.steps.iter().map(|s| s.size).max().unwrap_or(1);
        let chunk = (65536 / widest).clamp(8, CHUNK);
        let chunks = runs.div_ceil(chunk);
        let mut out: Vec<Vec<f64>> = sizes.iter().map(|s| vec![0.0; runs * s]).collect();
        // each chunk gets its own part of every output
        let mut parts: Vec<Vec<&mut [f64]>> = (0..chunks).map(|_| Vec::with_capacity(sizes.len())).collect();
        for (o, size) in out.iter_mut().zip(&sizes) {
            o.chunks_mut(chunk * size).zip(&mut parts).for_each(|(o, p)| p.push(o));
        }
        let parts = Mutex::new(parts.into_iter().enumerate());
        #[cfg(target_arch = "x86_64")]
        let wide = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let wide = false;
        let work = || {
            let mut m = Machine { bufs: vec![vec![]; self.steps.len()], pool: vec![], wide };
            while !progress.stop.load(Ordering::Relaxed) {
                let next = parts.lock().unwrap().next();
                let Some((c, out)) = next else { return };
                let first = c * chunk;
                let n = chunk.min(runs - first);
                m.run(self, first, n, out);
                progress.done.fetch_add(n, Ordering::Relaxed);
            }
        };
        let threads = threads.clamp(1, chunks);
        if threads == 1 {
            work();
        } else {
            std::thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(work);
                }
            });
        }
        // checked against the count: a stop that came too late does no harm
        if progress.done.load(Ordering::Relaxed) < runs {
            return err("stopped");
        }
        let kept = out.split_off(answers);
        if let Some(cache) = cache::lock().as_mut() {
            self.store.iter().zip(kept).for_each(|((k, slow), v)| cache.put(*k, runs, v, *slow));
        }
        Ok(out)
    }
}

/// One element of an argument, for all runs of the chunk.
#[derive(Clone, Copy)]
enum Src<'a> {
    Each(&'a [f64]),
    Same(f64),
}

struct Machine {
    bufs: Vec<Vec<f64>>,
    pool: Vec<Vec<f64>>,
    /// the CPU has AVX2
    wide: bool,
}

impl Machine {
    fn run(&mut self, plan: &Program, first: usize, n: usize, outs: Vec<&mut [f64]>) {
        for (i, step) in plan.steps.iter().enumerate() {
            let len = n * step.size;
            if matches!(step.op, Op::Const(_)) {
                // written once and kept
                if step.spread && self.bufs[i].len() != len {
                    self.bufs[i] = step.constant.iter().flat_map(|x| std::iter::repeat_n(*x, n)).collect();
                }
                continue;
            }
            // holds old values: every operation has to write all of it
            let mut out = self.pool.pop().unwrap_or_default();
            out.resize(len, 0.0);
            #[cfg(target_arch = "x86_64")]
            if self.wide {
                // Safety: only true if the CPU supports it.
                unsafe { self.step_avx2(plan, step, first, n, &mut out) }
            } else {
                self.step_plain(plan, step, first, n, &mut out);
            }
            #[cfg(not(target_arch = "x86_64"))]
            self.step_plain(plan, step, first, n, &mut out);
            self.bufs[i] = out;
            for &d in &plan.dead[i] {
                self.pool.push(std::mem::take(&mut self.bufs[d]));
            }
        }
        for (&r, out) in plan.roots.iter().zip(outs) {
            let size = plan.steps[r].size;
            if size == 1 {
                out.copy_from_slice(&self.bufs[r]);
            } else {
                for (e, from) in self.bufs[r].chunks_exact(n).enumerate() {
                    out[e..].iter_mut().step_by(size).zip(from).for_each(|(o, x)| *o = *x);
                }
            }
        }
        for &r in &plan.roots {
            if !matches!(plan.steps[r].op, Op::Const(_)) {
                self.pool.push(std::mem::take(&mut self.bufs[r]));
            }
        }
        self.pool.retain(|b| b.capacity() > 0);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn step_avx2(&self, plan: &Program, step: &Step, first: usize, n: usize, out: &mut [f64]) {
        self.step(plan, step, first, n, out);
    }

    fn step_plain(&self, plan: &Program, step: &Step, first: usize, n: usize, out: &mut [f64]) {
        self.step(plan, step, first, n, out);
    }

    /// Compiled twice, with and without AVX2. There is nothing in here whose
    /// result depends on that.
    #[inline(always)]
    fn step(&self, plan: &Program, step: &Step, first: usize, n: usize, out: &mut [f64]) {
        let size = step.size;
        if let Some(v) = &step.known {
            let v = &v[first * size..(first + n) * size];
            for (e, o) in out.chunks_exact_mut(n).enumerate() {
                o.iter_mut().zip(v[e..].iter().step_by(size)).for_each(|(o, x)| *o = *x);
            }
            return;
        }
        let arg = |i: usize| self.bufs[step.args[i]].as_slice();
        let ty = |i: usize| step.arg_ty[i];
        // element `e` of argument `i`, which may be a scalar
        let src = |i: usize, e: usize| {
            let e = if ty(i).size() == 1 { 0 } else { e };
            let from = &plan.steps[step.args[i]];
            if matches!(from.op, Op::Const(_)) { Src::Same(from.constant[e]) } else { Src::Each(&arg(i)[e * n..][..n]) }
        };
        let each = |i: usize, e: usize| &arg(i)[if ty(i).size() == 1 { 0 } else { e * n }..][..n];
        // for what has to be done one run at a time
        macro_rules! per_run {
            ($f:expr) => {{
                let mut a = vec![0.0; ty(0).size()];
                let mut o = vec![0.0; size];
                for r in 0..n {
                    a.iter_mut().zip(arg(0)[r..].iter().step_by(n)).for_each(|(a, x)| *a = *x);
                    o.fill(0.0);
                    $f(o.as_mut_slice(), a.as_mut_slice());
                    out[r..].iter_mut().step_by(n).zip(&o).for_each(|(x, o)| *x = *o);
                }
            }};
        }
        match step.op {
            Op::Const(_) => unreachable!(),
            Op::Input(_) => {
                let input = step.input.as_ref().unwrap();
                let key = mix(plan.seed ^ stable_hash(&input.name));
                let mut keys = [0u64; CHUNK];
                let keys = &mut keys[..n];
                keys.iter_mut().enumerate().for_each(|(r, k)| *k = mix(key ^ (first + r) as u64));
                // Short separate loops: the compiler vectorizes those.
                let uniform = |o: &mut [f64], e: usize, other: u64| {
                    for (o, k) in o.iter_mut().zip(keys.iter()) {
                        *o = unit(mix(mix(*k ^ e as u64) ^ other));
                    }
                };
                for (e, o) in out.chunks_exact_mut(n).enumerate() {
                    uniform(o, e, 0);
                    match input.dist {
                        Dist::Uniform(a, b) => o.iter_mut().for_each(|o| *o = a + (b - a) * *o),
                        Dist::Integer(a, b) => o.iter_mut().for_each(|o| *o = (a + ((b - a + 1.0) * *o).floor()).min(b)),
                        Dist::Bernoulli(p) => o.iter_mut().for_each(|o| *o = truth(*o < p)),
                        Dist::Normal(m, s) => {
                            let mut v = [0.0; CHUNK];
                            let v = &mut v[..n];
                            uniform(v, e, 0x5851f42d4c957f2d);
                            for (u, v) in o.iter_mut().zip(v.iter()) {
                                let len = (-2.0 * vmath::ln(1.0 - *u)).sqrt();
                                *u = m + s * len * vmath::cos(std::f64::consts::TAU * v);
                            }
                        }
                    }
                }
            }
            Op::Un(u) => {
                let a = arg(0);
                macro_rules! map {
                    ($f:expr) => {
                        for (o, x) in out.iter_mut().zip(a) {
                            *o = fin($f(*x));
                        }
                    };
                }
                // the fast version is only good up to a point
                macro_rules! trig {
                    ($fast:expr, $slow:expr) => {{
                        map!($fast);
                        if a.iter().fold(false, |any, x| any | (x.abs() > vmath::TRIG_MAX)) {
                            map!(|x: f64| if x.abs() > vmath::TRIG_MAX { $slow(x) } else { $fast(x) });
                        }
                    }};
                }
                match u {
                    Un::Neg => map!(|x: f64| -x),
                    Un::Abs => map!(f64::abs),
                    Un::Exp => map!(vmath::exp),
                    Un::Ln => map!(vmath::ln),
                    Un::Sqrt => map!(f64::sqrt),
                    Un::Sin => trig!(vmath::sin, f64::sin),
                    Un::Cos => trig!(vmath::cos, f64::cos),
                    Un::Tan => map!(f64::tan),
                    Un::Atan => map!(f64::atan),
                    Un::Tanh => map!(vmath::tanh),
                    Un::Sigmoid => map!(|x: f64| 1.0 / (1.0 + vmath::exp(-x))),
                    Un::Floor => map!(f64::floor),
                    Un::Not => map!(not),
                    Un::Num => map!(|x: f64| x),
                    Un::WordNot => map!(|x: f64| if x < 4294967296.0 { words(x, 4294967295.0, |a, b| a ^ b) } else { NAN }),
                    Un::Asin => map!(f64::asin),
                    Un::Acos => map!(f64::acos),
                    Un::Sinh => map!(f64::sinh),
                    Un::Cosh => map!(f64::cosh),
                    Un::Ceil => map!(f64::ceil),
                    Un::Round => map!(f64::round),
                    Un::Erf => map!(erf),
                    Un::Erfc => map!(erfc),
                    Un::LnGamma => map!(ln_gamma),
                    Un::Probit => map!(probit),
                }
            }
            Op::Bin(b) => {
                macro_rules! zip {
                    ($f:expr) => {
                        for (e, o) in out.chunks_exact_mut(n).enumerate() {
                            match (src(0, e), src(1, e)) {
                                (Src::Each(a), Src::Each(b)) => {
                                    o.iter_mut().zip(a).zip(b).for_each(|((o, x), y)| *o = $f(*x, *y))
                                }
                                (Src::Each(a), Src::Same(y)) => o.iter_mut().zip(a).for_each(|(o, x)| *o = $f(*x, y)),
                                (Src::Same(x), Src::Each(b)) => o.iter_mut().zip(b).for_each(|(o, y)| *o = $f(x, *y)),
                                (Src::Same(x), Src::Same(y)) => o.fill($f(x, y)),
                            }
                        }
                    };
                }
                // unknown if either side is, otherwise the plain result
                macro_rules! strict {
                    ($f:expr) => {
                        zip!(|x: f64, y: f64| if x.is_nan() | y.is_nan() { NAN } else { fin($f(x, y)) })
                    };
                }
                match b {
                    Bin::Add if step.raw => zip!(|x: f64, y: f64| x + y),
                    Bin::Add => zip!(|x: f64, y: f64| fin(x + y)),
                    Bin::Sub if step.raw => zip!(|x: f64, y: f64| x - y),
                    Bin::Sub => zip!(|x: f64, y: f64| fin(x - y)),
                    Bin::Mul if step.raw => zip!(|x: f64, y: f64| x * y),
                    Bin::Mul => zip!(|x: f64, y: f64| fin(x * y)),
                    Bin::Div if step.raw => zip!(|x: f64, y: f64| x / y),
                    Bin::Div => zip!(|x: f64, y: f64| fin(x / y)),
                    Bin::Pow => {
                        // common powers without the general function
                        let whole = match src(1, 0) {
                            Src::Same(p) if ty(1).size() == 1 => p,
                            _ => NAN,
                        };
                        if whole == 2.0 {
                            zip!(|x: f64, _| fin(x * x))
                        } else if whole == 3.0 {
                            zip!(|x: f64, _| fin(x * x * x))
                        } else if whole == 4.0 {
                            zip!(|x: f64, _| fin((x * x) * (x * x)))
                        } else if whole == -1.0 {
                            zip!(|x: f64, _| fin(1.0 / x))
                        } else if whole == 0.5 {
                            zip!(|x: f64, _| fin(x.sqrt()))
                        } else {
                            strict!(f64::powf)
                        }
                    }
                    Bin::Min => strict!(f64::min),
                    Bin::Max => strict!(f64::max),
                    // takes the sign of the divisor
                    Bin::Mod => strict!(|x: f64, y: f64| x - y * (x / y).floor()),
                    Bin::Atan2 => strict!(f64::atan2),
                    Bin::GammaInc => strict!(gamma_inc),
                    Bin::And => zip!(and),
                    Bin::Or => zip!(or),
                    Bin::WordAnd => zip!(|x, y| words(x, y, |a, b| a & b)),
                    Bin::WordOr => zip!(|x, y| words(x, y, |a, b| a | b)),
                    Bin::WordXor => zip!(|x, y| words(x, y, |a, b| a ^ b)),
                    Bin::Implies => zip!(|x, y| or(not(x), y)),
                    Bin::Xor | Bin::Ne => strict!(|x, y| truth(x != y)),
                    Bin::Eq => strict!(|x, y| truth(x == y)),
                    Bin::Lt => strict!(|x, y| truth(x < y)),
                    Bin::Le => strict!(|x, y| truth(x <= y)),
                    Bin::Gt => strict!(|x, y| truth(x > y)),
                    Bin::Ge => strict!(|x, y| truth(x >= y)),
                }
            }
            Op::Red(r @ (Red::ArgMin | Red::ArgMax)) => per_run!(|o: &mut [f64], a: &mut [f64]| {
                // the first one, if several are equal
                let better = |i: usize, j: usize| if r == Red::ArgMin { a[j] < a[i] } else { a[j] > a[i] };
                o[0] = if a.iter().any(|x| x.is_nan()) {
                    NAN
                } else {
                    (0..a.len()).reduce(|i, j| if better(i, j) { j } else { i }).unwrap() as f64
                };
            }),
            Op::Red(r) => {
                let a = arg(0);
                let count = ty(0).size() as f64;
                // `out` holds the result so far
                macro_rules! fold {
                    ($start:expr, $f:expr) => {{
                        out.iter_mut().zip(a).for_each(|(o, x)| *o = $start(*x));
                        for a in a.chunks_exact(n).skip(1) {
                            out.iter_mut().zip(a).for_each(|(o, x)| *o = $f(*o, *x));
                        }
                    }};
                }
                macro_rules! finish {
                    ($f:expr) => {
                        out.iter_mut().for_each(|o| *o = fin($f(*o)))
                    };
                }
                macro_rules! strict {
                    ($f:expr) => {
                        fold!(|x: f64| x, |o: f64, x: f64| if o.is_nan() | x.is_nan() { NAN } else { $f(o, x) })
                    };
                }
                match r {
                    Red::Sum | Red::Mean => {
                        fold!(|x: f64| x, |o: f64, x: f64| o + x);
                        if r == Red::Mean { finish!(|o: f64| o / count) } else { finish!(|o: f64| o) }
                    }
                    Red::Norm => {
                        fold!(|x: f64| x * x, |o: f64, x: f64| o + x * x);
                        finish!(f64::sqrt)
                    }
                    Red::Prod => {
                        fold!(|x: f64| x, |o: f64, x: f64| o * x);
                        finish!(|o: f64| o)
                    }
                    Red::Min => strict!(f64::min),
                    Red::Max => strict!(f64::max),
                    Red::All => fold!(|x: f64| x, and),
                    Red::Any => fold!(|x: f64| x, or),
                    Red::ArgMin | Red::ArgMax => unreachable!(),
                }
            }
            Op::Select => {
                for (e, o) in out.chunks_exact_mut(n).enumerate() {
                    for (((o, c), a), b) in o.iter_mut().zip(each(0, e)).zip(each(1, e)).zip(each(2, e)) {
                        let v = if *c != 0.0 { *a } else { *b };
                        *o = if c.is_nan() { NAN } else { v };
                    }
                }
            }
            Op::BetaInc => {
                for (e, o) in out.chunks_exact_mut(n).enumerate() {
                    for (((o, x), a), b) in o.iter_mut().zip(each(0, e)).zip(each(1, e)).zip(each(2, e)) {
                        *o = fin(beta_inc(*x, *a, *b));
                    }
                }
            }
            Op::Slice(r0, c0, _, cols) => {
                let (r0, c0, cols, from) = (r0 as usize, c0 as usize, cols as usize, ty(0).cols as usize);
                for (i, row) in out.chunks_exact_mut(cols * n).enumerate() {
                    let at = ((r0 + i) * from + c0) * n;
                    row.copy_from_slice(&arg(0)[at..at + cols * n]);
                }
            }
            Op::Stack => {
                let (a, b) = out.split_at_mut(arg(0).len());
                a.copy_from_slice(arg(0));
                b.copy_from_slice(arg(1));
            }
            Op::Sort => per_run!(|o: &mut [f64], a: &mut [f64]| {
                if a.iter().any(|x| x.is_nan()) {
                    o.fill(NAN);
                } else {
                    a.sort_unstable_by(f64::total_cmp);
                    o.copy_from_slice(a);
                }
            }),
            Op::CumSum => {
                out[..n].copy_from_slice(&arg(0)[..n]);
                for e in 1..size {
                    let (done, o) = out.split_at_mut(e * n);
                    let before = &done[(e - 1) * n..];
                    o.iter_mut().zip(before).zip(&arg(0)[e * n..][..n]).for_each(|((o, s), x)| *o = fin(s + x));
                }
            }
            Op::Cholesky => {
                let m = ty(0).rows as usize;
                per_run!(|o: &mut [f64], a: &mut [f64]| cholesky(a, m, o));
            }
            Op::EigVals | Op::EigVecs => {
                let m = ty(0).rows as usize;
                per_run!(|o: &mut [f64], a: &mut [f64]| match eigen(a, m) {
                    None => o.fill(NAN),
                    Some((vals, vecs)) => o.copy_from_slice(if step.op == Op::EigVals { &vals } else { &vecs }),
                });
            }
            Op::Pack(..) => {
                for (e, o) in out.chunks_exact_mut(n).enumerate() {
                    o.copy_from_slice(arg(e));
                }
            }
            Op::Index(r, c) => {
                let k = (r * ty(0).cols + c) as usize;
                out.copy_from_slice(&arg(0)[k * n..][..n]);
            }
            Op::Transpose => {
                let (rows, cols) = (ty(0).rows as usize, ty(0).cols as usize);
                for (k, o) in out.chunks_exact_mut(n).enumerate() {
                    let (j, i) = (k / rows, k % rows);
                    o.copy_from_slice(&arg(0)[(i * cols + j) * n..][..n]);
                }
            }
            Op::MatMul => {
                let (mid, cols) = (ty(0).cols as usize, ty(1).cols as usize);
                // `src` treats a 1x1 argument as a scalar, which is right here too
                for (k, o) in out.chunks_exact_mut(n).enumerate() {
                    let (i, j) = (k / cols, k % cols);
                    o.fill(0.0);
                    for m in 0..mid {
                        match (src(0, i * mid + m), src(1, m * cols + j)) {
                            (Src::Each(a), Src::Each(b)) => {
                                o.iter_mut().zip(a).zip(b).for_each(|((o, x), y)| *o += x * y)
                            }
                            (Src::Each(a), Src::Same(y)) => o.iter_mut().zip(a).for_each(|(o, x)| *o += x * y),
                            (Src::Same(x), Src::Each(b)) => o.iter_mut().zip(b).for_each(|(o, y)| *o += x * y),
                            (Src::Same(x), Src::Same(y)) => o.iter_mut().for_each(|o| *o += x * y),
                        }
                    }
                    if !step.raw {
                        o.iter_mut().for_each(|x| *x = fin(*x));
                    }
                }
            }
            Op::Det => {
                let m = ty(0).rows as usize;
                per_run!(|o: &mut [f64], a: &mut [f64]| o[0] = eliminate(a, m, &mut [], 0));
            }
            Op::Inv => {
                let m = ty(0).rows as usize;
                per_run!(|o: &mut [f64], a: &mut [f64]| {
                    (0..m).for_each(|i| o[i * m + i] = 1.0);
                    eliminate(a, m, o, m);
                });
            }
            Op::Solve => {
                let (m, k) = (ty(1).rows as usize, ty(1).cols as usize);
                let mut r = 0;
                per_run!(|o: &mut [f64], a: &mut [f64]| {
                    o.iter_mut().zip(arg(1)[r..].iter().step_by(n)).for_each(|(o, x)| *o = *x);
                    r += 1;
                    eliminate(a, m, o, k);
                });
            }
        }
    }
}

/// Gauss-Jordan with partial pivoting: solves a*x = b in place, returns det(a).
/// A singular `a` leaves `b` undefined.
fn eliminate(a: &mut [f64], n: usize, b: &mut [f64], m: usize) -> f64 {
    let mut det = 1.0;
    if a.iter().any(|x| x.is_nan()) {
        b.fill(NAN);
        return NAN;
    }
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i * n + c].abs().total_cmp(&a[j * n + c].abs())).unwrap();
        let pivot = a[p * n + c];
        if pivot == 0.0 {
            b.fill(NAN);
            return 0.0;
        }
        if p != c {
            (0..n).for_each(|j| a.swap(c * n + j, p * n + j));
            (0..m).for_each(|j| b.swap(c * m + j, p * m + j));
            det = -det;
        }
        det *= pivot;
        // The determinant only needs the rows below; a solve clears both sides.
        for i in if m == 0 { c + 1..n } else { 0..n } {
            let f = a[i * n + c] / pivot;
            if i != c && f != 0.0 {
                (c..n).for_each(|j| a[i * n + j] -= f * a[c * n + j]);
                (0..m).for_each(|j| b[i * m + j] -= f * b[c * m + j]);
            }
        }
    }
    for i in 0..n {
        (0..m).for_each(|j| b[i * m + j] = fin(b[i * m + j] / a[i * n + i]));
    }
    fin(det)
}

/// What a point in the network looks like over many runs.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Summary {
    pub samples: usize,
    pub undefined: usize,
    pub mean: f64,
    pub sd: f64,
    pub min: f64,
    pub p5: f64,
    pub p50: f64,
    pub p95: f64,
    pub max: f64,
    pub hist: Vec<usize>,
}

pub fn mean_sd(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let ss: f64 = v.iter().map(|x| (x - mean) * (x - mean)).sum();
    (mean, (ss / (n - 1.0).max(1.0)).sqrt())
}

pub fn summarize(values: impl Iterator<Item = f64>) -> Summary {
    let mut samples = 0;
    let mut v: Vec<f64> = values.inspect(|_| samples += 1).filter(|x| !x.is_nan()).collect();
    v.sort_by(f64::total_cmp);
    let undefined = samples - v.len();
    if v.is_empty() {
        return Summary {
            samples, undefined, mean: NAN, sd: NAN, min: NAN, p5: NAN, p50: NAN, p95: NAN, max: NAN,
            hist: vec![],
        };
    }
    let q = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
    let (mean, sd) = mean_sd(&v);
    let (min, max) = (q(0.0), q(1.0));
    let mut hist = vec![0; 24];
    for x in &v {
        let t = if max > min { (x - min) / (max - min) } else { 0.5 };
        hist[((t * 24.0) as usize).min(23)] += 1;
    }
    Summary { samples, undefined, mean, sd, min, p5: q(0.05), p50: q(0.5), p95: q(0.95), max, hist }
}
