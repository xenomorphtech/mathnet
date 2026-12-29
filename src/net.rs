//! Columnar storage. There is no way to change or remove a node, and a node's
//! arguments must already exist, so the graph is acyclic by construction and
//! index order is a topological order.
use crate::{Result, err};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::hash::{DefaultHasher, Hash, Hasher};

pub type NodeId = u32;
pub type DefId = u32;

const MAX_ELEMS: u64 = 1 << 16;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Kind {
    Real,
    Bool,
}

/// Every value is a matrix; scalars are 1x1 and vectors are nx1.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Ty {
    pub kind: Kind,
    pub rows: u32,
    pub cols: u32,
}

impl Ty {
    pub fn new(kind: Kind, rows: u32, cols: u32) -> Result<Ty> {
        if rows == 0 || cols == 0 || rows as u64 * cols as u64 > MAX_ELEMS {
            return err(format!("shape {rows}x{cols} must have 1..={MAX_ELEMS} elements"));
        }
        Ok(Ty { kind, rows, cols })
    }
    pub fn size(&self) -> usize {
        self.rows as usize * self.cols as usize
    }
    pub fn is_scalar(&self) -> bool {
        self.size() == 1
    }
    fn shape(&self) -> (u32, u32) {
        (self.rows, self.cols)
    }
}

impl fmt::Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let k = if self.kind == Kind::Real { "real" } else { "bool" };
        match self.shape() {
            (1, 1) => write!(f, "{k}"),
            (r, 1) => write!(f, "{k}[{r}]"),
            (r, c) => write!(f, "{k}[{r},{c}]"),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Un {
    Neg, Abs, Exp, Ln, Sqrt, Sin, Cos, Tan, Atan, Tanh, Sigmoid, Floor, Not, Num,
    Asin, Acos, Sinh, Cosh, Ceil, Round, Erf, Erfc, LnGamma, Probit,
    /// `not` for the 32 bits of a whole number
    WordNot,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Bin {
    Add, Sub, Mul, Div, Pow, Min, Max, Mod, Atan2, GammaInc,
    And, Or, Xor, Implies,
    Lt, Le, Gt, Ge, Eq, Ne,
    /// bit by bit, for whole numbers
    WordAnd, WordOr, WordXor,
}

/// Whole numbers below this have bits to work on: a 53-bit fraction holds them all.
pub const WORDS: f64 = 9007199254740992.0;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Red {
    Sum, Mean, Min, Max, Norm, All, Any, Prod, ArgMin, ArgMax,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Op {
    Const(u32),
    Input(u32),
    Un(Un),
    Bin(Bin),
    Red(Red),
    /// Dataflow choice: both sides are computed, so there is no jump.
    Select,
    Pack(u32, u32),
    Index(u32, u32),
    MatMul,
    Transpose,
    Det,
    Inv,
    Solve,
    /// first row and column; the size is the node's type
    Slice(u32, u32, u32, u32),
    /// one matrix on top of another
    Stack,
    Sort,
    CumSum,
    Cholesky,
    EigVals,
    EigVecs,
    BetaInc,
}

impl Bin {
    fn commutes(self) -> bool {
        use Bin::*;
        matches!(self, Add | Mul | Min | Max | And | Or | Xor | Eq | Ne | WordAnd | WordOr | WordXor)
    }
    pub fn symbol(self) -> &'static str {
        use Bin::*;
        match self {
            Add => "+", Sub => "-", Mul => "*", Div => "/", Pow => "^",
            Min => "min", Max => "max",
            Mod => "mod", Atan2 => "atan2", GammaInc => "gammainc",
            And | WordAnd => "and", Or | WordOr => "or", Xor | WordXor => "xor", Implies => "=>",
            Lt => "<", Le => "<=", Gt => ">", Ge => ">=", Eq => "==", Ne => "!=",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Dist {
    Uniform(f64, f64),
    Normal(f64, f64),
    Integer(f64, f64),
    Bernoulli(f64),
}

impl Dist {
    fn parts(self) -> (u8, f64, f64) {
        match self {
            Dist::Uniform(a, b) => (0, a, b),
            Dist::Normal(a, b) => (1, a, b),
            Dist::Integer(a, b) => (2, a, b),
            Dist::Bernoulli(a) => (3, a, 0.0),
        }
    }
}

#[derive(Clone, PartialEq, Debug)]
pub struct Input {
    pub name: String,
    pub dist: Dist,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    /// A random input: its distribution is an assumption, not a claim.
    Input,
    Proposed,
    /// A proposal whose contracts all passed, not yet promoted.
    Passed,
    Refuted,
    Verified,
}

impl Status {
    /// May a verified formula depend on this?
    pub fn is_solid(self) -> bool {
        matches!(self, Status::Input | Status::Verified)
    }
}

impl fmt::Display for Status {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.pad(match self {
            Status::Input => "input",
            Status::Proposed => "proposed",
            Status::Passed => "passed",
            Status::Refuted => "refuted",
            Status::Verified => "verified",
        })
    }
}

/// A named formula.
#[derive(Clone, Debug)]
pub struct Def {
    pub name: String,
    pub root: NodeId,
    pub text: String,
    pub deps: Vec<DefId>,
    pub agent: String,
    pub status: Status,
    pub contracts: Vec<crate::verify::Contract>,
}

/// A reusable piece of formula, written out wherever it is called. It claims
/// nothing, so it has no status: the formulas that use it carry the contracts.
#[derive(Clone, PartialEq, Debug)]
pub struct Func {
    pub name: String,
    pub params: Vec<String>,
    pub body: String,
    pub agent: String,
}

#[derive(Clone, Default)]
pub struct Net {
    // node components
    op: Vec<Op>,
    ty: Vec<Ty>,
    args: Vec<(u32, u32)>,
    arg_pool: Vec<NodeId>,
    content: Vec<u128>,
    // interned payloads
    consts: Vec<Vec<f64>>,
    const_ids: HashMap<(u32, u32, Kind, Vec<u64>), u32>,
    inputs: Vec<Input>,
    input_ids: HashMap<(String, u8, u64, u64), u32>,
    /// structure hash -> node, linear probing on the key
    interned: HashMap<u64, NodeId>,
    // named formulas
    pub defs: Vec<Def>,
    pub funcs: std::collections::BTreeMap<String, Func>,
    by_name: HashMap<String, DefId>,
    by_root: HashMap<NodeId, DefId>,
}

fn hash(op: Op, ty: Ty, args: &[NodeId]) -> u64 {
    let mut h = DefaultHasher::new();
    (op, ty, args).hash(&mut h);
    h.finish()
}

impl Net {
    pub fn len(&self) -> usize {
        self.op.len()
    }
    pub fn is_empty(&self) -> bool {
        self.op.is_empty()
    }
    pub fn op(&self, n: NodeId) -> Op {
        self.op[n as usize]
    }
    pub fn ty(&self, n: NodeId) -> Ty {
        self.ty[n as usize]
    }
    pub fn args(&self, n: NodeId) -> &[NodeId] {
        let (s, l) = self.args[n as usize];
        &self.arg_pool[s as usize..(s + l) as usize]
    }
    /// A hash of the whole formula under a node, down to the constants and named
    /// inputs. It is the same in every network of this process, and of
    /// later ones that use the same cache directory.
    pub fn content(&self, n: NodeId) -> u128 {
        self.content[n as usize]
    }
    fn hash_content(&self, op: Op, ty: Ty, args: &[NodeId]) -> u128 {
        let keys = crate::cache::hash_keys();
        #[allow(deprecated)] // the only hasher in std that takes keys
        let lane = |a: u64, b: u64| {
            let mut h = std::hash::SipHasher::new_with_keys(a, b);
            ty.hash(&mut h);
            match op {
                Op::Const(c) => {
                    h.write_u8(0);
                    self.const_data(c).iter().for_each(|x| h.write_u64(x.to_bits()));
                }
                Op::Input(i) => {
                    let Input { name, dist } = self.input_data(i);
                    h.write_u8(1);
                    name.hash(&mut h);
                    let (tag, a, b) = dist.parts();
                    (tag, a.to_bits(), b.to_bits()).hash(&mut h);
                }
                _ => {
                    h.write_u8(2);
                    op.hash(&mut h);
                    args.iter().for_each(|a| h.write_u128(self.content(*a)));
                }
            }
            h.finish() as u128
        };
        lane(keys[0], keys[1]) << 64 | lane(keys[2], keys[3])
    }
    pub fn const_data(&self, i: u32) -> &[f64] {
        &self.consts[i as usize]
    }
    pub fn input_data(&self, i: u32) -> &Input {
        &self.inputs[i as usize]
    }
    pub fn lookup(&self, name: &str) -> Option<DefId> {
        self.by_name.get(name).copied()
    }
    pub fn def(&self, id: DefId) -> &Def {
        &self.defs[id as usize]
    }
    pub fn def_of_node(&self, n: NodeId) -> Option<DefId> {
        self.by_root.get(&n).copied()
    }

    pub(crate) fn add_def(&mut self, d: Def) -> DefId {
        let id = self.defs.len() as DefId;
        self.by_name.insert(d.name.clone(), id);
        self.by_root.entry(d.root).or_insert(id);
        self.defs.push(d);
        id
    }

    pub fn constant(&mut self, rows: u32, cols: u32, kind: Kind, data: Vec<f64>) -> Result<NodeId> {
        let ty = Ty::new(kind, rows, cols)?;
        if data.iter().any(|x| !x.is_finite()) {
            return err("constants must be finite");
        }
        // `+ 0.0` folds -0.0 into 0.0
        let key = (rows, cols, kind, data.iter().map(|x| (x + 0.0).to_bits()).collect());
        let next = self.consts.len() as u32;
        let id = *self.const_ids.entry(key).or_insert(next);
        if id == next {
            self.consts.push(data);
        }
        Ok(self.intern(Op::Const(id), ty, &[]))
    }

    pub fn scalar(&mut self, x: f64) -> Result<NodeId> {
        self.constant(1, 1, Kind::Real, vec![x])
    }

    pub fn input(&mut self, name: &str, dist: Dist, rows: u32, cols: u32) -> Result<NodeId> {
        let ok = match dist {
            Dist::Uniform(a, b) => a < b && (b - a).is_finite(),
            Dist::Integer(a, b) => a <= b && a.fract() == 0.0 && b.fract() == 0.0 && b - a < 9e15,
            Dist::Normal(m, s) => m.is_finite() && s > 0.0 && s.is_finite(),
            Dist::Bernoulli(p) => (0.0..=1.0).contains(&p),
        };
        if !ok {
            return err(format!("bad distribution parameters for `{name}`: {dist:?}"));
        }
        let kind = if matches!(dist, Dist::Bernoulli(_)) { Kind::Bool } else { Kind::Real };
        let ty = Ty::new(kind, rows, cols)?;
        // Identical declarations must be the same node: a commit parses its
        // source twice and relies on getting the same ids.
        let (tag, p, q) = dist.parts();
        let key = (name.to_string(), tag, (p + 0.0).to_bits(), (q + 0.0).to_bits());
        let next = self.inputs.len() as u32;
        let id = *self.input_ids.entry(key).or_insert(next);
        if id == next {
            self.inputs.push(Input { name: name.into(), dist });
        }
        Ok(self.intern(Op::Input(id), ty, &[]))
    }

    /// Append an operation node, or return the existing identical one.
    pub fn node(&mut self, op: Op, args: &[NodeId]) -> Result<NodeId> {
        if let Some(a) = args.iter().find(|a| **a as usize >= self.len()) {
            return err(format!("node {a} does not exist"));
        }
        // on numbers, these work on the bits
        let real = |i: usize| args.get(i).is_some_and(|a| self.ty(*a).kind == Kind::Real);
        let op = match op {
            Op::Un(Un::Not) if real(0) => Op::Un(Un::WordNot),
            Op::Bin(b @ (Bin::And | Bin::Or | Bin::Xor)) if real(0) && real(1) => Op::Bin(match b {
                Bin::And => Bin::WordAnd,
                Bin::Or => Bin::WordOr,
                _ => Bin::WordXor,
            }),
            Op::Bin(b @ (Bin::And | Bin::Or | Bin::Xor)) if real(0) != real(1) => {
                let s = b.symbol();
                return err(format!("`{s}` needs two numbers or two booleans, got {} and {}; a comparison goes first, so write `(a {s} b) == c`",
                    self.ty(args[0]), self.ty(args[1])));
            }
            op => op,
        };
        let ty = self.infer(op, args)?;
        if let Op::Bin(b) = op
            && b.commutes()
            && let Some(n) = self.find(op, ty, &[args[1], args[0]])
        {
            return Ok(n);
        }
        Ok(self.intern(op, ty, args))
    }

    fn find(&self, op: Op, ty: Ty, args: &[NodeId]) -> Option<NodeId> {
        let mut h = hash(op, ty, args);
        while let Some(&n) = self.interned.get(&h) {
            if self.op(n) == op && self.ty(n) == ty && self.args(n) == args {
                return Some(n);
            }
            h = h.wrapping_add(1);
        }
        None
    }

    fn intern(&mut self, op: Op, ty: Ty, args: &[NodeId]) -> NodeId {
        if let Some(n) = self.find(op, ty, args) {
            return n;
        }
        let n = NodeId::try_from(self.len()).expect("more than 2^32 nodes");
        self.content.push(self.hash_content(op, ty, args));
        self.op.push(op);
        self.ty.push(ty);
        self.args.push((self.arg_pool.len() as u32, args.len() as u32));
        self.arg_pool.extend_from_slice(args);
        let mut h = hash(op, ty, args);
        while self.interned.contains_key(&h) {
            h = h.wrapping_add(1);
        }
        self.interned.insert(h, n);
        n
    }

    fn infer(&self, op: Op, args: &[NodeId]) -> Result<Ty> {
        use Kind::*;
        let t: Vec<Ty> = args.iter().map(|a| self.ty(*a)).collect();
        let arity = match op {
            Op::Const(_) | Op::Input(_) => return err("use constant() or input()"),
            Op::Pack(r, c) => r as usize * c as usize,
            Op::Select | Op::BetaInc => 3,
            Op::Bin(_) | Op::MatMul | Op::Solve | Op::Stack => 2,
            _ => 1,
        };
        if t.len() != arity {
            return err(format!("{op:?} takes {arity} arguments, got {}", t.len()));
        }
        let want = |t: Ty, k: Kind| {
            if t.kind == k { Ok(()) } else { err(format!("expected {k:?}, got {t}").to_lowercase()) }
        };
        let broadcast = |a: Ty, b: Ty| {
            if a.shape() == b.shape() || b.is_scalar() {
                Ok(a.shape())
            } else if a.is_scalar() {
                Ok(b.shape())
            } else {
                err(format!("shapes do not match: {a} and {b}"))
            }
        };
        let square = |t: Ty| {
            want(t, Real)?;
            if t.rows == t.cols { Ok(()) } else { err(format!("expected a square matrix, got {t}")) }
        };
        match op {
            Op::Const(_) | Op::Input(_) => unreachable!(),
            Op::Un(u) => {
                let (from, to) = match u {
                    Un::Not => (Bool, Bool),
                    Un::Num => (Bool, Real),
                    _ => (Real, Real),
                };
                want(t[0], from)?;
                Ok(Ty { kind: to, ..t[0] })
            }
            Op::Bin(b) => {
                use Bin::*;
                let (from, to) = match b {
                    Add | Sub | Mul | Div | Pow | Min | Max | Mod | Atan2 | GammaInc | WordAnd | WordOr | WordXor => (Real, Real),
                    And | Or | Xor | Implies => (Bool, Bool),
                    Eq | Ne => (t[0].kind, Bool),
                    Lt | Le | Gt | Ge => (Real, Bool),
                };
                want(t[0], from)?;
                want(t[1], from)?;
                let (r, c) = broadcast(t[0], t[1])?;
                Ty::new(to, r, c)
            }
            Op::Red(r) => {
                let k = if matches!(r, Red::All | Red::Any) { Bool } else { Real };
                want(t[0], k)?;
                Ty::new(k, 1, 1)
            }
            Op::Select => {
                want(t[0], Bool)?;
                want(t[2], t[1].kind)?;
                let (r, c) = broadcast(t[1], t[2])?;
                let body = Ty::new(t[1].kind, r, c)?;
                let (r, c) = broadcast(body, t[0])?;
                Ty::new(body.kind, r, c)
            }
            Op::BetaInc => {
                t.iter().try_for_each(|x| want(*x, Real))?;
                let (r, c) = broadcast(t[0], t[1])?;
                let (r, c) = broadcast(Ty::new(Real, r, c)?, t[2])?;
                Ty::new(Real, r, c)
            }
            Op::Slice(r, c, rows, cols) => {
                if r as u64 + rows as u64 > t[0].rows as u64 || c as u64 + cols as u64 > t[0].cols as u64 {
                    return err(format!("that slice reaches outside {}", t[0]));
                }
                Ty::new(t[0].kind, rows, cols)
            }
            Op::Stack => {
                want(t[1], t[0].kind)?;
                if t[0].cols != t[1].cols {
                    return err(format!("cannot stack {} on {}", t[0], t[1]));
                }
                Ty::new(t[0].kind, t[0].rows.saturating_add(t[1].rows), t[0].cols)
            }
            Op::Sort | Op::CumSum => {
                want(t[0], Real)?;
                if t[0].cols != 1 {
                    return err(format!("expected a vector, got {}", t[0]));
                }
                Ok(t[0])
            }
            Op::Cholesky | Op::EigVecs => {
                square(t[0])?;
                Ok(t[0])
            }
            Op::EigVals => {
                square(t[0])?;
                Ty::new(Real, t[0].rows, 1)
            }
            Op::Pack(r, c) => {
                for x in &t {
                    want(*x, t[0].kind)?;
                    if !x.is_scalar() {
                        return err(format!("matrix elements must be scalars, got {x}"));
                    }
                }
                Ty::new(t[0].kind, r, c)
            }
            Op::Index(r, c) => {
                if r >= t[0].rows || c >= t[0].cols {
                    return err(format!("index [{r},{c}] is outside {} (indices start at 0)", t[0]));
                }
                Ty::new(t[0].kind, 1, 1)
            }
            Op::MatMul => {
                want(t[0], Real)?;
                want(t[1], Real)?;
                if t[0].cols != t[1].rows {
                    return err(format!("cannot multiply {} @ {}", t[0], t[1]));
                }
                Ty::new(Real, t[0].rows, t[1].cols)
            }
            Op::Transpose => Ty::new(t[0].kind, t[0].cols, t[0].rows),
            Op::Det => {
                square(t[0])?;
                Ty::new(Real, 1, 1)
            }
            Op::Inv => {
                square(t[0])?;
                Ok(t[0])
            }
            Op::Solve => {
                square(t[0])?;
                want(t[1], Real)?;
                if t[0].rows != t[1].rows {
                    return err(format!("cannot solve {} against {}", t[0], t[1]));
                }
                Ok(t[1])
            }
        }
    }

    /// Everything `roots` depend on, themselves included, in topological order.
    pub fn cone(&self, roots: &[NodeId]) -> Vec<NodeId> {
        self.cone_until(roots, |_| false)
    }

    /// The same, but not looking below nodes where `stop` is true.
    pub fn cone_until(&self, roots: &[NodeId], mut stop: impl FnMut(NodeId) -> bool) -> Vec<NodeId> {
        let mut seen: HashSet<NodeId> = roots.iter().copied().collect();
        let mut stack: Vec<NodeId> = seen.iter().copied().collect();
        while let Some(n) = stack.pop() {
            if stop(n) {
                continue;
            }
            for &a in self.args(n) {
                if seen.insert(a) {
                    stack.push(a);
                }
            }
        }
        let mut v: Vec<NodeId> = seen.into_iter().collect();
        v.sort_unstable();
        v
    }
}
