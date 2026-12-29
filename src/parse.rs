//! The formula language. One statement per line (or `;`), `#` comments.
//!
//!   input x ~ uniform(-1, 1)
//!   input A[3,3] ~ normal(0, 1)
//!   let y = sin(x)^2 + cos(x)^2
//!   contract y: always abs(y - 1) < 1e-9 over 20k
//!   contract y: P(y > 0.5) >= 0.99 over 100k
//!
//!   def rmse(a, b) = sqrt(mean((a - b)^2))
//!
//!   let root = repeat(6, r = 1 -> (r + x / r) / 2)
//!
//!   let area = calc.integrate(t -> t^2, 0, 1, 10)
//!
//! Names are defined once and must be defined before use.
use crate::net::*;
use crate::verify::{Claim, Cmp, Contract, Stat};
use crate::{Error, Result, err};
use std::collections::HashMap;
use std::rc::Rc;

/// A parsed batch. Its nodes are already in the net (anonymous nodes are
/// harmless), but nothing is visible by name until the store applies it.
#[derive(Default, Debug)]
pub struct Staged {
    pub defs: Vec<NewDef>,
    /// (subject, contract, names it mentions)
    pub contracts: Vec<(String, Contract, Vec<String>)>,
    pub funcs: Vec<Func>,
    /// calls already written out, so nested functions do not repeat work
    calls: HashMap<(Callee, Vec<Arg>), NodeId>,
    lambdas: Vec<Rc<Lambda>>,
    steps: usize,
    index: HashMap<String, usize>,
}

/// Something that can be called.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum Callee {
    Named(String),
    Lambda(usize),
}

/// Functions take values and other functions.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum Arg {
    Node(NodeId),
    Func(Callee),
}

/// `t -> t * k`, with what its names meant where it was written.
#[derive(Debug)]
struct Lambda {
    params: Vec<String>,
    body: String,
    env: Env,
    funcs: HashMap<String, Callee>,
    in_func: Option<String>,
}

#[derive(Debug)]
pub struct NewDef {
    pub name: String,
    pub root: NodeId,
    pub text: String,
    pub deps: Vec<String>,
    pub is_input: bool,
}

#[derive(Clone, PartialEq, Debug)]
pub(crate) enum Tok {
    Num(f64),
    Id(String),
    Sym(&'static str),
    End,
}

const SYMBOLS: [&str; 28] = [
    "..", "->",     "=>", "<=", ">=", "==", "!=", "&&", "||", "+", "-", "*", "/", "^", "@", "<", ">", "=", "!", "(", ")", "[",
    "]", ",", ":", "~", ";", "\n",
];
const KEYWORDS: [&str; 12] =
    ["input", "let", "contract", "always", "over", "and", "or", "xor", "not", "implies", "true", "false"];
pub const BUILTINS: [&str; 60] = [
    "abs", "exp", "ln", "sqrt", "sin", "cos", "tan", "atan", "tanh", "sigmoid",
    "floor", "num", "min", "max", "sum", "mean", "norm", "all", "any", "select",
    "transpose", "det", "inv", "solve", "asin", "acos", "sinh", "cosh", "ceil", "round",
    "erf", "erfc", "lgamma", "probit", "mod", "atan2", "gammainc", "betainc", "prod", "argmin",
    "argmax", "sort", "cumsum", "cholesky", "eigvals", "eigvecs", "stack", "rows", "cols", "size",
    "identity", "range", "zeros", "ones", "row", "col", "slice", "relu", "dot", "approx",
];
const MAX_DEPTH: usize = 200;
const MAX_CALLS: usize = 100_000;
/// loop steps written out by one batch
const MAX_STEPS: usize = 100_000;

pub fn is_builtin(name: &str) -> bool {
    BUILTINS.contains(&name) || ["P", "E", "SD", "repeat"].contains(&name)
}

/// Constants cannot be defined, or a later `let pi` would change earlier formulas.
pub fn is_constant(name: &str) -> bool {
    ["pi", "tau"].contains(&name)
}

pub(crate) struct Token {
    pub tok: Tok,
    pub start: usize,
    pub end: usize,
}

pub(crate) fn lex(src: &str) -> Result<Vec<Token>> {
    let b = src.as_bytes();
    let mut out: Vec<Token> = vec![];
    let (mut i, mut nest) = (0, 0i32);
    while i < b.len() {
        let start = i;
        let c = b[i];
        if c == b'#' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if c == b' ' || c == b'\t' || c == b'\r' || (c == b'\n' && nest > 0) {
            i += 1;
            continue;
        }
        let tok = if c.is_ascii_digit() || (c == b'.' && b.get(i + 1).is_some_and(u8::is_ascii_digit)) {
            // `0..1` is a range, not a number
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'_' || (b[i] == b'.' && b.get(i + 1) != Some(&b'.'))) {
                i += 1;
            }
            if i < b.len() && (b[i] | 32) == b'e' {
                let sign = matches!(b.get(i + 1), Some(b'+' | b'-')) as usize;
                if b.get(i + 1 + sign).is_some_and(u8::is_ascii_digit) {
                    i += 1 + sign;
                    while i < b.len() && b[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            let text = src[start..i].replace('_', "");
            let mut x: f64 = text.parse().map_err(|_| at(src, start, &format!("bad number `{text}`")))?;
            // 20k, 1M
            match b.get(i) {
                Some(b'k') => (x, i) = (x * 1e3, i + 1),
                Some(b'M') => (x, i) = (x * 1e6, i + 1),
                // elsewhere a small m could be meant as milli
                Some(b'm') if out.last().is_some_and(|t| t.tok == Tok::Id("over".into())) => (x, i) = (x * 1e6, i + 1),
                _ => {}
            }
            if b.get(i).is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_') {
                return Err(at(src, start, "a number cannot run into a name; write `2*x`"));
            }
            Tok::Num(x)
        } else if c.is_ascii_alphabetic() || c == b'_' {
            while i < b.len()
                && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || (b[i] == b'.' && b.get(i + 1) != Some(&b'.')))
            {
                i += 1;
            }
            Tok::Id(src[start..i].into())
        } else if let Some(s) = SYMBOLS.iter().find(|s| b[i..].starts_with(s.as_bytes())) {
            i += s.len();
            match *s {
                "(" | "[" => nest += 1,
                ")" | "]" => nest -= 1,
                _ => {}
            }
            Tok::Sym(s)
        } else {
            let c = src[i..].chars().next().unwrap();
            return Err(at(src, i, &format!("unexpected character `{c}`")));
        };
        out.push(Token { tok, start, end: i });
    }
    out.push(Token { tok: Tok::End, start: b.len(), end: b.len() });
    Ok(out)
}

fn at(src: &str, pos: usize, msg: &str) -> Error {
    let line = src[..pos].matches('\n').count() + 1;
    let text = src.lines().nth(line - 1).unwrap_or("").trim();
    Error(format!("line {line}: {msg}\n    {text}"))
}

struct Parser<'a> {
    src: &'a str,
    toks: Vec<Token>,
    pos: usize,
    net: &'a mut Net,
    out: Staged,
    deps: Vec<String>,
    /// where formulas are mentioned, as byte ranges
    refs: Vec<(usize, usize)>,
    default_runs: usize,
    depth: usize,
    /// names that mean something else inside a probe
    env: Env,
    /// parameters that stand for functions
    funcs: HashMap<String, Callee>,
    /// loop variables, which are not dependencies
    locals: Vec<String>,
    /// set while reading a function body: only parameters are visible
    in_func: Option<String>,
    /// check a function body without building anything: argument types are
    /// only known at a call
    dry: bool,
}

type Env = HashMap<String, NodeId>;

struct Binding {
    name: String,
    value: NodeId,
    text: String,
}

/// What `with` does to the formulas around some others.
#[derive(Default)]
pub struct Conditions {
    /// every formula that differs, and the node it is now
    pub nodes: HashMap<String, NodeId>,
    /// the formulas given a new value, as written: `= 0.5`, `~ uniform(0, 1)`
    pub given: HashMap<String, String>,
}

pub fn parse(net: &mut Net, src: &str, default_runs: usize) -> Result<Staged> {
    let mut p = Parser::new(net, src, default_runs)?;
    loop {
        while p.eat("\n") || p.eat(";") {}
        if p.peek() == &Tok::End {
            return Ok(p.out);
        }
        let r = p.statement();
        p.locate(r)?;
        if !matches!(p.peek(), Tok::End | Tok::Sym("\n" | ";")) {
            let r = err(format!("unexpected {}", p.shown()));
            p.locate::<()>(r)?;
        }
    }
}

/// A single expression, for observing something without appending it.
pub fn parse_expr(net: &mut Net, src: &str) -> Result<NodeId> {
    parse_expr_in(net, src, &Env::new()).map(|r| r.0)
}

fn parse_expr_in(net: &mut Net, src: &str, env: &Env) -> Result<(NodeId, Vec<String>)> {
    let mut p = Parser::new(net, src, 1)?;
    p.env = env.clone();
    let r = p.expr().and_then(|r| p.finish().map(|_| r));
    Ok((p.locate(r)?, p.deps))
}

/// An expression under conditions, e.g. `x = 0.5, b ~ uniform(0, 1)`.
pub fn parse_expr_with(net: &mut Net, src: &str, with: &str) -> Result<NodeId> {
    let (_, deps) = parse_expr_in(net, src, &Env::new())?;
    let env = conditions(net, &deps, with)?.nodes;
    Ok(parse_expr_in(net, src, &env)?.0)
}

pub fn conditions(net: &mut Net, around: &[String], with: &str) -> Result<Conditions> {
    let mut p = Parser::new(net, with, 1)?;
    let r = p.bindings().and_then(|b| p.finish().map(|_| b));
    let bindings = p.locate(r)?;
    let given = bindings.iter().map(|b| (b.name.clone(), b.text.clone())).collect();
    Ok(Conditions { nodes: rebind(net, around, bindings)?, given })
}

/// One point of a sweep: the swept names with their values, and the probe.
pub struct Point {
    pub at: Vec<(String, f64)>,
    pub probe: String,
}

const MAX_POINTS: usize = 1000;

/// Write out `x in 0..1 step 0.1` as one probe per value. Several ranges make a
/// grid. Without `step` a range is cut into ten. No range gives the probe back.
pub fn expand_sweep(src: &str) -> Result<Vec<Point>> {
    let toks = lex(src)?;
    let mut points = vec![Point { at: vec![], probe: String::new() }];
    let (mut copied, mut i) = (0, 0);
    let mut nest = 0;
    while i + 1 < toks.len() {
        match toks[i].tok {
            Tok::Sym("(" | "[") => nest += 1,
            Tok::Sym(")" | "]") => nest -= 1,
            _ => {}
        }
        let (Tok::Id(name), Tok::Id(word)) = (&toks[i].tok, &toks[i + 1].tok) else {
            i += 1;
            continue;
        };
        // inside brackets, `i in 1..10` belongs to a `repeat`
        if nest != 0 || word != "in" || KEYWORDS.contains(&name.as_str()) {
            i += 1;
            continue;
        }
        let from = toks[i + 1].start;
        i += 2;
        let number = |i: &mut usize| {
            let neg = toks[*i].tok == Tok::Sym("-");
            *i += neg as usize;
            let Tok::Num(x) = toks[*i].tok else {
                return Err(at(src, toks[*i].start.min(src.len()), "a range looks like `x in 0..1 step 0.1`"));
            };
            *i += 1;
            Ok(if neg { -x } else { x })
        };
        let lo = number(&mut i)?;
        if toks[i].tok != Tok::Sym("..") {
            return Err(at(src, from, "a range looks like `x in 0..1 step 0.1`"));
        }
        i += 1;
        let hi = number(&mut i)?;
        let step = if toks[i].tok == Tok::Id("step".into()) {
            i += 1;
            number(&mut i)?
        } else {
            (hi - lo) / 10.0
        };
        let steps = ((hi - lo) / step + 1e-9).floor();
        if !(lo < hi && step > 0.0) {
            return Err(at(src, from, "a range must go up, with a positive step"));
        }
        if (steps + 1.0) * points.len() as f64 > MAX_POINTS as f64 {
            return Err(at(src, from, &format!("a sweep can have at most {MAX_POINTS} points")));
        }
        let before = &src[copied..from];
        copied = toks[i - 1].end;
        let mut next = vec![];
        for p in points {
            for k in 0..=steps as usize {
                let x = grid(lo, step, k as f64);
                let mut at = p.at.clone();
                at.push((name.clone(), x));
                next.push(Point { at, probe: format!("{}{before}= {x}", p.probe) });
            }
        }
        points = next;
    }
    points.iter_mut().for_each(|p| p.probe.push_str(&src[copied..]));
    Ok(points)
}

/// `CLAIM [with BINDINGS] [over N]`
pub fn parse_probe(net: &mut Net, src: &str, default_runs: usize) -> Result<Contract> {
    let mut p = Parser::new(net, src, default_runs)?;
    let r = (|| {
        p.claim()?;
        let deps = std::mem::take(&mut p.deps);
        let bindings = if p.eat("with") { p.bindings()? } else { vec![] };
        let runs = p.runs()?;
        p.finish()?;
        Ok((deps, bindings, runs))
    })();
    let (deps, bindings, runs) = p.locate(r)?;
    if deps.is_empty() {
        return err("a probe must mention at least one formula");
    }
    let env = rebind(net, &deps, bindings)?;
    let mut p = Parser::new(net, src, default_runs)?;
    p.env = env;
    let r = p.claim();
    let (root, claim) = p.locate(r)?;
    Ok(Contract { root, claim, runs, text: src.trim().into() })
}

/// Something to compute without adding it: an expression, or a claim about one.
pub struct Watch {
    pub root: NodeId,
    pub claim: Option<Claim>,
    /// if it says `over N`
    pub runs: Option<usize>,
    /// formulas and inputs it is built from, by name, itself included
    pub uses: Vec<DefId>,
}

/// `EXPR or CLAIM [with BINDINGS] [over N]`. `also` may hold more bindings.
/// Without `always`, something true or false is an expression.
pub fn parse_watch(net: &mut Net, src: &str, also: &str) -> Result<Watch> {
    const UNSAID: usize = usize::MAX;
    fn subject(p: &mut Parser) -> Result<(NodeId, Option<Claim>)> {
        let call = matches!(p.toks.get(p.pos + 1).map(|t| &t.tok), Some(Tok::Sym("(")));
        let is_claim = match p.peek() {
            Tok::Id(s) => s == "always" || call && ["P", "E", "SD"].contains(&s.as_str()),
            _ => false,
        };
        if is_claim { p.claim().map(|(n, c)| (n, Some(c))) } else { Ok((p.expr()?, None)) }
    }
    let mut p = Parser::new(net, src, UNSAID)?;
    let r = (|| {
        subject(&mut p)?;
        let deps = std::mem::take(&mut p.deps);
        let bindings = if p.eat("with") { p.bindings()? } else { vec![] };
        let runs = p.runs()?;
        p.finish()?;
        Ok((deps, bindings, runs))
    })();
    let (deps, mut bindings, runs) = p.locate(r)?;
    if !also.is_empty() {
        let mut p = Parser::new(net, also, 1)?;
        let r = p.bindings().and_then(|b| p.finish().map(|_| b));
        for b in p.locate(r)? {
            if bindings.iter().any(|x| x.name == b.name) {
                return err(format!("`{}` is given twice", b.name));
            }
            bindings.push(b);
        }
    }
    let mut uses: Vec<DefId> = vec![];
    let mut stack: Vec<DefId> = deps.iter().filter_map(|d| net.lookup(d)).collect();
    let mut seen: std::collections::HashSet<DefId> = stack.iter().copied().collect();
    while let Some(d) = stack.pop() {
        uses.push(d);
        stack.extend(net.def(d).deps.iter().copied().filter(|x| seen.insert(*x)));
    }
    let env = rebind(net, &deps, bindings)?;
    let mut p = Parser::new(net, src, UNSAID)?;
    p.env = env;
    let r = subject(&mut p);
    let (root, claim) = p.locate(r)?;
    Ok(Watch { root, claim, runs: Some(runs).filter(|r| *r != UNSAID), uses })
}

/// Rewrite an expression, or a claim, to use other formulas. Loop variables of
/// the same name are left alone.
pub(crate) fn rename(net: &mut Net, text: &str, is_claim: bool, to: &HashMap<String, String>) -> Result<String> {
    let mut p = Parser::new(net, text, 1)?;
    let r = if is_claim { p.claim().and_then(|_| p.runs()).map(|_| ()) } else { p.expr().map(|_| ()) };
    let r = r.and_then(|_| p.finish());
    p.locate(r)?;
    let mut refs = p.refs;
    refs.sort_unstable();
    refs.dedup(); // loop bodies are read once per step
    let (mut out, mut copied) = (String::new(), 0);
    for (a, b) in refs {
        if let Some(new) = to.get(&text[a..b]) {
            out += &text[copied..a];
            out += new;
            copied = b;
        }
    }
    Ok(out + &text[copied..])
}

/// Names an expression or claim mentions.
pub(crate) fn mentions(net: &mut Net, text: &str) -> Result<Vec<String>> {
    let mut p = Parser::new(net, text, 1)?;
    let r = p.claim().and_then(|_| p.runs());
    p.locate(r)?;
    Ok(p.deps)
}

/// The `k`th value of a range; 12 digits hide 0.30000000000000004.
pub(crate) fn grid(lo: f64, step: f64, k: f64) -> f64 {
    let x: f64 = format!("{:.11e}", lo + k * step).parse().unwrap();
    if x.abs() < step * 1e-9 { 0.0 } else { x }
}

/// Replace some formulas everywhere `deps` are built from them. This follows
/// names, not nodes: formulas that merely contain an equal expression share its
/// node, and must not change.
fn rebind(net: &mut Net, deps: &[String], bindings: Vec<Binding>) -> Result<Env> {
    if bindings.is_empty() {
        return Ok(Env::new());
    }
    let mut stack: Vec<DefId> = deps.iter().filter_map(|d| net.lookup(d)).collect();
    let mut cone: std::collections::BTreeSet<DefId> = stack.iter().copied().collect();
    while let Some(d) = stack.pop() {
        for &x in &net.def(d).deps {
            if cone.insert(x) {
                stack.push(x);
            }
        }
    }
    for Binding { name, .. } in &bindings {
        if !net.lookup(name).is_some_and(|d| cone.contains(&d)) {
            return err(format!("`{name}` does not feed into {}, so fixing it changes nothing", deps.join(", ")));
        }
    }
    let mut env: Env = bindings.into_iter().map(|b| (b.name, b.value)).collect();
    // definition order: whatever a formula uses has been rebuilt before it
    for d in cone {
        let def = net.def(d);
        if env.contains_key(&def.name) || !def.deps.iter().any(|x| env.contains_key(&net.def(*x).name)) {
            continue;
        }
        let (name, text) = (def.name.clone(), def.text.clone());
        let root = parse_expr_in(net, &text, &env)?.0;
        env.insert(name, root);
    }
    Ok(env)
}

impl<'a> Parser<'a> {
    fn new(net: &'a mut Net, src: &'a str, default_runs: usize) -> Result<Self> {
        let toks = lex(src)?;
        Ok(Parser { src, toks, pos: 0, net, out: Staged::default(), deps: vec![], refs: vec![], default_runs, depth: 0, env: Env::new(), funcs: HashMap::new(), locals: vec![], in_func: None, dry: false })
    }
    fn locate<T>(&self, r: Result<T>) -> Result<T> {
        let prev = &self.toks[self.pos.saturating_sub(1)];
        r.map_err(|e| at(self.src, prev.start, &e.0))
    }
    fn peek(&self) -> &Tok {
        &self.toks[self.pos].tok
    }
    fn shown(&self) -> String {
        let t = &self.toks[self.pos];
        match t.tok {
            Tok::End => "end of input".into(),
            Tok::Sym("\n") => "end of line".into(),
            _ => format!("`{}`", &self.src[t.start..t.end]),
        }
    }
    fn next(&mut self) -> Tok {
        let t = self.peek().clone();
        self.pos = (self.pos + 1).min(self.toks.len() - 1);
        t
    }
    fn eat(&mut self, s: &str) -> bool {
        let hit = match self.peek() {
            Tok::Sym(x) => *x == s,
            Tok::Id(x) => x == s,
            _ => false,
        };
        if hit {
            self.next();
        }
        hit
    }
    fn need(&mut self, s: &str) -> Result<()> {
        if self.eat(s) { Ok(()) } else { err(format!("expected `{s}`, found {}", self.shown())) }
    }
    fn text_from(&self, start: usize) -> String {
        let (a, b) = (self.toks[start].start, self.toks[self.pos - 1].end);
        // drop comments and line breaks inside brackets
        let lines = self.src[a..b].lines().map(|l| l.split('#').next().unwrap().trim());
        lines.filter(|l| !l.is_empty()).collect::<Vec<_>>().join(" ")
    }
    fn name(&mut self) -> Result<String> {
        match self.peek() {
            Tok::Id(s) if !KEYWORDS.contains(&s.as_str()) => {
                let s = s.clone();
                self.next();
                Ok(s)
            }
            _ => err(format!("expected a name, found {}", self.shown())),
        }
    }
    fn number(&mut self) -> Result<f64> {
        let neg = self.eat("-");
        match self.peek() {
            Tok::Num(x) => {
                let x = if neg { -*x } else { *x };
                self.next();
                Ok(x)
            }
            _ => err(format!("expected a number, found {}", self.shown())),
        }
    }
    fn whole(&mut self) -> Result<u32> {
        let x = self.number()?;
        if x < 0.0 || x.fract() != 0.0 || x > u32::MAX as f64 {
            return err(format!("expected a whole number, got {x}"));
        }
        Ok(x as u32)
    }

    fn statement(&mut self) -> Result<()> {
        self.deps.clear();
        if self.eat("input") {
            self.input()
        } else if self.eat("let") {
            let name = self.name()?;
            self.need("=")?;
            let start = self.pos;
            let root = self.expr()?;
            let (text, deps) = (self.text_from(start), std::mem::take(&mut self.deps));
            self.define(NewDef { name, root, text, deps, is_input: false })
        } else if self.eat("def") {
            self.func()
        } else if self.eat("contract") {
            self.contract()
        } else {
            err(format!("expected `input`, `let`, `def` or `contract`, found {}", self.shown()))
        }
    }

    fn input(&mut self) -> Result<()> {
        let name = self.name()?;
        let (mut rows, mut cols) = (1, 1);
        if self.eat("[") {
            rows = self.whole()?;
            if self.eat(",") {
                cols = self.whole()?;
            }
            self.need("]")?;
        }
        self.need("~")?;
        let start = self.pos;
        let dist = self.dist()?;
        let text = self.text_from(start);
        let root = self.net.input(&name, dist, rows, cols)?;
        self.define(NewDef { name, root, text, deps: vec![], is_input: true })
    }

    fn dist(&mut self) -> Result<Dist> {
        let kind = self.name()?;
        self.need("(")?;
        let mut a = vec![self.number()?];
        while self.eat(",") {
            a.push(self.number()?);
        }
        self.need(")")?;
        Ok(match (kind.as_str(), a.as_slice()) {
            ("uniform", &[a, b]) => Dist::Uniform(a, b),
            ("normal", &[m, s]) => Dist::Normal(m, s),
            ("integer", &[a, b]) => Dist::Integer(a, b),
            ("bernoulli", &[p]) => Dist::Bernoulli(p),
            _ => {
                return err(
                    "distributions are uniform(lo, hi), normal(mean, sd), integer(lo, hi), bernoulli(p)",
                );
            }
        })
    }

    fn define(&mut self, d: NewDef) -> Result<()> {
        if self.find_func(&d.name).is_some() {
            return err(format!("`{}` is already a function", d.name));
        }
        // Repeating an identical definition is fine: agents often share a preamble.
        let existing = match self.out.index.get(&d.name) {
            Some(&i) => Some(self.out.defs[i].root),
            None => self.net.lookup(&d.name).map(|i| self.net.def(i).root),
        };
        if existing.is_some_and(|r| r != d.root) {
            return err(format!("`{}` is already defined differently; definitions never change", d.name));
        }
        if !self.out.index.contains_key(&d.name) {
            self.out.index.insert(d.name.clone(), self.out.defs.len());
            self.out.defs.push(d);
        }
        Ok(())
    }

    fn func(&mut self) -> Result<()> {
        let name = self.name()?;
        if self.out.index.contains_key(&name) || self.net.lookup(&name).is_some() {
            return err(format!("`{name}` is already a formula"));
        }
        self.need("(")?;
        let mut params = vec![self.name()?];
        while self.eat(",") {
            params.push(self.name()?);
        }
        self.need(")")?;
        if (1..params.len()).any(|i| params[..i].contains(&params[i])) {
            return err("parameters must have different names");
        }
        self.need("=")?;
        let start = self.pos;
        self.env = params.iter().map(|p| (p.clone(), 0)).collect();
        (self.in_func, self.dry) = (Some(name.clone()), true);
        self.expr()?;
        (self.in_func, self.dry) = (None, false);
        self.env.clear();
        let f = Func { name, params, body: self.text_from(start), agent: String::new() };
        match self.find_func(&f.name) {
            Some(old) if old.params == f.params && old.body == f.body => Ok(()),
            Some(_) => err(format!("`{}` is already defined differently; definitions never change", f.name)),
            None => {
                self.out.funcs.push(f);
                Ok(())
            }
        }
    }

    fn find_func(&self, name: &str) -> Option<&Func> {
        self.out.funcs.iter().find(|f| f.name == name).or_else(|| self.net.funcs.get(name))
    }

    fn apply(&mut self, callee: Callee, args: Vec<Arg>) -> Result<NodeId> {
        let (label, lambda) = match &callee {
            Callee::Lambda(i) => ("function argument".to_string(), self.out.lambdas[*i].clone()),
            // looked up before the built-in ones, so a function added to the
            // language later cannot change what an existing network means
            Callee::Named(name) => match self.find_func(name) {
                Some(f) => {
                    let (params, body) = (f.params.clone(), f.body.clone());
                    let in_func = Some(name.clone());
                    (name.clone(), Rc::new(Lambda { params, body, env: Env::new(), funcs: HashMap::new(), in_func }))
                }
                None => {
                    let name = name.clone();
                    let nodes = args.iter().map(|a| match a {
                        Arg::Node(n) => Ok(*n),
                        Arg::Func(_) => err(format!("`{name}` takes values, not functions")),
                    });
                    return self.call(&name, &nodes.collect::<Result<Vec<_>>>()?);
                }
            },
        };
        if lambda.params.len() != args.len() {
            return err(format!("`{label}` takes {} argument(s), got {}", lambda.params.len(), args.len()));
        }
        if self.dry {
            return Ok(0);
        }
        let key = (callee, args);
        if let Some(&n) = self.out.calls.get(&key) {
            return Ok(n);
        }
        if self.out.calls.len() >= MAX_CALLS || self.depth >= MAX_DEPTH {
            return err(format!("`{label}` expands into too many nested calls"));
        }
        // Write out the body with the arguments in place of the parameters.
        let mut p = Parser::new(self.net, &lambda.body, self.default_runs)?;
        (p.env, p.funcs, p.in_func) = (lambda.env.clone(), lambda.funcs.clone(), lambda.in_func.clone());
        for (name, a) in lambda.params.iter().zip(&key.1) {
            p.env.remove(name);
            p.funcs.remove(name);
            match a {
                Arg::Node(n) => drop(p.env.insert(name.clone(), *n)),
                Arg::Func(f) => drop(p.funcs.insert(name.clone(), f.clone())),
            }
        }
        p.depth = self.depth + 1;
        // the body may call other functions of this batch
        std::mem::swap(&mut p.out, &mut self.out);
        let r = p.expr();
        std::mem::swap(&mut p.out, &mut self.out);
        let n = r.map_err(|e| if e.0.starts_with("in `") { e } else { Error(format!("in `{label}`: {e}")) })?;
        self.out.calls.insert(key, n);
        Ok(n)
    }

    /// A value, the name of a function, or `t -> ...` / `(a, b) -> ...`.
    fn argument(&mut self) -> Result<Arg> {
        let tok = |i: usize| self.toks.get(self.pos + i).map_or(&Tok::End, |t| &t.tok);
        // is this a parameter list?
        let mut params = vec![];
        if let (Tok::Id(p), Tok::Sym("->")) = (tok(0), tok(1)) {
            params.push(p.clone());
        } else if tok(0) == &Tok::Sym("(") {
            let mut i = 1;
            while let (Tok::Id(p), Tok::Sym(s @ ("," | ")"))) = (tok(i), tok(i + 1)) {
                params.push(p.clone());
                i += 2;
                if *s == ")" {
                    break;
                }
            }
            if tok(i) != &Tok::Sym("->") {
                params.clear();
            }
        }
        if !params.is_empty() {
            return self.lambda(params);
        }
        if let (Tok::Id(name), Tok::Sym("," | ")")) = (tok(0), tok(1))
            && !self.env.contains_key(name)
        {
            let name = name.clone();
            let known = self.find_func(&name).is_some() || BUILTINS.contains(&name.as_str());
            let f = match self.funcs.get(&name) {
                Some(f) => Some(f.clone()),
                None if known && self.resolve(&name).is_err() => Some(Callee::Named(name)),
                None => None,
            };
            if let Some(f) = f {
                self.next();
                return Ok(Arg::Func(f));
            }
        }
        Ok(Arg::Node(self.expr()?))
    }

    fn lambda(&mut self, params: Vec<String>) -> Result<Arg> {
        if let Some(k) = params.iter().find(|p| KEYWORDS.contains(&p.as_str())) {
            return err(format!("`{k}` cannot be a parameter"));
        }
        if (1..params.len()).any(|i| params[..i].contains(&params[i])) {
            return err("parameters must have different names");
        }
        while !self.eat("->") {
            self.next();
        }
        let start = self.pos;
        let (env, funcs, locals, dry) = (self.env.clone(), self.funcs.clone(), self.locals.len(), self.dry);
        // Read it once here for mistakes and dependencies; it is built when called.
        self.env.extend(params.iter().map(|p| (p.clone(), 0)));
        self.funcs.retain(|n, _| !params.contains(n));
        self.locals.extend(params.iter().cloned());
        self.dry = true;
        self.expr()?;
        self.dry = dry;
        self.locals.truncate(locals);
        (self.env, self.funcs) = (env.clone(), funcs.clone());
        let body = self.text_from(start);
        self.out.lambdas.push(Rc::new(Lambda { params, body, env, funcs, in_func: self.in_func.clone() }));
        Ok(Arg::Func(Callee::Lambda(self.out.lambdas.len() - 1)))
    }

    // ---- building nodes, unless only checking ----

    fn node(&mut self, op: Op, args: &[NodeId]) -> Result<NodeId> {
        if self.dry { Ok(0) } else { self.net.node(op, args) }
    }

    fn constant(&mut self, rows: u32, cols: u32, kind: Kind, v: Vec<f64>) -> Result<NodeId> {
        if self.dry { Ok(0) } else { self.net.constant(rows, cols, kind, v) }
    }

    fn contract(&mut self) -> Result<()> {
        let subject = self.name()?;
        self.resolve(&subject)?;
        self.need(":")?;
        let start = self.pos;
        let (root, claim) = self.claim()?;
        let runs = self.runs()?;
        let text = self.text_from(start);
        let mentions = std::mem::take(&mut self.deps);
        self.out.contracts.push((subject, Contract { root, claim, runs, text }, mentions));
        Ok(())
    }

    fn runs(&mut self) -> Result<usize> {
        let runs = if self.eat("over") { self.whole()? as usize } else { self.default_runs };
        self.eat("runs");
        Ok(runs)
    }

    fn claim(&mut self) -> Result<(NodeId, Claim)> {
        let stat = match (self.peek(), self.toks.get(self.pos + 1).map(|t| &t.tok)) {
            (Tok::Id(s), Some(Tok::Sym("("))) => match s.as_str() {
                "P" => Some(Stat::P),
                "E" => Some(Stat::E),
                "SD" => Some(Stat::SD),
                _ => None,
            },
            _ => None,
        };
        let (mut root, claim);
        if let Some(stat) = stat {
            self.next();
            self.need("(")?;
            root = self.expr()?;
            self.need(")")?;
            let cmp = match self.next() {
                Tok::Sym("<") => Cmp::Lt,
                Tok::Sym("<=") => Cmp::Le,
                Tok::Sym(">") => Cmp::Gt,
                Tok::Sym(">=") => Cmp::Ge,
                _ => return err(format!("expected <, <=, > or >= after {stat:?}(...)")),
            };
            claim = Claim::Stat(stat, cmp, self.number()?.to_bits());
            let want = if stat == Stat::P { Kind::Bool } else { Kind::Real };
            let ty = self.net.ty(root);
            if ty.kind != want || !ty.is_scalar() {
                return err(format!("{stat:?}(...) needs a {want:?} scalar, got {ty}").replace("Bool", "bool").replace("Real", "real"));
            }
        } else {
            self.eat("always");
            root = self.expr()?;
            claim = Claim::Always;
            let ty = self.net.ty(root);
            if ty.kind != Kind::Bool {
                return err(format!("a contract must be true or false, got {ty}"));
            }
            if !ty.is_scalar() {
                root = self.net.node(Op::Red(Red::All), &[root])?;
            }
        }
        Ok((root, claim))
    }

    /// `with x = 0.5, b ~ uniform(0, 1)`
    fn bindings(&mut self) -> Result<Vec<Binding>> {
        let mut out: Vec<Binding> = vec![];
        loop {
            let name = self.name()?;
            let ty = self.net.ty(self.resolve(&name)?);
            if out.iter().any(|b| b.name == name) {
                return err(format!("`{name}` is given twice"));
            }
            let start = self.pos;
            let value = if self.eat("~") {
                let dist = self.dist()?;
                // its own stream: independent of the original `name`
                self.net.input(&format!("with {name}"), dist, ty.rows, ty.cols)?
            } else {
                self.need("=")?;
                let v = self.expr()?;
                if self.net.ty(v).is_scalar() && !ty.is_scalar() && self.net.ty(v).kind == ty.kind {
                    // spread a scalar over the whole matrix
                    let ones = self.net.constant(ty.rows, ty.cols, ty.kind, vec![1.0; ty.size()])?;
                    self.bin(if ty.kind == Kind::Real { Bin::Mul } else { Bin::And }, ones, v)?
                } else {
                    v
                }
            };
            if self.net.ty(value) != ty {
                return err(format!("`{name}` is {ty}, but was given {}", self.net.ty(value)));
            }
            out.push(Binding { name, value, text: self.text_from(start) });
            if !self.eat(",") {
                return Ok(out);
            }
        }
    }

    fn finish(&self) -> Result<()> {
        if self.peek() == &Tok::End { Ok(()) } else { err(format!("unexpected {}", self.shown())) }
    }

    fn resolve(&self, name: &str) -> Result<NodeId> {
        if let Some(&n) = self.env.get(name) {
            return Ok(n);
        }
        if self.funcs.contains_key(name) {
            return err(format!("`{name}` is a function here, not a value; call it"));
        }
        if let Some(f) = &self.in_func {
            return err(format!("`{name}` is not a parameter of `{f}`; pass it in as an argument"));
        }
        if let Some(&i) = self.out.index.get(name) {
            return Ok(self.out.defs[i].root);
        }
        match self.net.lookup(name) {
            Some(d) => Ok(self.net.def(d).root),
            None => err(format!("`{name}` is not defined yet; formulas can only use earlier ones (no loops)")),
        }
    }

    // ---- expressions, loosest binding first ----

    fn expr(&mut self) -> Result<NodeId> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return err("expression is nested too deeply; name some of its parts");
        }
        let a = self.binary(0)?;
        let r = if self.eat("=>") || self.eat("implies") {
            let b = self.expr()?;
            self.bin(Bin::Implies, a, b)
        } else {
            Ok(a)
        };
        self.depth -= 1;
        r
    }

    fn bin(&mut self, op: Bin, a: NodeId, b: NodeId) -> Result<NodeId> {
        self.node(Op::Bin(op), &[a, b])
    }

    fn binary(&mut self, level: usize) -> Result<NodeId> {
        use Bin::*;
        const LEVELS: [&[(&str, Bin)]; 5] = [
            &[("or", Or), ("||", Or), ("xor", Xor)],
            &[("and", And), ("&&", And)],
            &[("<", Lt), ("<=", Le), (">", Gt), (">=", Ge), ("==", Eq), ("!=", Ne)],
            &[("+", Add), ("-", Sub)],
            &[("*", Mul), ("/", Div)],
        ];
        if level == LEVELS.len() {
            return self.unary();
        }
        if level == 2 && (self.eat("not") || self.eat("!")) {
            self.depth += 1;
            if self.depth > MAX_DEPTH {
                return err("expression is nested too deeply; name some of its parts");
            }
            let a = self.binary(2)?;
            self.depth -= 1;
            return self.node(Op::Un(Un::Not), &[a]);
        }
        let mut a = self.binary(level + 1)?;
        let mut compared = false;
        loop {
            if level == 4 && self.eat("@") {
                let b = self.binary(level + 1)?;
                a = self.node(Op::MatMul, &[a, b])?;
                continue;
            }
            let Some((_, op)) = LEVELS[level].iter().find(|(s, _)| self.eat(s)) else { return Ok(a) };
            if level == 2 && std::mem::replace(&mut compared, true) {
                return err("comparisons do not chain; write `a < b and b < c`");
            }
            let b = self.binary(level + 1)?;
            a = self.bin(*op, a, b)?;
        }
    }

    fn unary(&mut self) -> Result<NodeId> {
        let mut neg = false;
        while self.eat("-") {
            neg = !neg;
        }
        let a = self.power()?;
        if !neg || self.dry {
            return Ok(a);
        }
        if let Op::Const(c) = self.net.op(a) {
            let (t, v) = (self.net.ty(a), self.net.const_data(c).iter().map(|x| -x).collect());
            if t.kind == Kind::Real {
                return self.constant(t.rows, t.cols, t.kind, v);
            }
        }
        self.node(Op::Un(Un::Neg), &[a])
    }

    fn power(&mut self) -> Result<NodeId> {
        let a = self.postfix()?;
        if !self.eat("^") {
            return Ok(a);
        }
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return err("expression is nested too deeply; name some of its parts");
        }
        let b = self.unary()?;
        self.depth -= 1;
        self.bin(Bin::Pow, a, b)
    }

    fn postfix(&mut self) -> Result<NodeId> {
        let mut a = self.atom()?;
        while self.eat("[") {
            let r = self.known("an index")?;
            let c = if self.eat(",") { self.known("an index")? } else { 0 };
            self.need("]")?;
            a = self.node(Op::Index(r, c), &[a])?;
        }
        Ok(a)
    }

    fn atom(&mut self) -> Result<NodeId> {
        if let Tok::Num(x) = *self.peek() {
            self.next();
            return self.constant(1, 1, Kind::Real, vec![x]);
        }
        if self.eat("(") {
            let a = self.expr()?;
            self.need(")")?;
            return Ok(a);
        }
        if self.eat("[") {
            return self.matrix();
        }
        for (word, v) in [("true", 1.0), ("false", 0.0)] {
            if self.eat(word) {
                return self.constant(1, 1, Kind::Bool, vec![v]);
            }
        }
        let name = self.name()?;
        if self.eat("(") {
            if name == "repeat" && self.find_func(&name).is_none() {
                return self.repeat();
            }
            let mut args = vec![self.argument()?];
            while self.eat(",") {
                args.push(self.argument()?);
            }
            self.need(")")?;
            let callee = match self.funcs.get(&name) {
                Some(f) => f.clone(),
                // a parameter of the function being defined: checked when called
                None if self.dry && self.in_func.is_some() && self.env.contains_key(&name) => return Ok(0),
                None => Callee::Named(name),
            };
            return self.apply(callee, args);
        }
        if is_constant(&name) && !self.env.contains_key(&name) && self.net.lookup(&name).is_none() {
            let x = if name == "pi" { std::f64::consts::PI } else { std::f64::consts::TAU };
            return self.constant(1, 1, Kind::Real, vec![x]);
        }
        let n = self.resolve(&name)?;
        if !self.locals.contains(&name) {
            let t = &self.toks[self.pos - 1];
            self.refs.push((t.start, t.end));
        }
        if !self.deps.contains(&name) && !self.locals.contains(&name) {
            self.deps.push(name);
        }
        Ok(n)
    }

    /// A whole number that does not depend on any input.
    fn known(&mut self, what: &str) -> Result<u32> {
        let n = self.expr()?;
        self.known_value(n, what)
    }

    fn known_value(&mut self, n: NodeId, what: &str) -> Result<u32> {
        if self.dry {
            return Ok(0);
        }
        if !self.net.ty(n).is_scalar() || self.net.ty(n).kind != Kind::Real {
            return err(format!("{what} must be a whole number, got {}", self.net.ty(n)));
        }
        let x = match self.net.op(n) {
            Op::Const(c) => self.net.const_data(c)[0],
            _ if self.net.cone(&[n]).iter().any(|&m| matches!(self.net.op(m), Op::Input(_))) => {
                return err(format!("{what} must be a known number, but this one is random"));
            }
            _ => crate::eval::sample(self.net, &[n], 1, 0)?[0][0],
        };
        if !(x >= 0.0 && x.fract() == 0.0 && x <= u32::MAX as f64) {
            return err(format!("{what} must be a whole number from 0, got {x}"));
        }
        Ok(x as u32)
    }

    /// `repeat(HOW, x = START -> NEXT, y = START -> NEXT, ...)` where HOW is a
    /// count, `i in 1..10` or `e in vector`. All variables step together and the
    /// value is the first one at the end. The steps are written out one after
    /// another, so the network itself never contains a loop.
    fn repeat(&mut self) -> Result<NodeId> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return err("expression is nested too deeply; name some of its parts");
        }
        enum Over {
            Range(u32, u32),
            Items(NodeId),
        }
        // --- how often ---
        let named = self.toks.get(self.pos + 1).is_some_and(|t| t.tok == Tok::Id("in".into()));
        let counter = if named { Some(self.name()?) } else { None };
        let over = if named {
            self.need("in")?;
            let start = self.pos;
            let items = self.expr()?;
            if self.peek() == &Tok::Sym("..") {
                self.pos = start;
                let lo = self.known("a range")?;
                self.need("..")?;
                Over::Range(lo, self.known("a range")?)
            } else {
                Over::Items(items)
            }
        } else {
            match self.known("a repeat count")? {
                0 => Over::Range(1, 0),
                n => Over::Range(1, n),
            }
        };
        // --- the variables; updates are read later, when all names are known ---
        let (mut names, mut values, mut updates) = (vec![], vec![], vec![]);
        while self.eat(",") {
            let name = self.name()?;
            if names.contains(&name) || counter.as_ref() == Some(&name) {
                return err(format!("`{name}` is used twice in one repeat"));
            }
            self.need("=")?;
            values.push(self.expr()?);
            self.need("->")?;
            names.push(name);
            updates.push(self.pos);
            let mut nest = 0;
            loop {
                match self.peek() {
                    Tok::Sym("(" | "[") => nest += 1,
                    Tok::Sym("," | ")") if nest == 0 => break,
                    Tok::Sym(")" | "]") => nest -= 1,
                    Tok::End => return err("`repeat(` is never closed"),
                    _ => {}
                }
                self.next();
            }
        }
        if names.is_empty() {
            return err("repeat looks like `repeat(10, x = 1 -> x / 2)`");
        }
        self.need(")")?;
        let end = self.pos;

        // --- write out the steps ---
        let outer = self.env.clone();
        let known_locals = self.locals.len();
        self.locals.extend(names.iter().chain(&counter).cloned());
        let step = |p: &mut Self, values: &[NodeId], count: NodeId| -> Result<Vec<NodeId>> {
            p.env.extend(names.iter().cloned().zip(values.iter().copied()));
            if let Some(c) = &counter {
                p.env.insert(c.clone(), count);
            }
            let mut next = vec![];
            for &at in &updates {
                p.pos = at;
                next.push(p.expr()?);
                if !matches!(p.peek(), Tok::Sym("," | ")")) {
                    return err(format!("unexpected {}", p.shown()));
                }
            }
            Ok(next)
        };
        // Once without building, so mistakes show even if there are no steps.
        let was_dry = std::mem::replace(&mut self.dry, true);
        step(self, &values, 0)?;
        self.dry = was_dry;
        if !self.dry {
            let (lo, steps) = match over {
                Over::Range(lo, hi) => (lo, (hi as u64 + 1).saturating_sub(lo as u64) as usize),
                Over::Items(v) => (0, self.net.ty(v).size()),
            };
            for k in 0..steps {
                self.out.steps += 1;
                if self.out.steps > MAX_STEPS {
                    return err(format!("loops may take at most {MAX_STEPS} steps in one batch"));
                }
                let count = match over {
                    _ if counter.is_none() => 0,
                    Over::Range(..) => self.net.scalar((lo as usize + k) as f64)?,
                    Over::Items(v) => {
                        let cols = self.net.ty(v).cols;
                        self.net.node(Op::Index(k as u32 / cols, k as u32 % cols), &[v])?
                    }
                };
                values = step(self, &values, count).map_err(|e| Error(format!("in step {} of repeat: {e}", k + 1)))?;
            }
        }
        self.locals.truncate(known_locals);
        self.env = outer;
        self.pos = end;
        self.depth -= 1;
        Ok(values[0])
    }

    /// `[a, b]` is a column vector, `[[a, b], [c, d]]` a matrix.
    fn matrix(&mut self) -> Result<NodeId> {
        let (mut cells, mut rows, mut cols) = (vec![], 0u32, 1u32);
        let nested = self.peek() == &Tok::Sym("[");
        loop {
            if nested {
                self.need("[")?;
                let before = cells.len();
                cells.push(self.expr()?);
                while self.eat(",") {
                    cells.push(self.expr()?);
                }
                self.need("]")?;
                let width = (cells.len() - before) as u32;
                if rows > 0 && width != cols {
                    return err("matrix rows must have the same length");
                }
                cols = width;
            } else {
                cells.push(self.expr()?);
            }
            rows += 1;
            if !self.eat(",") {
                break;
            }
        }
        self.need("]")?;
        if self.dry {
            return Ok(0);
        }
        // all-constant literals become one constant node
        let kind = self.net.ty(cells[0]).kind;
        let fixed: Option<Vec<f64>> = cells
            .iter()
            .map(|&c| match self.net.op(c) {
                Op::Const(i) if self.net.ty(c).is_scalar() && self.net.ty(c).kind == kind => {
                    Some(self.net.const_data(i)[0])
                }
                _ => None,
            })
            .collect();
        match fixed {
            Some(v) => self.constant(rows, cols, kind, v),
            None => self.node(Op::Pack(rows, cols), &cells),
        }
    }

    fn call(&mut self, name: &str, a: &[NodeId]) -> Result<NodeId> {
        let op = match (name, a.len()) {
            ("abs", 1) => Op::Un(Un::Abs),
            ("exp", 1) => Op::Un(Un::Exp),
            ("ln", 1) => Op::Un(Un::Ln),
            ("sqrt", 1) => Op::Un(Un::Sqrt),
            ("sin", 1) => Op::Un(Un::Sin),
            ("cos", 1) => Op::Un(Un::Cos),
            ("tan", 1) => Op::Un(Un::Tan),
            ("atan", 1) => Op::Un(Un::Atan),
            ("tanh", 1) => Op::Un(Un::Tanh),
            ("sigmoid", 1) => Op::Un(Un::Sigmoid),
            ("floor", 1) => Op::Un(Un::Floor),
            ("num", 1) => Op::Un(Un::Num),
            ("min", 2) => Op::Bin(Bin::Min),
            ("max", 2) => Op::Bin(Bin::Max),
            ("sum", 1) => Op::Red(Red::Sum),
            ("mean", 1) => Op::Red(Red::Mean),
            ("min", 1) => Op::Red(Red::Min),
            ("max", 1) => Op::Red(Red::Max),
            ("norm", 1) => Op::Red(Red::Norm),
            ("all", 1) => Op::Red(Red::All),
            ("any", 1) => Op::Red(Red::Any),
            ("select", 3) => Op::Select,
            ("transpose", 1) => Op::Transpose,
            ("det", 1) => Op::Det,
            ("inv", 1) => Op::Inv,
            ("solve", 2) => Op::Solve,
            ("asin", 1) => Op::Un(Un::Asin),
            ("acos", 1) => Op::Un(Un::Acos),
            ("sinh", 1) => Op::Un(Un::Sinh),
            ("cosh", 1) => Op::Un(Un::Cosh),
            ("ceil", 1) => Op::Un(Un::Ceil),
            ("round", 1) => Op::Un(Un::Round),
            ("erf", 1) => Op::Un(Un::Erf),
            ("erfc", 1) => Op::Un(Un::Erfc),
            ("lgamma", 1) => Op::Un(Un::LnGamma),
            ("probit", 1) => Op::Un(Un::Probit),
            ("mod", 2) => Op::Bin(Bin::Mod),
            ("atan2", 2) => Op::Bin(Bin::Atan2),
            ("gammainc", 2) => Op::Bin(Bin::GammaInc),
            ("betainc", 3) => Op::BetaInc,
            ("prod", 1) => Op::Red(Red::Prod),
            ("argmin", 1) => Op::Red(Red::ArgMin),
            ("argmax", 1) => Op::Red(Red::ArgMax),
            ("sort", 1) => Op::Sort,
            ("cumsum", 1) => Op::CumSum,
            ("cholesky", 1) => Op::Cholesky,
            ("eigvals", 1) => Op::EigVals,
            ("eigvecs", 1) => Op::EigVecs,
            ("stack", 2) => Op::Stack,
            ("rows", 1) | ("cols", 1) | ("size", 1) => {
                if self.dry {
                    return Ok(0);
                }
                let t = self.net.ty(a[0]);
                let n = match name {
                    "rows" => t.rows as usize,
                    "cols" => t.cols as usize,
                    _ => t.size(),
                };
                return self.constant(1, 1, Kind::Real, vec![n as f64]);
            }
            ("identity", 1) | ("range", 1) | ("zeros", 1) | ("zeros", 2) | ("ones", 1) | ("ones", 2) => {
                let rows = self.known_value(a[0], "a size")?;
                let cols = match (name, a.get(1)) {
                    ("identity", _) => rows,
                    (_, Some(c)) => self.known_value(*c, "a size")?,
                    _ => 1,
                };
                if self.dry {
                    return Ok(0);
                }
                let size = Ty::new(Kind::Real, rows, cols)?.size();
                let v = (0..size).map(|i| match name {
                    "identity" => (i % (rows as usize + 1) == 0) as u8 as f64,
                    "range" => i as f64,
                    "ones" => 1.0,
                    _ => 0.0,
                });
                return self.constant(rows, cols, Kind::Real, v.collect());
            }
            ("row", 2) | ("col", 2) | ("slice", 3) => {
                let i = self.known_value(a[1], "an index")?;
                let j = if a.len() == 3 { self.known_value(a[2], "an index")? } else { i };
                if self.dry {
                    return Ok(0);
                }
                let t = self.net.ty(a[0]);
                if j < i {
                    return err("a slice must end at or after its start");
                }
                if name == "row" {
                    let r = self.node(Op::Slice(i, 0, 1, t.cols), &a[..1])?;
                    return self.node(Op::Transpose, &[r]);
                }
                // `slice(v, from, to)` keeps rows from..to, both included
                let op = if name == "col" { Op::Slice(0, i, t.rows, 1) } else { Op::Slice(i, 0, j - i + 1, t.cols) };
                return self.node(op, &a[..1]);
            }
            ("relu", 1) => {
                let zero = self.constant(1, 1, Kind::Real, vec![0.0])?;
                return self.bin(Bin::Max, a[0], zero);
            }
            ("dot", 2) => {
                let m = self.bin(Bin::Mul, a[0], a[1])?;
                return self.node(Op::Red(Red::Sum), &[m]);
            }
            ("approx", 3) => {
                let d = self.bin(Bin::Sub, a[0], a[1])?;
                let d = self.node(Op::Un(Un::Abs), &[d])?;
                return self.bin(Bin::Le, d, a[2]);
            }
            _ => return err(format!("no function `{name}` taking {} argument(s)", a.len())),
        };
        self.node(op, a)
    }
}
