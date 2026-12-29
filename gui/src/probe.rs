//! Expressions and claims about the network, one per line and shown side by
//! side, computed again whenever they, one of the values they are built from, or
//! the current run changes. They can also be sampled over many runs, with the
//! same results as `observe` and `probe`.
use crate::bits;
use crate::play::{Format, Play, cells, show};
use eframe::egui::{self, *};
use mathnet::eval::{Progress, Summary, compile, mix, sample, summarize, trace};
use mathnet::net::{Bin, Dist, Kind, Net, NodeId, Op, Status, Ty, Un};
use mathnet::parse::{parse_expr, parse_watch};
use mathnet::verify::{Claim, judge};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{BuildHasher, RandomState};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub struct Probe {
    id: u64,
    at: Pos2,
    text: String,
    columns: Vec<Column>,
    /// values set by hand, by the name of the formula or input
    fixed: BTreeMap<String, String>,
    /// the network as it is, to start over from
    base: Arc<Net>,
    /// a private copy, since parsing an expression adds operations
    net: Net,
    /// also sample over this many runs
    over: bool,
    runs: usize,
    /// what can be set: the inputs, then the formulas used directly
    parts: Vec<(String, NodeId)>,
    /// the run and network the results belong to
    seen: Option<(u64, u64)>,
    /// the version of the network
    version: Option<u64>,
}

/// One line of the text.
struct Column {
    text: String,
    root: Result<NodeId, String>,
    claim: Option<Claim>,
    /// if the text says `over N`
    said: Option<usize>,
    /// those of the probe's parts that it depends on
    parts: Vec<(String, NodeId)>,
    value: Result<Vec<f64>, String>,
    /// the value without anything set by hand
    plain: Option<Vec<f64>>,
    /// where an undefined value comes from
    why: Option<String>,
    many: Option<(Key, Result<Many, String>)>,
    pending: Option<Job>,
    /// stopped by hand; not started again until something changes
    stopped: Option<Key>,
    /// which element to show, or all together
    element: Option<usize>,
    /// the space its contents took in the last frame
    wide: f32,
}

/// What a sample depends on.
#[derive(Clone, PartialEq)]
struct Key {
    version: Option<u64>,
    text: String,
    runs: usize,
    /// the values set by hand, as bindings
    set: String,
}

/// A computation in the background, stopped when nobody wants it any more.
struct Job {
    key: Key,
    since: Instant,
    progress: Arc<Progress>,
    answer: Receiver<Result<Many, String>>,
}

impl Drop for Job {
    fn drop(&mut self) {
        self.progress.stop.store(true, Ordering::Relaxed);
    }
}

/// The outcome of many runs.
struct Many {
    verdict: Option<(bool, String)>,
    ty: Ty,
    all: Summary,
    /// one by one, if there are only a few
    each: Vec<Summary>,
}

/// The seeds the command line uses for `observe` and for `probe`.
#[derive(Clone, Copy)]
pub struct Seeds {
    pub observe: u64,
    pub probe: u64,
}

/// The least width of a column.
const COLUMN: f32 = 240.0;

/// Computations shorter than this come and go without a sign.
const PATIENCE: Duration = Duration::from_millis(400);

/// More values than this do not fit comfortably in memory.
const MOST_VALUES: usize = 1 << 26;

fn sample_many(base: &Net, key: &Key, seeds: Seeds, progress: &Progress) -> Result<Many, String> {
    let mut net = base.clone();
    let w = parse_watch(&mut net, &key.text, &key.set).map_err(|e| e.0)?;
    let (ty, runs) = (net.ty(w.root), key.runs);
    if ty.size().saturating_mul(runs) > MOST_VALUES {
        return Err(format!("too many values: at most {} runs for {ty}", MOST_VALUES / ty.size()));
    }
    // leave half the machine to the server and the agents
    let threads = std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).max(1));
    let seed = if w.claim.is_some() { seeds.probe } else { seeds.observe };
    let v = compile(&net, &[w.root], runs, seed).run_watched(threads, progress).map_err(|e| e.0)?.remove(0);
    let few = (2..=16).contains(&ty.size());
    Ok(Many {
        verdict: w.claim.map(|c| judge(c, &v)),
        each: (0..if few { ty.size() } else { 0 }).map(|k| summarize(v.iter().skip(k).step_by(ty.size()).copied())).collect(),
        all: summarize(v.into_iter()),
        ty,
    })
}

/// Values the way the language writes them.
fn literal(v: &[f64], ty: Ty) -> String {
    let one = |x: &f64| if ty.kind == Kind::Bool { (*x == 1.0).to_string() } else { x.to_string() };
    let row = |r: &[f64]| format!("[{}]", r.iter().map(one).collect::<Vec<_>>().join(", "));
    match (ty.is_scalar(), ty.cols) {
        (true, _) => one(&v[0]),
        (_, 1) => row(v),
        (_, cols) => format!("[{}]", v.chunks(cols as usize).map(row).collect::<Vec<_>>().join(", ")),
    }
}

impl Probe {
    /// `about` is a formula to start from, by name.
    pub fn new(net: &Net, about: Option<&str>, at: Pos2) -> Probe {
        // its own text can be taken apart; an input only has a name
        let text = about.map(|name| {
            let d = net.def(net.lookup(name).unwrap());
            let whole = matches!(net.op(d.root), Op::Input(_)) || parse_expr(&mut net.clone(), &d.text).is_err();
            if whole { name.into() } else { d.text.clone() }
        });
        Probe {
            // columns appear once it is parsed
            columns: vec![], version: None, over: false, runs: 20_000, base: Arc::default(),
            id: RandomState::new().hash_one(0), at, text: text.unwrap_or_default(), fixed: BTreeMap::new(),
            net: Net::default(), parts: vec![], seen: None,
        }
    }

    fn parse(&mut self, net: &Net) {
        self.base = Arc::new(net.clone());
        self.net = net.clone();
        let mut old = std::mem::take(&mut self.columns);
        let texts = lines(&self.text);
        // unchanged lines keep their results, wherever they went
        let kept: Vec<Option<Column>> = texts.iter()
            .map(|t| old.iter().position(|c| c.text == *t).map(|i| old.remove(i))).collect();
        let mut old = old.into_iter();
        let mut parts: Vec<(String, NodeId)> = vec![];
        let mut uses = vec![];
        for (text, kept) in texts.into_iter().zip(kept) {
            let mut c = kept.or_else(|| old.next()).unwrap_or_else(Column::new);
            let watch = parse_watch(&mut self.net, &text, "").map_err(|e| e.0);
            let net = &self.net;
            (c.text, c.claim, c.said, c.root) = match &watch {
                Ok(w) => (text, w.claim, w.runs, Ok(w.root)),
                Err(e) => (text, None, None, Err(e.clone())),
            };
            // all that it is built from, by name
            let mut its: Vec<(String, NodeId)> = vec![];
            if let Ok(w) = &watch {
                let within: HashSet<NodeId> = net.cone(&[w.root]).into_iter().collect();
                let named = w.uses.iter().map(|d| (net.def(*d).name.clone(), net.def(*d).root));
                its.extend(named.filter(|p| within.contains(&p.1)));
                // the text of a formula is that formula, so look inside it
                let direct = net.cone_until(&[w.root], |n| n != w.root && net.def_of_node(n).is_some());
                let near: HashSet<NodeId> = direct.into_iter().filter(|n| *n != w.root).collect();
                for p in &its {
                    let shown = near.contains(&p.1) || matches!(net.op(p.1), Op::Input(_));
                    if shown && !parts.iter().any(|q| q.0 == p.0) {
                        parts.push(p.clone());
                    }
                }
            }
            uses.push(its);
            self.columns.push(c);
        }
        let net = &self.net;
        parts.sort_by_key(|p| (!matches!(net.op(p.1), Op::Input(_)), net.lookup(&p.0)));
        for (c, its) in self.columns.iter_mut().zip(uses) {
            c.parts = parts.iter().filter(|p| its.contains(p)).cloned().collect();
        }
        self.parts = parts;
    }

    fn compute(&mut self, run: &Play) {
        for c in &mut self.columns {
            c.compute(&self.net, &self.fixed, run);
        }
    }

    /// What to sample over many runs for a column now, if anything.
    fn wanted(&self, c: &Column) -> Option<Key> {
        if c.root.is_err() || !(self.over || c.claim.is_some() || c.said.is_some()) {
            return None;
        }
        let set = c.parts.iter().filter_map(|(name, n)| {
            let ty = self.net.ty(*n);
            Some(read(self.fixed.get(name)?, ty).map(|v| format!("{name} = {}", literal(&v, ty))))
        });
        // a value that cannot be read is reported already
        let set: Vec<String> = set.collect::<Result<_, _>>().ok()?;
        let runs = c.said.unwrap_or(self.runs);
        Some(Key { version: self.version, text: c.text.clone(), runs, set: set.join(", ") })
    }

    fn runs_row(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            if !self.columns.is_empty() && self.columns.iter().all(|c| c.said.is_some()) {
                ui.weak("The number of runs is in the text");
                return;
            }
            // a claim is always about many runs
            let claims = !self.columns.is_empty() && self.columns.iter().all(|c| c.claim.is_some());
            let mut on = self.over || claims;
            let tip = "Also sample over many runs, with the values set below";
            if ui.add_enabled(!claims, Checkbox::new(&mut on, "Over")).on_hover_text(tip).changed() {
                self.over = on;
            }
            let speed = (self.runs as f64 / 100.0).max(1.0);
            if ui.add(DragValue::new(&mut self.runs).range(1..=10_000_000).speed(speed)).changed() {
                self.over = true;
            }
            ui.label("runs");
            for (name, n) in [("1k", 1_000), ("20k", 20_000), ("100k", 100_000), ("1M", 1_000_000)] {
                if ui.small_button(name).clicked() {
                    (self.runs, self.over) = (n, true);
                }
            }
        });
    }

    /// Returns false once it is closed.
    pub fn window(
        &mut self, ctx: &Context, net: &Net, version: u64, seeds: Seeds, run: &Play, format: Format,
    ) -> bool {
        let mut open = true;
        let mut edited = self.version != Some(version);
        let mut changed = false;
        Window::new("Probe").id(Id::unique(("probe", self.id))).open(&mut open).default_pos(self.at)
            .default_size([400.0, 540.0]).min_size([240.0, 120.0])
            .show(ctx, |ui| {
                // make room for a few columns; more can be scrolled to
                ui.set_min_width(COLUMN * self.columns.len().clamp(1, 4) as f32);
                let formula = TextEdit::multiline(&mut self.text).desired_rows(2).desired_width(f32::INFINITY)
                    .font(TextStyle::Monospace).hint_text("Formulas or claims, one per line");
                let tip = "Each line is a column. It is a formula, or a claim:\n  always y < 2\n  P(y > 0) >= 0.4\n  E(y) < 1\n\
                    Add `with x = 0.5` for conditions and `over 100k` for the number of runs.";
                edited |= ui.add(formula).on_hover_text(tip).changed();
                if edited {
                    self.version = Some(version);
                    self.parse(net);
                }
                self.runs_row(ui);
                let n = self.columns.len().max(1) as f32;
                let (all, gap) = (ui.available_width() - 14.0, 16.0);
                let width = ((all - gap * (n - 1.0)) / n).max(COLUMN - gap);
                ScrollArea::both().auto_shrink(false).show(ui, |ui| {
                    ui.scope(|ui| {
                        ui.set_max_width(all);
                        changed |= self.settings(ui, run);
                    });
                    if edited || changed || self.seen != Some((run.run, version)) {
                        self.compute(run);
                        self.seen = Some((run.run, version));
                    }
                    ui.separator();
                    if self.columns.is_empty() {
                        ui.weak("Type a formula, using any names in the network");
                        return;
                    }
                    let keys: Vec<Option<Key>> = self.columns.iter().map(|c| self.wanted(c)).collect();
                    for (c, key) in self.columns.iter_mut().zip(&keys) {
                        c.update(ctx, key.as_ref(), &self.base, seeds);
                    }
                    // row by row, so that the same things are next to each other
                    let widths: Vec<f32> = self.columns.iter_mut().map(|c| std::mem::take(&mut c.wide).max(width)).collect();
                    let mut row = |ui: &mut Ui, name: &str, f: &mut dyn FnMut(&mut Ui, &mut Column, Option<&Key>)| {
                        ui.horizontal_top(|ui| {
                            ui.spacing_mut().item_spacing.x = gap;
                            for (i, (c, key)) in self.columns.iter_mut().zip(&keys).enumerate() {
                                ui.allocate_ui_with_layout(vec2(widths[i], 0.0), Layout::top_down(Align::Min), |ui| {
                                    ui.set_width(widths[i]);
                                    ui.spacing_mut().item_spacing.x = 8.0;
                                    let inner = ui.push_id((name, i), |ui| {
                                        ui.set_max_width(width);
                                        f(ui, c, key.as_ref());
                                    });
                                    // a column is as wide as its widest part, in every row
                                    let wide = inner.response.rect.width();
                                    if wide > c.wide {
                                        c.wide = wide;
                                        if wide > widths[i] + 0.5 {
                                            ui.ctx().request_repaint();
                                        }
                                    }
                                });
                            }
                        });
                    };
                    if n > 1.0 {
                        row(ui, "name", &mut |ui, c, _| {
                            let text = RichText::new(&c.text).monospace().strong();
                            ui.add(Label::new(text).truncate()).on_hover_text(&c.text);
                        });
                    }
                    if keys.iter().any(Option::is_some) {
                        row(ui, "many", &mut |ui, c, key| c.show_many(ui, key));
                        ui.add_space(6.0);
                    }
                    ui.strong("This run");
                    row(ui, "one", &mut |ui, c, _| match (&c.value, &c.root) {
                        (Ok(v), Ok(root)) => {
                            if let Some(why) = &c.why {
                                ui.add(Label::new(RichText::new(why).color(ui.visuals().warn_fg_color)).wrap());
                            }
                            values(ui, v, c.plain.as_deref(), self.net.ty(*root), format);
                        }
                        (Err(e), _) | (_, Err(e)) => {
                            ui.add(Label::new(RichText::new(e).color(ui.visuals().warn_fg_color)).wrap());
                        }
                    });
                });
            });
        open
    }

    /// A line for everything that can be set. Returns true if anything was.
    fn settings(&mut self, ui: &mut Ui, run: &Play) -> bool {
        let mut changed = false;
        if !self.parts.is_empty() {
            ui.weak("Tick to set a value; the rest is random");
        }
        for (name, n) in &self.parts {
            let ty = self.net.ty(*n);
            let mut on = self.fixed.contains_key(name);
            ui.horizontal(|ui| {
                if ui.checkbox(&mut on, name).changed() {
                    changed = true;
                    if on {
                        let v = run.elements(*n, None).map(|v| write(v, ty.kind)).unwrap_or_default();
                        self.fixed.insert(name.clone(), v);
                    } else {
                        self.fixed.remove(name);
                    }
                }
                let Some(text) = self.fixed.get_mut(name) else { return };
                let Op::Input(i) = self.net.op(*n) else { return };
                let dist = self.net.input_data(i).dist;
                if ui.small_button("Random").clicked()
                    && let Ok(v) = sample(&self.net, &[*n], 1, mix(RandomState::new().hash_one(0)))
                {
                    *text = write(&v[0], ty.kind);
                    changed = true;
                }
                // numbers can also be dragged
                if ty.is_scalar() && ty.kind == Kind::Real && let Ok(v) = read(text, ty) {
                    let mut x = v[0];
                    let drag = match dist {
                        Dist::Integer(a, b) => DragValue::new(&mut x).speed(((b - a) / 500.0).max(0.05)).fixed_decimals(0),
                        Dist::Uniform(a, b) => DragValue::new(&mut x).speed((b - a) / 500.0),
                        Dist::Normal(_, s) => DragValue::new(&mut x).speed(s / 100.0),
                        Dist::Bernoulli(_) => DragValue::new(&mut x),
                    };
                    if ui.add(drag).on_hover_text("Drag to change").changed() {
                        *text = write(&[x], ty.kind);
                        changed = true;
                    }
                }
            });
            if let Some(text) = self.fixed.get_mut(name) {
                let tip = format!("{ty}: numbers, 0x… for words, or one number for all elements");
                let edit = TextEdit::multiline(text).id_salt(name).desired_rows(1).desired_width(ui.available_width() - 8.0)
                    .font(TextStyle::Monospace);
                changed |= ui.add(edit).on_hover_text(tip).changed();
            }
        }
        changed
    }
}

/// Follow an undefined value back to the operation that made it.
fn undefined(net: &Net, root: NodeId, given: &HashMap<NodeId, Vec<f64>>) -> Option<String> {
    let nodes = net.cone(&[root]);
    let all: HashMap<NodeId, Vec<f64>> = nodes.iter().copied().zip(trace(net, &nodes, given).ok()?).collect();
    let bad = |n: NodeId| all[&n].iter().position(|x| x.is_nan());
    let (mut n, mut k) = (root, bad(root)?);
    let (args, at) = loop {
        let args = net.args(n);
        // a scalar goes with every element
        let at = |n: NodeId, k: usize| if all[&n].len() == 1 { 0 } else { k };
        let next = match net.op(n) {
            Op::Un(_) | Op::Bin(_) => args.iter().find(|a| all[*a][at(**a, k)].is_nan()).map(|a| (*a, at(*a, k))),
            Op::Select if !all[&args[0]][at(args[0], k)].is_nan() => {
                let a = if all[&args[0]][at(args[0], k)] == 1.0 { args[1] } else { args[2] };
                Some((a, at(a, k)))
            }
            // these only move values
            Op::Pack(..) => Some((args[k], 0)),
            Op::Index(r, c) => Some((args[0], (r * net.ty(args[0]).cols + c) as usize)),
            Op::Slice(r, c, _, cols) => {
                let (i, j) = (k as u32 / cols, k as u32 % cols);
                Some((args[0], ((r + i) * net.ty(args[0]).cols + c + j) as usize))
            }
            Op::Stack => Some(match k.checked_sub(all[&args[0]].len()) {
                Some(k) => (args[1], k),
                None => (args[0], k),
            }),
            _ => args.iter().find_map(|a| Some((*a, bad(*a)?))),
        };
        match next {
            Some(next) => (n, k) = next,
            None => break (args, at),
        }
    };
    let x = |i: usize| all[&args[i]][at(args[i], k)];
    let plain = |i: usize| show(&[x(i)], Kind::Real, Format::Decimal, 1);
    let text = |i: usize| {
        let s = plain(i);
        if x(i) < 0.0 { format!("({s})") } else { s }
    };
    Some(match net.op(n) {
        Op::Bin(Bin::Pow) => {
            let whole = |i: usize| crate::play::whole(&x(i)) && x(i).abs() >= 65536.0;
            let reason = if x(0).powf(x(1)).is_infinite() { "is too large" } else { "has no value" };
            let hint = if whole(0) && whole(1) { ". ^ is a power; for bits, write xor" } else { "" };
            format!("Undefined: {} ^ {} {reason}{hint}", text(0), text(1))
        }
        Op::Bin(Bin::Div) if x(1) == 0.0 => format!("Undefined: {} / 0", text(0)),
        Op::Bin(b @ (Bin::WordAnd | Bin::WordOr | Bin::WordXor)) => {
            format!("Undefined: {} {} {} needs whole numbers from 0 up to 2^53", text(0), b.symbol(), text(1))
        }
        Op::Un(Un::WordNot) => format!("Undefined: not {} needs a whole number below 2^32", text(0)),
        Op::Bin(b @ (Bin::Add | Bin::Sub | Bin::Mul | Bin::Div)) => format!("Undefined: {} {} {} is too large", text(0), b.symbol(), text(1)),
        Op::Bin(b) => format!("Undefined: {}({}, {})", b.symbol(), plain(0), plain(1)),
        Op::Un(u) => format!("Undefined: {}({})", format!("{u:?}").to_lowercase(), plain(0)),
        op => format!("Undefined: {} has no value here", format!("{op:?}").to_lowercase()),
    })
}

/// The formulas in a text. As in the language, one may go on over several lines
/// within brackets, and `#` starts a comment.
fn lines(text: &str) -> Vec<String> {
    let (mut out, mut nest) = (vec![String::new()], 0);
    for line in text.lines() {
        let line = line.split('#').next().unwrap().trim();
        let last = out.last_mut().unwrap();
        if !last.is_empty() {
            last.push(' ');
        }
        last.push_str(line);
        nest += line.matches(['(', '[']).count() as i32 - line.matches([')', ']']).count() as i32;
        if nest <= 0 {
            nest = 0;
            out.push(String::new());
        }
    }
    out.retain(|l| !l.is_empty());
    out
}

impl Column {
    fn new() -> Column {
        Column {
            text: String::new(), root: Err(String::new()), claim: None, said: None, parts: vec![], value: Err(String::new()),
            plain: None, why: None, many: None, pending: None, stopped: None, element: None, wide: 0.0,
        }
    }

    fn compute(&mut self, net: &Net, fixed: &BTreeMap<String, String>, run: &Play) {
        (self.plain, self.why) = (None, None);
        let why = std::cell::Cell::new(None);
        self.value = match &self.root {
            Err(e) => Err(e.clone()),
            Ok(root) => {
                let known = |inputs_only: bool| -> HashMap<NodeId, Vec<f64>> {
                    let wanted = self.parts.iter().filter(|p| !inputs_only || matches!(net.op(p.1), Op::Input(_)));
                    wanted.filter_map(|p| Some((p.1, run.elements(p.1, None)?.to_vec()))).collect()
                };
                // inputs that only exist here, from `with x ~ ...`
                let own: Vec<(NodeId, Vec<f64>)> = net.cone(&[*root]).into_iter()
                    .filter(|n| matches!(net.op(*n), Op::Input(_)) && !self.parts.iter().any(|p| p.1 == *n))
                    .filter_map(|n| Some((n, sample(net, &[n], 1, mix(run.run)).ok()?.remove(0))))
                    .collect();
                let why = &why;
                let go = |mut given: HashMap<NodeId, Vec<f64>>| {
                    given.extend(own.iter().cloned());
                    let v = trace(net, &[*root], &given).map_err(|e| e.0)?.remove(0);
                    // in the end this is about the value shown
                    why.set(if v.iter().any(|x| x.is_nan()) { undefined(net, *root, &given) } else { None });
                    Ok(v)
                };
                // the run already knows every formula
                let plain = go(known(false));
                let set: Result<Vec<_>, String> = self.parts.iter()
                    .filter_map(|(name, n)| fixed.get(name).map(|t| (name, *n, t)))
                    .map(|(name, n, t)| Ok((n, read(t, net.ty(n)).map_err(|e| format!("{name}: {e}"))?)))
                    .collect();
                match set {
                    Err(e) => Err(e),
                    Ok(set) if set.is_empty() => plain,
                    Ok(set) => {
                        self.plain = plain.ok();
                        // what lies between the set values and the result has to be computed again
                        let mut given = known(true);
                        given.extend(set);
                        go(given)
                    }
                }
            }
        };
        self.why = why.take();
    }

    /// Keep the many runs up to date, one computation at a time.
    fn update(&mut self, ctx: &Context, key: Option<&Key>, base: &Arc<Net>, seeds: Seeds) {
        if let Some(job) = &self.pending
            && let Ok(m) = job.answer.try_recv()
        {
            self.many = Some((job.key.clone(), m));
            self.pending = None;
        }
        let Some(key) = key else {
            (self.many, self.pending, self.stopped) = (None, None, None);
            return;
        };
        if self.stopped.as_ref() == Some(key) {
            return;
        }
        self.stopped = None;
        // short ones may finish, so that dragging a value shows something
        if self.pending.as_ref().is_some_and(|j| j.key != *key && j.since.elapsed() > PATIENCE) {
            self.pending = None;
        }
        if self.pending.is_some() || self.many.as_ref().is_some_and(|m| m.0 == *key) {
            return;
        }
        let (reply, answer) = channel();
        let (base, ctx, for_key) = (base.clone(), ctx.clone(), key.clone());
        let progress = Arc::new(Progress::default());
        let watched = progress.clone();
        // several columns take turns; deeply nested formulas need a large stack
        static TURN: Mutex<()> = Mutex::new(());
        let work = move || {
            let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
            if watched.stop.load(Ordering::Relaxed) {
                return;
            }
            let _ = reply.send(sample_many(&base, &for_key, seeds, &watched));
            ctx.request_repaint();
        };
        if std::thread::Builder::new().stack_size(16 << 20).spawn(work).is_ok() {
            self.pending = Some(Job { key: key.clone(), since: Instant::now(), progress, answer });
        }
    }

    fn show_many(&mut self, ui: &mut Ui, wanted: Option<&Key>) {
        if wanted.is_none() {
            return;
        }
        let mut old = self.stopped.is_some();
        // short computations come and go without a sign, to not flicker
        if let Some(job) = &self.pending {
            if job.since.elapsed() > PATIENCE {
                old = true;
                let done = job.progress.done.load(Ordering::Relaxed);
                let stop = ui.horizontal(|ui| {
                    let stop = ui.small_button("Stop").clicked();
                    let bar = ProgressBar::new(done as f32 / job.key.runs.max(1) as f32);
                    ui.add(bar.desired_height(14.0).text(format!("{done} of {} runs", job.key.runs)));
                    stop
                });
                if stop.inner {
                    self.stopped = Some(job.key.clone());
                    self.pending = None;
                }
            }
            ui.ctx().request_repaint_after(PATIENCE / 4);
        } else if self.stopped.is_some() && ui.horizontal(|ui| {
            ui.weak("Stopped");
            ui.small_button("Start again").clicked()
        }).inner {
            self.stopped = None;
        }
        let Some((key, many)) = &self.many else { return };
        // results that something else will take the place of
        if old {
            ui.multiply_opacity(0.4);
        }
        let m = match many {
            Err(e) => {
                ui.add(Label::new(RichText::new(e).color(ui.visuals().warn_fg_color)).wrap());
                return;
            }
            Ok(m) => m,
        };
        ui.strong(format!("Over {} runs", key.runs));
        if let Some((passed, evidence)) = &m.verdict {
            let status = if *passed { Status::Verified } else { Status::Refuted };
            ui.horizontal(|ui| {
                crate::icon(ui, status);
                let text = if *passed { "holds" } else { "does not hold" };
                ui.colored_label(crate::color(status, ui.visuals().dark_mode), text);
            });
            ui.add(Label::new(evidence).wrap());
        }
        if !m.each.is_empty() {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut self.element, None, "all");
                for k in 0..m.each.len() {
                    let (i, j) = (k / m.ty.cols as usize, k % m.ty.cols as usize);
                    let name = if m.ty.cols == 1 { format!("[{i}]") } else { format!("[{i},{j}]") };
                    ui.selectable_value(&mut self.element, Some(k), name);
                }
            });
        }
        let one = self.element.and_then(|k| m.each.get(k));
        crate::values(ui, one.unwrap_or(&m.all), m.ty.kind, one.is_some() || m.ty.is_scalar());
    }
}

/// Values as a line or a table, next to what they would be otherwise.
pub fn values(ui: &mut Ui, v: &[f64], plain: Option<&[f64]>, ty: Ty, format: Format) {
    const MOST: usize = 1024;
    let mono = |s: String| Label::new(RichText::new(s).monospace());
    ui.weak(ty.to_string());
    if format == Format::Bits && squares(ui, v, plain, ty) {
        return;
    }
    if is_line(ty) {
        ui.add(mono(show(v, ty.kind, format, MOST)).wrap());
        if let Some(p) = plain {
            ui.weak("in the run");
            ui.add(Label::new(RichText::new(show(p, ty.kind, format, MOST)).monospace().weak()).wrap());
        }
        return;
    }
    let cols = ty.cols as usize;
    let new = cells(v, ty.kind, format, MOST);
    let old = plain.map(|p| cells(p, ty.kind, format, MOST));
    egui::Grid::new("cells").striped(true).show(ui, |ui| {
        if old.is_some() {
            ui.label("");
            ui.weak("here");
            (1..cols).for_each(|_| _ = ui.label(""));
            ui.weak("in the run");
            ui.end_row();
        }
        for (r, row) in new.chunks(cols).enumerate() {
            ui.weak(r.to_string());
            for c in row {
                ui.add(mono(c.clone()).extend());
            }
            for c in old.iter().flat_map(|o| &o[r * cols..r * cols + row.len()]) {
                ui.add(Label::new(RichText::new(c).monospace().weak()).extend());
            }
            ui.end_row();
        }
    });
    if v.len() > MOST {
        ui.weak(format!("the first {MOST} of {} values", v.len()));
    }
}

/// The same as squares. Returns false if they are not whole.
fn squares(ui: &mut Ui, v: &[f64], plain: Option<&[f64]>, ty: Ty) -> bool {
    const MOST: usize = 1024;
    let cut = |v: &[f64]| bits::words(&v[..v.len().min(MOST)], ty);
    let (Some(new), old) = (cut(v), plain.map(cut)) else { return false };
    let Some(old) = old.map_or(Some(None), |o| o.map(Some)) else { return false };
    let (full, weak) = (ui.visuals().text_color(), ui.visuals().weak_text_color());
    // a row of booleans is one word
    let cols = if ty.kind == Kind::Bool { 1 } else { ty.cols as usize };
    let one = |ui: &mut Ui, words: &[bits::Word], i: usize, s: f32, v: &[f64], color: Color32| {
        let r = bits::show(ui, words, i, s, color);
        if ty.kind == Kind::Real {
            r.on_hover_ui(|ui| {
                for f in [Format::Decimal, Format::Hex] {
                    ui.monospace(show(&v[i..=i], ty.kind, f, 1));
                }
            });
        }
    };
    if is_line(ty) {
        let s = bits::size(&new, 1, ui.available_width());
        (0..new.len()).for_each(|i| one(ui, &new, i, s, v, full));
        if let (Some(old), Some(p)) = (&old, plain) {
            ui.weak("in the run");
            (0..old.len()).for_each(|i| one(ui, old, i, s, p, weak));
        }
    } else {
        let across = cols * if old.is_some() { 2 } else { 1 };
        let s = bits::size(&new, across, ui.available_width() - 30.0);
        egui::Grid::new("bits").striped(true).show(ui, |ui| {
            if old.is_some() {
                ui.label("");
                ui.weak("here");
                (1..cols).for_each(|_| _ = ui.label(""));
                ui.weak("in the run");
                ui.end_row();
            }
            for r in 0..new.len().div_ceil(cols) {
                ui.weak(r.to_string());
                let row = r * cols..((r + 1) * cols).min(new.len());
                row.clone().for_each(|i| one(ui, &new, i, s, v, full));
                if let (Some(old), Some(p)) = (&old, plain) {
                    row.for_each(|i| one(ui, old, i, s, p, weak));
                }
                ui.end_row();
            }
        });
    }
    if v.len() > MOST {
        ui.weak(format!("the first {MOST} of {} values", v.len()));
    }
    true
}

/// Booleans in a list read best as one line.
pub fn is_line(ty: Ty) -> bool {
    ty.is_scalar() || ty.kind == Kind::Bool && ty.cols == 1
}

/// Values as text that `read` turns back into exactly the same.
fn write(v: &[f64], kind: Kind) -> String {
    let word = |x: &f64| x.fract() == 0.0 && (0.0..4294967296.0).contains(x);
    if kind == Kind::Bool {
        cells(v, kind, Format::Decimal, usize::MAX).concat()
    } else if v.len() > 1 && v.iter().all(word) && v.iter().any(|x| *x >= 65536.0) {
        v.iter().fold("0x".into(), |s, x| format!("{s}{:08x}", *x as u32))
    } else {
        v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")
    }
}

fn read(text: &str, ty: Ty) -> Result<Vec<f64>, String> {
    let size = ty.size();
    let parts: Vec<&str> = text.split([',', ' ', '\n', '\t', ';', '[', ']']).filter(|p| !p.is_empty()).collect();
    if parts.is_empty() {
        return Err("type a value".into());
    }
    let digits: String = parts.iter().map(|p| p.strip_prefix("0x").unwrap_or(p)).collect();
    let plain_hex = digits.bytes().all(|b| b.is_ascii_hexdigit());
    if ty.kind == Kind::Bool {
        if digits.len() == size && digits.bytes().all(|b| b == b'0' || b == b'1') && !text.contains("0x") {
            return Ok(digits.bytes().map(|b| (b == b'1') as u8 as f64).collect());
        }
        // packed, with element 0 as the lowest bit
        if size > 1 && parts.len() == 1 && text.contains("0x") && plain_hex {
            let bit = |i: usize| digits.bytes().rev().nth(i / 4).map_or(0, |b| (b as char).to_digit(16).unwrap() >> (i % 4) & 1);
            return if (size..digits.len() * 4).any(|i| bit(i) == 1) {
                Err(format!("more than {size} bits"))
            } else {
                Ok((0..size).map(|i| bit(i) as f64).collect())
            };
        }
    } else if size > 1 && plain_hex && digits.len() == 8 * size
        && (parts.len() == 1 || digits.bytes().any(|b| b.is_ascii_alphabetic()))
    {
        // 32-bit words, run together or not
        return Ok((0..size).map(|i| u32::from_str_radix(&digits[8 * i..8 * i + 8], 16).unwrap() as f64).collect());
    }
    let one = |p: &&str| match (*p, p.strip_prefix("0x")) {
        ("true", _) if ty.kind == Kind::Bool => Ok(1.0),
        ("false", _) if ty.kind == Kind::Bool => Ok(0.0),
        (_, Some(h)) => u64::from_str_radix(h, 16).ok().filter(|x| *x <= 1 << 53).map(|x| x as f64).ok_or(format!("`{p}` is not a number up to 2^53")),
        _ => p.parse::<f64>().ok().filter(|x| x.is_finite()).ok_or(format!("`{p}` is not a number")),
    };
    let v: Vec<f64> = parts.iter().map(one).collect::<Result<_, _>>()?;
    if ty.kind == Kind::Bool && v.iter().any(|x| *x != 0.0 && *x != 1.0) {
        return Err("use true, false, 1 or 0".into());
    }
    match v.len() {
        n if n == size => Ok(v),
        1 => Ok(vec![v[0]; size]),
        n => Err(format!("{n} values given, {size} needed")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Graph;
    use mathnet::store::{Mode, Store};

    #[test]
    fn typed_values() {
        let real = |n| Ty::new(Kind::Real, n, 1).unwrap();
        let bits = |n| Ty::new(Kind::Bool, n, 1).unwrap();
        assert_eq!(read("0x00000001ffffffff", real(2)), Ok(vec![1.0, 4294967295.0]));
        assert_eq!(read("00000001 deadbeef", real(2)), Ok(vec![1.0, 3735928559.0]));
        assert_eq!(read("10000000, 20000000", real(2)), Ok(vec![1e7, 2e7]));
        assert_eq!(read("0xff", real(1)), Ok(vec![255.0]));
        assert_eq!(read("7", real(3)), Ok(vec![7.0; 3]));
        assert_eq!(read("100001", bits(6)), read("0x21", bits(6)));
        assert_eq!(read("true", bits(1)), Ok(vec![1.0]));
        for (bad, ty) in [("", real(1)), ("1 2", real(3)), ("x", real(1)), ("0x41", bits(6)), ("2", bits(1)), ("nan", real(1))] {
            assert!(read(bad, ty).is_err(), "{bad}");
        }
        for v in [vec![0.1, -2.5e-9], vec![65536.0, 3.0], vec![4e12, 1.0]] {
            assert_eq!(read(&write(&v, Kind::Real), real(2)), Ok(v));
        }
        assert_eq!(read(&write(&[1.0, 0.0, 0.0], Kind::Bool), bits(3)), Ok(vec![1.0, 0.0, 0.0]));
    }

    #[test]
    fn set_values_reach_the_result() {
        let path = std::env::temp_dir().join(format!("mathnet-gui-probe-{}.mnet", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut s = Store::create(&path, 10, 1, false).unwrap();
        s.commit("t", Mode::Propose, "input a ~ uniform(0, 1)\ninput b ~ uniform(0, 1)\nlet c = a + b\nlet d = c * 2 + a").unwrap();
        std::fs::remove_file(&path).unwrap();
        let run = Play::new(&s.net, None, &Graph::formulas(&s.net));
        let now = |n: &str| run.elements(s.net.def(s.net.lookup(n).unwrap()).root, None).unwrap()[0];
        let before = s.net.len();

        let mut p = Probe::new(&s.net, Some("d"), Pos2::ZERO);
        p.parse(&s.net);
        assert_eq!(p.text, "c * 2 + a");
        assert_eq!(p.parts.iter().map(|p| p.0.as_str()).collect::<Vec<_>>(), ["a", "b", "c"]);
        p.compute(&run);
        assert_eq!((p.columns[0].value.clone(), p.columns[0].plain.clone()), (Ok(vec![now("d")]), None));
        // an input is followed through the formulas in between
        p.fixed.insert("a".into(), "3".into());
        p.compute(&run);
        assert_eq!((p.columns[0].value.clone(), p.columns[0].plain.clone()), (Ok(vec![(3.0 + now("b")) * 2.0 + 3.0]), Some(vec![now("d")])));
        // and a formula can be replaced itself
        p.fixed.insert("c".into(), "10".into());
        p.compute(&run);
        assert_eq!(p.columns[0].value, Ok(vec![23.0]));
        p.fixed.insert("c".into(), "oops".into());
        p.compute(&run);
        assert!(p.columns[0].value.is_err());

        p.text = "c - a - b +".into();
        p.parse(&s.net);
        assert!(p.columns[0].root.is_err());
        // the network itself never changes
        assert_eq!(s.net.len(), before);
        assert_eq!(Probe::new(&s.net, Some("a"), Pos2::ZERO).text, "a");
    }

    #[test]
    fn many_runs_agree_with_the_command_line() {
        let path = std::env::temp_dir().join(format!("mathnet-gui-many-{}.mnet", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut s = Store::create(&path, 10, 1, false).unwrap();
        s.commit("t", Mode::Propose, "input a ~ uniform(0, 1)\ninput M[2,2] ~ normal(0, 1)\ninput b ~ bernoulli(0.5)\nlet c = M * a\nlet d = select(b, c, M)").unwrap();
        std::fs::remove_file(&path).unwrap();
        let seeds = Seeds { observe: s.config.seed, probe: s.probe_seed() };
        let mut p = Probe::new(&s.net, None, Pos2::ZERO);
        let mut go = |text: &str, fixed: &[(&str, &str)]| {
            p.text = text.into();
            p.fixed = fixed.iter().map(|f| (f.0.into(), f.1.into())).collect();
            (p.over, p.runs) = (true, 5000);
            p.parse(&s.net);
            let key = p.wanted(&p.columns[0]).unwrap();
            sample_many(&p.base, &key, seeds, &Progress::default())
        };
        // set by hand or written out, it is the same
        let by_hand = go("d", &[("a", "0.25"), ("b", "true"), ("M", "1, -2, 3, 4.5")]).unwrap();
        assert_eq!(by_hand.each.iter().map(|s| (s.min, s.max)).collect::<Vec<_>>(), [(0.25, 0.25), (-0.5, -0.5), (0.75, 0.75), (1.125, 1.125)]);
        let written = go("d with a = 0.25", &[]).unwrap();
        let mut net = s.net.clone();
        let root = mathnet::parse::parse_expr_with(&mut net, "d", "a = 0.25").unwrap();
        let v = sample(&net, &[root], 5000, seeds.observe).unwrap().remove(0);
        assert_eq!((written.all.mean, written.all.samples), (summarize(v.into_iter()).mean, 20_000));

        // or some of each
        assert!(go("d + a with b = true, a = 0.5", &[("M", "1")]).is_ok());
        p.text = "P(a > 0.1 with".into();
        p.parse(&s.net);
        assert!(p.columns[0].root.is_err() && p.wanted(&p.columns[0]).is_none());
        let mut go = |text: &str| {
            p.text = text.into();
            p.fixed.clear();
            p.parse(&s.net);
            let key = p.wanted(&p.columns[0]).unwrap();
            (key.runs, sample_many(&p.base, &key, seeds, &Progress::default()).unwrap().verdict)
        };
        for text in ["always a < 0.5 over 3k", "always a < 0.6 with a ~ uniform(0, 0.5) over 3k", "E(a) < 0.6 over 3000", "P(a < 0.5) >= 0.9 over 3k"] {
            let c = mathnet::parse::parse_probe(&mut s.net.clone(), text, 1).unwrap();
            let mut net = s.net.clone();
            let c2 = mathnet::parse::parse_probe(&mut net, text, 1).unwrap();
            let v = sample(&net, &[c2.root], c.runs, seeds.probe).unwrap().remove(0);
            assert_eq!(go(text), (3000, Some(judge(c.claim, &v))), "{text}");
        }
        assert_eq!(go("a < 0.5"), (5000, None));
        // nothing comes out of one that was stopped
        let stop = Progress::default();
        stop.stop.store(true, Ordering::Relaxed);
        let key = p.wanted(&p.columns[0]).unwrap();
        assert!(sample_many(&p.base, &key, seeds, &stop).is_err_and(|e| e == "stopped"));
    }

    #[test]
    fn a_column_for_each_line() {
        assert_eq!(lines("a\n\n# no\nsum([1,\n 2]) # yes\nb)\nc"), ["a", "sum([1, 2])", "b)", "c"]);

        let path = std::env::temp_dir().join(format!("mathnet-gui-columns-{}.mnet", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut s = Store::create(&path, 10, 1, false).unwrap();
        s.commit("t", Mode::Propose, "input a ~ uniform(0, 1)\ninput b ~ uniform(0, 1)\nlet two = 2\nlet c = a * two\nlet d = c + 1\nlet e = d * 3").unwrap();
        std::fs::remove_file(&path).unwrap();
        let run = Play::new(&s.net, None, &Graph::formulas(&s.net));
        let mut p = Probe::new(&s.net, None, Pos2::ZERO);
        p.over = true;
        p.text = "c\nd\ne\nb * 2\noops".into();
        p.parse(&s.net);
        // `b * 2` contains the same number as `two`, but does not use it
        assert_eq!(p.parts.iter().map(|p| p.0.as_str()).collect::<Vec<_>>(), ["a", "b", "two", "c", "d"]);
        // a value set by hand reaches all that is built from it, however far
        p.fixed.insert("c".into(), "5".into());
        p.compute(&run);
        let v = |p: &Probe| p.columns[..3].iter().map(|c| c.value.clone().unwrap()[0]).collect::<Vec<_>>();
        assert_eq!(v(&p), [5.0, 6.0, 18.0]);
        assert!(p.columns[3].plain.is_none() && p.columns[4].value.is_err());
        let seeds = Seeds { observe: 1, probe: 2 };
        for (c, x) in p.columns[..3].iter().zip([5.0, 6.0, 18.0]) {
            let m = sample_many(&p.base, &p.wanted(c).unwrap(), seeds, &Progress::default()).unwrap();
            assert_eq!((m.all.min, m.all.max), (x, x));
        }
        // a line keeps its results when another changes
        let key = p.wanted(&p.columns[1]).unwrap();
        p.columns[1].element = Some(7);
        p.text = "new\nc\nd".into();
        p.parse(&s.net);
        assert_eq!(p.columns.iter().map(|c| c.element).collect::<Vec<_>>(), [None, None, Some(7)]);
        assert!(p.wanted(&p.columns[2]) == Some(key));
    }

    #[test]
    fn undefined_values_are_explained() {
        let mut net = Net::default();
        for (text, want) in [
            ("[2, 4000000000] ^ [2, 3000000000]", "Undefined: 4000000000 ^ 3000000000 is too large. ^ is a power; for bits, write xor"),
            ("1 + (-8) ^ 0.5", "Undefined: (-8) ^ 0.5 has no value"), ("sum([1, 2] / [1, 0])", "Undefined: 2 / 0"),
            ("select([true, false], [1, 2], [1 / 0, ln(-1)])", "Undefined: ln(-1)"),
            ("slice(stack([1 / 0, 1], [2, ln(-3)]), 1, 3)", "Undefined: ln(-3)"),
            ("[[1 / 0, 1], [sqrt(-2), 2]][1, 0]", "Undefined: sqrt(-2)"),
            ("0.5 xor 1", "Undefined: 0.5 xor 1 needs whole numbers from 0 up to 2^53"),
        ] {
            let root = parse_expr(&mut net, text).unwrap();
            assert_eq!(undefined(&net, root, &HashMap::new()).as_deref(), Some(want), "{text}");
        }
    }
}
