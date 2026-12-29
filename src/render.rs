//! Draws part of the network as a standalone SVG, data flowing left to right.
use crate::eval::{Program, Summary, compile, summarize};
use crate::net::*;
use crate::parse::{Conditions, conditions};
use crate::{Result, err};
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

pub struct View {
    /// formulas to draw, with what they are built from
    pub targets: Vec<DefId>,
    /// how many steps back towards the inputs
    pub up: usize,
    /// how many steps forward to the formulas that use them
    pub down: usize,
    /// draw every operation instead of one box per named formula
    pub ops: bool,
    /// formulas to sample; `None` samples everything when the view is small
    pub observe: Option<Vec<DefId>>,
    /// conditions as in a probe, or empty
    pub with: String,
    pub runs: usize,
    pub seed: u64,
}

const MAX_BOXES: usize = 400;
const SAMPLE_ALL: usize = 40;
const W: f64 = 230.0;
const GAP_X: f64 = 60.0;
const GAP_Y: f64 = 18.0;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Item {
    Def(DefId),
    Node(NodeId),
}

/// The network as seen under the view's conditions.
struct Scene<'a> {
    net: &'a Net,
    cond: Conditions,
    /// altered formulas by their new node
    altered: HashMap<NodeId, DefId>,
}

impl Scene<'_> {
    fn root(&self, d: DefId) -> NodeId {
        let def = self.net.def(d);
        self.cond.nodes.get(&def.name).copied().unwrap_or(def.root)
    }
    fn def_of_node(&self, n: NodeId) -> Option<DefId> {
        self.altered.get(&n).copied().or_else(|| self.net.def_of_node(n))
    }
    fn given(&self, d: DefId) -> Option<&String> {
        self.cond.given.get(&self.net.def(d).name)
    }
    fn children(&self, it: Item) -> Vec<Item> {
        let net = self.net;
        let mut v: Vec<Item> = match it {
            // what used to feed a given formula no longer matters
            Item::Def(d) if self.given(d).is_some() => vec![],
            Item::Def(d) => net.def(d).deps.iter().map(|d| Item::Def(*d)).collect(),
            Item::Node(n) => {
                net.args(n).iter().filter(|a| literal(net, **a).is_none()).map(|a| Item::Node(*a)).collect()
            }
        };
        let mut seen = HashSet::new();
        v.retain(|x| seen.insert(*x));
        v
    }
}

/// Scalar constants are written into the operation that uses them.
pub fn literal(net: &Net, n: NodeId) -> Option<String> {
    match net.op(n) {
        Op::Const(c) if net.ty(n).is_scalar() => Some(match net.ty(n).kind {
            Kind::Real => format!("{}", net.const_data(c)[0]),
            Kind::Bool => format!("{}", net.const_data(c)[0] == 1.0),
        }),
        _ => None,
    }
}

/// One operation in a line, with `·` for operands that have no name.
pub fn describe(net: &Net, n: NodeId) -> String {
    op_text(&Scene { net, cond: Conditions::default(), altered: HashMap::new() }, n)
}

fn op_text(scene: &Scene, n: NodeId) -> String {
    let net = scene.net;
    let a: Vec<String> = net
        .args(n)
        .iter()
        .take(6)
        .map(|&a| {
            literal(net, a)
                .or_else(|| scene.def_of_node(a).map(|d| net.def(d).name.clone()))
                .unwrap_or_else(|| "·".into())
        })
        .collect();
    let call = |f: String| format!("{f}({})", a.join(", "));
    match net.op(n) {
        Op::Const(_) => literal(net, n).unwrap_or_else(|| format!("constant {}", net.ty(n))),
        Op::Input(i) => format!("{:?}", net.input_data(i).dist),
        Op::Bin(b @ (Bin::Min | Bin::Max | Bin::Mod | Bin::Atan2 | Bin::GammaInc)) => call(b.symbol().into()),
        Op::Bin(b) => format!("{} {} {}", a[0], b.symbol(), a[1]),
        Op::MatMul => format!("{} @ {}", a[0], a[1]),
        Op::Un(Un::Neg) => format!("-{}", a[0]),
        Op::Un(Un::WordNot) => call("not".into()),
        Op::Un(u) => call(format!("{u:?}").to_lowercase()),
        Op::Red(r) => call(format!("{r:?}").to_lowercase()),
        Op::Index(r, c) => format!("{}[{r},{c}]", a[0]),
        Op::Slice(r, c, rows, cols) => format!("{rows}x{cols} of {} at [{r},{c}]", a[0]),
        Op::Pack(r, c) => format!("[{r}x{c}] of {}", a.join(", ")),
        op => call(format!("{op:?}").to_lowercase()),
    }
}

#[derive(Clone, Copy, PartialEq)]
enum State {
    None,
    Is(Status),
    /// set by a condition
    Given,
    /// built from something set by a condition, so its status does not apply
    Altered,
}

struct Card {
    title: String,
    text: String,
    ty: Ty,
    state: State,
    root: NodeId,
    normal: Option<NodeId>,
    hidden: usize,
    stats: Option<Summary>,
    /// mean without the conditions
    was: Option<f64>,
    x: f64,
    y: f64,
    h: f64,
}

pub fn num(x: f64) -> String {
    if x.is_nan() {
        "undefined".into()
    } else if x == 0.0 {
        "0".into()
    } else if x.abs() >= 1e5 || x.abs() < 1e-3 {
        format!("{x:.2e}")
    } else {
        let s = format!("{x:.4}");
        s.trim_end_matches('0').trim_end_matches('.').into()
    }
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

fn clip(s: &str, n: usize) -> String {
    if s.chars().count() <= n { s.into() } else { s.chars().take(n - 1).chain(['…']).collect() }
}

/// Everything a picture needs from the network; sampling happens afterwards.
pub struct Drawing {
    order: Vec<u32>,
    from: Vec<Vec<usize>>,
    cards: Vec<Card>,
    jobs: Vec<Job>,
    title: String,
    subtitle: String,
}

/// Some cards to sample, now and without the conditions.
struct Job {
    cards: Vec<usize>,
    now: Program,
    altered: Vec<usize>,
    normal: Program,
}

pub fn svg(net: &mut Net, view: &View) -> Result<String> {
    prepare(net, view)?.finish()
}

pub fn prepare(net: &mut Net, view: &View) -> Result<Drawing> {
    // --- which boxes ---
    let mut starts = view.targets.clone();
    let mut frontier: HashSet<DefId> = starts.iter().copied().collect();
    for _ in 0..view.down {
        // deps point backwards only, so one forward scan finds the direct users
        let users: Vec<DefId> = (0..net.defs.len() as DefId)
            .filter(|&i| !starts.contains(&i) && net.def(i).deps.iter().any(|d| frontier.contains(d)))
            .take(MAX_BOXES)
            .collect();
        frontier = users.iter().copied().collect();
        starts.extend(users);
    }
    starts.extend(view.observe.iter().flatten());
    let cond = if view.with.is_empty() {
        Conditions::default()
    } else {
        let around: Vec<String> = starts.iter().map(|d| net.def(*d).name.clone()).collect();
        conditions(net, &around, &view.with)?
    };
    let net: &Net = net;
    let altered = cond.nodes.iter().map(|(name, n)| (*n, net.lookup(name).unwrap())).collect();
    let scene = Scene { net, cond, altered };
    let as_item = |d: DefId| if view.ops { Item::Node(scene.root(d)) } else { Item::Def(d) };
    let mut items: Vec<Item> = vec![];
    let mut seen: HashSet<Item> = HashSet::new();
    let mut level: Vec<Item> = view.targets.iter().map(|d| as_item(*d)).collect();
    for step in 0..=view.up {
        let mut next = vec![];
        for it in level {
            if items.len() < MAX_BOXES && seen.insert(it) {
                items.push(it);
                if step < view.up {
                    next.extend(scene.children(it));
                }
            }
        }
        level = next;
    }
    for d in starts {
        if items.len() < MAX_BOXES && seen.insert(as_item(d)) {
            items.push(as_item(d));
        }
    }
    if items.is_empty() {
        return err("nothing to draw");
    }
    let at: HashMap<Item, usize> = items.iter().enumerate().map(|(i, x)| (*x, i)).collect();
    let mut from: Vec<Vec<usize>> = vec![];
    let mut cards: Vec<Card> = vec![];
    for &it in &items {
        let ch = scene.children(it);
        let inside: Vec<usize> = ch.iter().filter_map(|c| at.get(c).copied()).collect();
        let hidden = ch.len() - inside.len();
        from.push(inside);
        let (root, id) = match it {
            Item::Def(d) => (scene.root(d), Some(d)),
            Item::Node(n) => (n, scene.def_of_node(n)),
        };
        let def = id.map(|d| net.def(d));
        let op = op_text(&scene, root);
        let given = id.and_then(|d| scene.given(d));
        let text = match (given, def) {
            (Some(g), _) => g.clone(),
            (None, Some(d)) if !view.ops => d.text.clone(),
            _ => op.clone(),
        };
        let state = match def {
            None => State::None,
            Some(_) if given.is_some() => State::Given,
            Some(d) if scene.cond.nodes.contains_key(&d.name) => State::Altered,
            Some(d) => State::Is(d.status),
        };
        cards.push(Card {
            title: def.map_or(op, |d| d.name.clone()),
            text: if def.is_some() { text } else { String::new() },
            ty: net.ty(root),
            // compare altered formulas with what they normally are
            normal: def.map(|d| d.root).filter(|_| matches!(state, State::Given | State::Altered)),
            state, root, hidden, stats: None, was: None, x: 0.0, y: 0.0, h: 0.0,
        });
    }

    // --- sample the observed ones ---
    let watched: HashSet<usize> = match &view.observe {
        Some(v) => v.iter().filter_map(|d| at.get(&as_item(*d)).copied()).collect(),
        None if cards.len() <= SAMPLE_ALL => (0..cards.len()).collect(),
        None => view.targets.iter().filter_map(|d| at.get(&as_item(*d)).copied()).collect(),
    };
    let watched: Vec<usize> = watched.into_iter().collect();
    let jobs = watched
        .chunks(16)
        .map(|batch| {
            let altered: Vec<usize> = batch.iter().copied().filter(|&i| cards[i].normal.is_some()).collect();
            Job {
                cards: batch.to_vec(),
                now: compile(net, &batch.iter().map(|&i| cards[i].root).collect::<Vec<_>>(), view.runs, view.seed),
                normal: compile(net, &altered.iter().map(|&i| cards[i].normal.unwrap()).collect::<Vec<_>>(), view.runs, view.seed),
                altered,
            }
        })
        .collect();
    let order = items.iter().map(|it| match *it {
        Item::Def(d) => d,
        Item::Node(n) => n,
    });
    let with = if view.with.is_empty() { String::new() } else { format!(" with {}", view.with) };
    let names: Vec<&str> = view.targets.iter().map(|d| net.def(*d).name.as_str()).collect();
    Ok(Drawing {
        order: order.collect(),
        title: format!("{}{with}", names.join(", ")),
        subtitle: format!(
            "{} {} shown · network has {} formulas, {} nodes · {} runs · dashed = not verified{}",
            cards.len(), if view.ops { "operations" } else { "formulas" },
            net.defs.len(), net.len(), view.runs, if with.is_empty() { "" } else { " here" }
        ),
        from, cards, jobs,
    })
}

impl Drawing {
pub fn finish(self) -> Result<String> {
    let Drawing { order, from, mut cards, jobs, title, subtitle } = self;
    for job in jobs {
        for (&i, v) in job.cards.iter().zip(job.now.run()?) {
            cards[i].stats = Some(summarize(v.into_iter()));
        }
        if !job.altered.is_empty() {
            for (&i, v) in job.altered.iter().zip(job.normal.run()?) {
                cards[i].was = Some(summarize(v.into_iter()).mean);
            }
        }
    }

    // --- layout: column = longest path from the left, rows by neighbours' average ---
    let mut col = vec![0usize; cards.len()];
    let mut topo: Vec<usize> = (0..cards.len()).collect();
    topo.sort_by_key(|&i| order[i]);
    for &i in &topo {
        col[i] = from[i].iter().map(|&c| col[c] + 1).max().unwrap_or(0);
    }
    // pull sources next to their first user, which shortens the edges
    for &i in &topo {
        if from[i].is_empty() {
            let user = (0..cards.len()).filter(|&u| from[u].contains(&i)).map(|u| col[u]).min();
            col[i] = user.map_or(0, |c| c - 1);
        }
    }
    let mut columns: Vec<Vec<usize>> = vec![vec![]; col.iter().max().unwrap() + 1];
    for &i in &topo {
        columns[col[i]].push(i);
    }
    for c in &mut cards {
        c.h = 48.0
            + if c.hidden > 0 { 14.0 } else { 0.0 }
            + match &c.stats {
                Some(_) if c.ty.kind == Kind::Bool => 34.0,
                Some(_) => 92.0,
                None => 0.0,
            };
    }
    let mut to: Vec<Vec<usize>> = vec![vec![]; cards.len()];
    for (i, f) in from.iter().enumerate() {
        f.iter().for_each(|&c| to[c].push(i));
    }
    let tallest = |cards: &[Card], columns: &[Vec<usize>]| {
        columns.iter().map(|c| c.iter().map(|&i| cards[i].h + GAP_Y).sum::<f64>()).fold(0.0, f64::max)
    };
    let height = tallest(&cards, &columns);
    let top = 76.0;
    let place = |cards: &mut [Card], columns: &[Vec<usize>]| {
        for (k, c) in columns.iter().enumerate() {
            let used: f64 = c.iter().map(|&i| cards[i].h + GAP_Y).sum();
            let mut y = top + (height - used) / 2.0;
            for &i in c {
                (cards[i].x, cards[i].y) = (24.0 + k as f64 * (W + GAP_X), y);
                y += cards[i].h + GAP_Y;
            }
        }
    };
    place(&mut cards, &columns);
    for sweep in 0..6 {
        let links = if sweep % 2 == 0 { &from } else { &to };
        for c in &mut columns {
            let key = |i: usize| {
                let mid = |j: usize| cards[j].y + cards[j].h / 2.0;
                let l = &links[i];
                if l.is_empty() { mid(i) } else { l.iter().map(|&j| mid(j)).sum::<f64>() / l.len() as f64 }
            };
            c.sort_by(|&a, &b| key(a).total_cmp(&key(b)));
        }
        place(&mut cards, &columns);
    }

    // --- draw ---
    let width = (24.0 + columns.len() as f64 * (W + GAP_X) - GAP_X + 24.0).max(620.0);
    let total = top + height + 10.0;
    let mut s = String::new();
    let _ = write!(
        s,
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{total}" viewBox="0 0 {width} {total}" font-family="system-ui, sans-serif">
<style>
svg{{--bg:#f9f9f9;--card:#fff;--ink:#191919;--dim:#666;--line:#c2c2c2;--mark:#257de0;--track:#e7e7e7}}
@media(prefers-color-scheme:dark){{svg{{--bg:#0b0b0b;--card:#191919;--ink:#efefef;--dim:#9c9c9c;--line:#474747;--mark:#338ced;--track:#303030}}}}
.bg{{fill:var(--bg)}}.card{{fill:var(--card);stroke:var(--line)}}.open{{stroke-dasharray:5 4}}
.t{{fill:var(--ink);font-size:13px;font-weight:600}}.d{{fill:var(--dim);font-size:11px}}.v{{fill:var(--ink);font-size:11px}}
.m{{font-family:ui-monospace,monospace}}.e{{fill:none;stroke:var(--line);stroke-width:1.5}}.b{{fill:var(--mark)}}.k{{fill:var(--track)}}.b:hover{{opacity:.6}}
</style>
<rect class="bg" width="100%" height="100%"/>
"##
    );
    let _ = writeln!(s, r#"<text class="t" x="24" y="28">{}</text>"#, esc(&clip(&title, 85)));
    let _ = writeln!(s, r#"<text class="d" x="24" y="46">{}</text>"#, esc(&subtitle));
    for (i, f) in from.iter().enumerate() {
        for &c in f {
            let (x1, y1) = (cards[c].x + W, cards[c].y + cards[c].h / 2.0);
            let (x2, y2) = (cards[i].x, cards[i].y + cards[i].h / 2.0);
            let m = GAP_X * 0.6;
            let _ = writeln!(s, r#"<path class="e" d="M{x1} {y1}C{} {y1} {} {y2} {x2} {y2}"/>"#, x1 + m, x2 - m);
        }
    }
    for c in &cards {
        draw(&mut s, c);
    }
    s.push_str("</svg>\n");
    Ok(s)
}
}

fn draw(s: &mut String, c: &Card) {
    let (x, y) = (c.x, c.y);
    let open = if matches!(c.state, State::Altered) || matches!(c.state, State::Is(s) if !s.is_solid()) { " open" } else { "" };
    let _ = writeln!(s, r#"<g><title>{} : {} = {}</title>"#, esc(&c.title), c.ty, esc(&c.text));
    let _ = writeln!(s, r#"<rect class="card{open}" x="{x}" y="{y}" width="{W}" height="{}" rx="6"/>"#, c.h);
    let _ = writeln!(s, r#"<text class="t" x="{}" y="{}">{}</text>"#, x + 12.0, y + 20.0, esc(&clip(&c.title, 19)));
    // state is always icon + word, never colour alone
    let state = match c.state {
        State::Is(Status::Verified) => Some(("✓ verified", "#0aac23")),
        State::Is(Status::Passed) => Some(("✓ passed", "#0aac23")),
        State::Is(Status::Refuted) => Some(("✕ refuted", "#dc3c3d")),
        State::Is(Status::Proposed) => Some(("? proposed", "#fbb315")),
        State::Is(Status::Input) => Some(("~ input", "var(--line)")),
        State::Given => Some(("= given", "var(--ink)")),
        State::Altered => Some(("Δ altered", "var(--line)")),
        State::None => None,
    };
    if let Some((label, color)) = state {
        let _ = writeln!(s, r#"<rect x="{x}" y="{}" width="4" height="22" rx="2" style="fill:{color}"/>"#, y + 8.0);
        let _ = writeln!(s, r#"<text class="d" x="{}" y="{}" text-anchor="end">{label}</text>"#, x + W - 12.0, y + 20.0);
    }
    let shape = if c.ty.is_scalar() { String::new() } else { format!("{} ", c.ty) };
    let text = clip(&format!("{shape}{}", c.text), 30);
    let _ = writeln!(s, r#"<text class="d m" x="{}" y="{}">{}</text>"#, x + 12.0, y + 37.0, esc(&text));
    let mut top = y + 48.0;
    if let Some(t) = &c.stats {
        let undef = if t.undefined > 0 { format!(" · {} undefined", t.undefined) } else { String::new() };
        let was = |scale: f64, unit: &str| c.was.map_or(String::new(), |m| format!(" (was {}{unit})", num(m * scale)));
        if c.ty.kind == Kind::Bool {
            let w = W - 24.0;
            let share = if t.mean.is_nan() { 0.0 } else { t.mean };
            let _ = writeln!(s, r#"<text class="v" x="{}" y="{}">true in {}%{}{undef}</text>"#, x + 12.0, top + 8.0, num(share * 100.0), was(100.0, "%"));
            let _ = writeln!(s, r#"<rect class="k" x="{}" y="{}" width="{w}" height="6" rx="3"/>"#, x + 12.0, top + 16.0);
            let _ = writeln!(s, r#"<rect class="b" x="{}" y="{}" width="{}" height="6" rx="3"/>"#, x + 12.0, top + 16.0, w * share);
            top += 34.0;
        } else {
            let pooled = if c.ty.is_scalar() || c.was.is_some() { "" } else { " · all elements" };
            let _ = writeln!(s, r#"<text class="v" x="{}" y="{}">mean {}{} · sd {}{pooled}</text>"#, x + 12.0, top + 8.0, num(t.mean), was(1.0, ""), num(t.sd));
            let (base, bw) = (top + 66.0, (W - 24.0) / 24.0);
            let most = t.hist.iter().copied().max().unwrap_or(1).max(1) as f64;
            for (i, &n) in t.hist.iter().enumerate().filter(|h| *h.1 > 0) {
                let h = (n as f64 / most * 46.0).max(1.0);
                let step = (t.max - t.min) / 24.0;
                let _ = writeln!(
                    s,
                    r#"<rect class="b" x="{:.1}" y="{:.1}" width="{:.1}" height="{h:.1}"><title>{} to {}: {n}</title></rect>"#,
                    x + 12.0 + i as f64 * bw, base - h, bw - 2.0,
                    num(t.min + i as f64 * step), num(t.min + (i + 1) as f64 * step)
                );
            }
            let _ = writeln!(s, r#"<path class="e" style="stroke-width:1" d="M{} {base}h{}"/>"#, x + 12.0, W - 24.0);
            let _ = writeln!(s, r#"<text class="d" x="{}" y="{}">{}</text>"#, x + 12.0, base + 14.0, num(t.min));
            let _ = writeln!(s, r#"<text class="d" x="{}" y="{}" text-anchor="end">{}</text>"#, x + W - 12.0, base + 14.0, num(t.max));
            if t.undefined > 0 {
                let _ = writeln!(s, r#"<text class="v" x="{}" y="{}" text-anchor="middle">{}</text>"#, x + W / 2.0, base + 14.0, &undef[4..]);
            }
            top += 92.0;
        }
    }
    if c.hidden > 0 {
        let _ = writeln!(s, r#"<text class="d" x="{}" y="{}">← {} more not shown</text>"#, x + 12.0, top + 4.0, c.hidden);
    }
    s.push_str("</g>\n");
}
