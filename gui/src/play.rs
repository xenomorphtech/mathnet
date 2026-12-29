//! Runs with random inputs, played back column by column or all at once.
use crate::graph::{Graph, Item};
use mathnet::eval::{mix, sample, trace};
use mathnet::net::{Kind, Net, NodeId, Op};
use mathnet::render::num;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, RandomState};
use std::sync::atomic::{AtomicU64, Ordering};

type Values = HashMap<NodeId, Vec<f64>>;

pub struct Play {
    /// each input has its own seed, so one can change while the others stay
    seeds: HashMap<NodeId, u64>,
    now: Values,
    /// a different number for every run ever computed
    pub run: u64,
    /// the run before, to tell what changed
    before: Values,
    /// nodes whose value differs from the run before
    changed: HashSet<NodeId>,
    /// what was drawn last: one input, or all
    target: Option<NodeId>,
    pub error: Option<String>,
    /// show each run everywhere at once, instead of moving through the columns
    pub at_once: bool,
    /// runs per second while playing all at once
    pub rate: f32,
    /// seconds since the run was drawn
    age: f32,
    /// how many columns the values have reached
    pub front: f32,
    pub playing: bool,
    /// columns per second
    pub speed: f32,
    /// keep the moving front in view
    pub follow: bool,
    /// draw again after each run
    pub repeat: bool,
    /// the run was just started, so the view still has to be prepared for it
    pub fresh: bool,
    /// which graph is being played
    scene: Option<(NodeId, usize)>,
}

/// The inputs that can be drawn: position in `Net::defs` and node.
pub fn inputs(net: &Net) -> Vec<(usize, NodeId)> {
    let all = net.defs.iter().enumerate().map(|(i, d)| (i, d.root));
    all.filter(|(_, n)| matches!(net.op(*n), Op::Input(_))).collect()
}

pub fn node(net: &Net, item: Item) -> NodeId {
    match item {
        Item::Def(i) => net.defs[i].root,
        Item::Node(n) => n,
    }
}

impl Play {
    pub fn new(net: &Net, scene: Option<(NodeId, usize)>, graph: &Graph) -> Play {
        let mut p = Play {
            seeds: HashMap::new(), now: HashMap::new(), run: 0, before: HashMap::new(), changed: HashSet::new(), target: None, error: None,
            at_once: false, rate: 2.0, age: 0.0, front: 0.0, playing: true, speed: 1.5, follow: false, repeat: false, fresh: true, scene,
        };
        p.set_speed(graph);
        p.draw(net, None);
        p
    }

    /// Give one input a new random value, or all of them, and start over.
    pub fn draw(&mut self, net: &Net, target: Option<NodeId>) {
        self.target = target;
        for (_, n) in inputs(net) {
            if target.is_none_or(|t| t == n) {
                self.seeds.insert(n, mix(RandomState::new().hash_one(n)));
            }
        }
        self.before = std::mem::take(&mut self.now);
        self.compute(net);
        self.age = 0.0;
        if !self.at_once {
            self.restart();
        }
    }

    pub fn set_at_once(&mut self, on: bool) {
        self.at_once = on;
        self.playing = false;
        if !on {
            self.restart();
        }
    }

    /// Play or pause; from the end, play again.
    pub fn toggle(&mut self, columns: usize) {
        if !self.at_once && !self.playing && self.front >= columns as f32 {
            self.restart();
        } else {
            self.playing = !self.playing;
        }
    }

    pub fn restart(&mut self) {
        (self.front, self.playing, self.fresh) = (-0.5, true, true);
    }

    /// The same run again, for a network that has grown.
    pub fn compute(&mut self, net: &Net) {
        static RUNS: AtomicU64 = AtomicU64::new(1);
        self.run = RUNS.fetch_add(1, Ordering::Relaxed);
        let run = || {
            let mut given = HashMap::new();
            for (_, n) in inputs(net) {
                let seed = self.seeds.get(&n).copied().unwrap_or(0);
                given.insert(n, sample(net, &[n], 1, seed)?.remove(0));
            }
            let roots: Vec<NodeId> = net.defs.iter().map(|d| d.root).collect();
            let all = net.cone(&roots);
            Ok(all.iter().copied().zip(trace(net, &all, &given)?).collect())
        };
        match run() {
            Ok(v) => (self.now, self.error) = (v, None),
            Err(e) => {
                let e: mathnet::Error = e;
                (self.now, self.error) = (HashMap::new(), Some(e.0));
            }
        }
        // compared as bits, so that undefined equals itself
        let same = |a: &[f64], b: &[f64]| a.iter().map(|x| x.to_bits()).eq(b.iter().map(|x| x.to_bits()));
        let differs = |(n, v): &(&NodeId, &Vec<f64>)| self.before.get(n).is_none_or(|b| !same(v, b));
        self.changed = self.now.iter().filter(differs).map(|(n, _)| *n).collect();
    }

    fn set_speed(&mut self, graph: &Graph) {
        // a minute at most, however deep the graph is
        self.speed = (graph.layout.columns() as f32 / 60.0).max(1.5);
    }

    /// Start over when the canvas shows something else.
    pub fn on(&mut self, scene: Option<(NodeId, usize)>, graph: &Graph) {
        if self.scene != scene {
            self.scene = scene;
            self.set_speed(graph);
            if !self.at_once {
                self.restart();
            }
        }
    }

    pub fn advance(&mut self, net: &Net, columns: usize, seconds: f32) {
        self.age += seconds;
        if !self.playing {
            return;
        }
        if self.at_once {
            if self.age >= 1.0 / self.rate {
                self.draw(net, self.target);
            }
            return;
        }
        self.front += self.speed * seconds;
        let end = columns as f32;
        // on repeat, leave the result up for a moment
        if self.repeat && self.front > end + 1.5 * self.speed {
            self.draw(net, self.target);
        } else if !self.repeat && self.front >= end {
            (self.front, self.playing) = (end, false);
        }
    }

    /// Has the new value reached this column?
    pub fn reached(&self, column: usize) -> bool {
        self.at_once || self.front >= column as f32
    }

    /// How strongly a card is lit, from 0 to 1. Only for values that move:
    /// when everything changes at once, it would just flicker.
    pub fn glow(&self, n: NodeId, column: usize) -> f32 {
        if self.at_once || !self.reached(column) || !self.changed(n) {
            return 0.0;
        }
        0.12 + 0.4 * (1.0 - (self.front - column as f32) / 1.5).max(0.0)
    }

    pub fn changed(&self, n: NodeId) -> bool {
        self.changed.contains(&n)
    }

    /// The value in some column: the old one until the front arrives. Without a
    /// column, for what is not on the canvas, the new one.
    pub fn elements(&self, n: NodeId, column: Option<usize>) -> Option<&[f64]> {
        let new = column.is_none_or(|c| self.reached(c));
        if new { &self.now } else { &self.before }.get(&n).map(|v| v.as_slice())
    }

    pub fn value(&self, net: &Net, n: NodeId, column: usize, format: Format) -> String {
        self.elements(n, Some(column)).map_or("…".into(), |v| show(v, net.ty(n).kind, format, 32))
    }

}

/// How the values of a run are written.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Format {
    /// hexadecimal for what looks like machine words
    Auto,
    /// whole numbers in hexadecimal, and booleans packed with element 0 as the lowest bit
    Hex,
    /// whole numbers with all their digits
    Decimal,
    /// whole numbers and booleans as squares; anything else is written out
    Bits,
}

impl Format {
    pub const ALL: [Format; 4] = [Format::Auto, Format::Hex, Format::Decimal, Format::Bits];

    pub fn name(self) -> &'static str {
        match self {
            Format::Auto => "auto",
            Format::Hex => "hex",
            Format::Decimal => "decimal",
            Format::Bits => "bits",
        }
    }
}

pub fn show(v: &[f64], kind: Kind, format: Format, most: usize) -> String {
    let cut = if v.len() > most { "…" } else { "" };
    if kind == Kind::Bool {
        if let [x] = v {
            return if x.is_nan() { "undefined".into() } else { (*x == 1.0).to_string() };
        }
        if format == Format::Hex && !v.iter().any(|x| x.is_nan()) {
            // four bits to a digit, highest first
            let digit = |c: &[f64]| c.iter().enumerate().map(|(i, x)| (*x as u32) << i).sum::<u32>();
            let digits: Vec<String> = v.chunks(4).map(|c| format!("{:x}", digit(c))).collect();
            return format!("0x{}", digits.into_iter().rev().collect::<String>());
        }
        return cells(v, kind, format, most).concat() + cut;
    }
    let separator = if is_hex(v, format) { " " } else { ", " };
    cells(v, kind, format, most).join(separator) + cut
}

/// Every whole number up to here is exact.
pub fn whole(x: &f64) -> bool {
    x.fract() == 0.0 && x.abs() <= 9007199254740992.0
}

fn is_hex(v: &[f64], format: Format) -> bool {
    let word = |x: &f64| whole(x) && (0.0..4294967296.0).contains(x);
    match format {
        Format::Auto => v.iter().all(word) && v.iter().any(|x| *x >= 65536.0),
        Format::Hex => v.iter().all(whole),
        Format::Decimal | Format::Bits => false,
    }
}

/// The first elements, one by one.
pub fn cells(v: &[f64], kind: Kind, format: Format, most: usize) -> Vec<String> {
    let some = v.iter().take(most);
    if kind == Kind::Bool {
        return some.map(|x| if x.is_nan() { "?" } else if *x == 1.0 { "1" } else { "0" }.into()).collect();
    }
    if is_hex(v, format) {
        // the same width for all elements, so that columns line up
        let top = v.iter().map(|x| x.abs() as u64).max().unwrap_or(0);
        let width = [2, 4, 8].into_iter().find(|w| top < 1 << (4 * w)).unwrap_or(14);
        let prefix = if v.len() == 1 { "0x" } else { "" };
        return some.map(|x| format!("{}{prefix}{:0width$x}", if *x < 0.0 { "-" } else { "" }, x.abs() as u64)).collect();
    }
    some.map(|x| if format == Format::Decimal && whole(x) { format!("{}", *x as i64) } else { num(*x) }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_are_readable() {
        use Format::*;
        use Kind::*;
        let auto = |v: &[f64], k| show(v, k, Auto, 9);
        assert_eq!(auto(&[3735928559.0], Real), "0xdeadbeef");
        assert_eq!(show(&[1.0, 65536.0, 2.0], Real, Auto, 2), "00000001 00010000…");
        assert_eq!(auto(&[0.5, -2.0], Real), "0.5, -2");
        assert_eq!(auto(&[1.0, 0.0, f64::NAN], Bool), "10?");
        assert_eq!(auto(&[1.0], Bool), "true");
        let hex = |v: &[f64], k| show(v, k, Hex, 9);
        assert_eq!(hex(&[10.0], Real), "0x0a");
        assert_eq!(hex(&[-255.0, 256.0], Real), "-00ff 0100");
        assert_eq!(hex(&[4294967296.0], Real), "0x00000100000000");
        assert_eq!(hex(&[9007199254740992.0], Real), "0x20000000000000");
        assert_eq!(hex(&[0.5, 1.0], Real), "0.5, 1");
        // element 0 is the lowest bit
        assert_eq!(hex(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0], Bool), "0x21");
        assert_eq!(show(&[3735928559.0, 0.5], Real, Decimal, 9), "3735928559, 0.5");
    }

    #[test]
    fn drawing_one_input_leaves_the_others() {
        let path = std::env::temp_dir().join(format!("mathnet-gui-{}.mnet", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut s = mathnet::store::Store::create(&path, 10, 1, false).unwrap();
        s.commit("t", mathnet::store::Mode::Propose, "input a ~ uniform(0, 1)\ninput b ~ uniform(0, 1)\nlet c = a + b\nlet d = b * 2").unwrap();
        std::fs::remove_file(&path).unwrap();
        let at = |n: &str| s.net.def(s.net.lookup(n).unwrap()).root;
        let graph = Graph::formulas(&s.net);
        let mut p = Play::new(&s.net, None, &graph);
        p.draw(&s.net, Some(at("a")));
        assert!(p.changed(at("a")) && p.changed(at("c")));
        assert!(!p.changed(at("b")) && !p.changed(at("d")));
        // all at once shows the new values everywhere, and only redraws while playing
        p.set_at_once(true);
        assert!(p.reached(99) && !p.playing && p.glow(at("a"), 0) == 0.0);
        let old = p.now[&at("a")].clone();
        p.advance(&s.net, 2, 5.0);
        assert_eq!(p.now[&at("a")], old);
        p.toggle(2);
        p.advance(&s.net, 2, 5.0);
        assert_ne!(p.now[&at("a")], old);
        assert_eq!(p.now[&at("c")][0], p.now[&at("a")][0] + p.now[&at("b")][0]);
    }
}
