//! One run with random inputs, played back column by column.
use crate::graph::{Graph, Item};
use mathnet::eval::{mix, sample, trace};
use mathnet::net::{Kind, Net, NodeId, Op};
use mathnet::render::num;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, RandomState};

type Values = HashMap<NodeId, Vec<f64>>;

pub struct Play {
    /// each input has its own seed, so one can change while the others stay
    seeds: HashMap<NodeId, u64>,
    now: Values,
    /// the run before, to tell what changed
    before: Values,
    /// nodes whose value differs from the run before
    changed: HashSet<NodeId>,
    /// what was drawn last: one input, or all
    target: Option<NodeId>,
    pub error: Option<String>,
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
            seeds: HashMap::new(), now: HashMap::new(), before: HashMap::new(), changed: HashSet::new(), target: None, error: None,
            front: 0.0, playing: true, speed: 1.5, follow: false, repeat: false, fresh: true, scene,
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
        self.restart();
    }

    pub fn restart(&mut self) {
        (self.front, self.playing, self.fresh) = (-0.5, true, true);
    }

    /// The same run again, for a network that has grown.
    pub fn compute(&mut self, net: &Net) {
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
            self.restart();
        }
    }

    pub fn advance(&mut self, net: &Net, columns: usize, seconds: f32) {
        if !self.playing {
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

    pub fn changed(&self, n: NodeId) -> bool {
        self.changed.contains(&n)
    }

    /// The value on a card in some column: the old one until the front arrives.
    pub fn value(&self, net: &Net, n: NodeId, column: usize, most: usize) -> String {
        let from = if self.front >= column as f32 { &self.now } else { &self.before };
        from.get(&n).map_or("…".into(), |v| show(v, net.ty(n).kind, most))
    }

    /// The new value, wherever the front is.
    pub fn result(&self, net: &Net, n: NodeId) -> Option<String> {
        self.now.get(&n).map(|v| show(v, net.ty(n).kind, 1024))
    }
}

/// Bits for booleans, hexadecimal for what looks like machine words.
fn show(v: &[f64], kind: Kind, most: usize) -> String {
    let cut = if v.len() > most { "…" } else { "" };
    let some = &v[..v.len().min(most)];
    if kind == Kind::Bool {
        let bit = |x: &f64| if x.is_nan() { '?' } else if *x == 1.0 { '1' } else { '0' };
        return match v {
            [x] if x.is_nan() => "undefined".into(),
            [x] => (*x == 1.0).to_string(),
            _ => some.iter().map(bit).collect::<String>() + cut,
        };
    }
    let word = |x: &f64| x.fract() == 0.0 && (0.0..4294967296.0).contains(x);
    if v.iter().all(word) && v.iter().any(|x| *x >= 65536.0) {
        let words: Vec<String> = some.iter().map(|x| format!("{:08x}", *x as u32)).collect();
        return if v.len() == 1 { format!("0x{}", words[0]) } else { words.join(" ") + cut };
    }
    some.iter().map(|x| num(*x)).collect::<Vec<_>>().join(", ") + cut
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_are_readable() {
        assert_eq!(show(&[3735928559.0], Kind::Real, 9), "0xdeadbeef");
        assert_eq!(show(&[1.0, 65536.0, 2.0], Kind::Real, 2), "00000001 00010000…");
        assert_eq!(show(&[0.5, -2.0], Kind::Real, 9), "0.5, -2");
        assert_eq!(show(&[1.0, 0.0, f64::NAN], Kind::Bool, 9), "10?");
        assert_eq!(show(&[1.0], Kind::Bool, 9), "true");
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
        assert_eq!(p.now[&at("c")][0], p.now[&at("a")][0] + p.now[&at("b")][0]);
    }
}
