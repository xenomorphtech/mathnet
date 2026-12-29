//! What is on the canvas: all formulas, or the operations inside one.
use crate::layout::Layout;
use eframe::egui::Rect;
use mathnet::net::{Net, NodeId, Status};
use mathnet::render::{describe, literal};
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Item {
    /// a formula, by position in `Net::defs`
    Def(usize),
    /// an operation without a name
    Node(NodeId),
}

pub struct Card {
    pub item: Item,
    pub title: String,
    pub text: String,
    /// `None` for operations
    pub status: Option<Status>,
}

pub struct Graph {
    pub cards: Vec<Card>,
    /// the cards each card is built from
    pub from: Vec<Vec<usize>>,
    pub layout: Layout,
    at: HashMap<Item, usize>,
}

impl Graph {
    fn new(cards: Vec<Card>, from: Vec<Vec<usize>>) -> Graph {
        let at = cards.iter().enumerate().map(|(i, c)| (c.item, i)).collect();
        Graph { layout: Layout::new(&from), cards, from, at }
    }

    pub fn formulas(net: &Net) -> Graph {
        let card = |i| Card { item: Item::Def(i), ..named(net, i) };
        let from = net.defs.iter().map(|d| d.deps.iter().map(|&x| x as usize).collect()).collect();
        Graph::new((0..net.defs.len()).map(card).collect(), from)
    }

    pub fn find(&self, item: Item) -> Option<usize> {
        self.at.get(&item).copied()
    }

    pub fn rect(&self, i: usize) -> Rect {
        self.layout.card(i)
    }
}

fn named(net: &Net, i: usize) -> Card {
    let d = &net.defs[i];
    Card {
        item: Item::Def(i),
        title: d.name.clone(),
        text: d.text.lines().next().unwrap_or_default().into(),
        status: Some(d.status),
    }
}

/// The operands worth a card, once each. Scalar constants are part of the text.
pub fn operands(net: &Net, n: NodeId) -> Vec<NodeId> {
    let mut v: Vec<NodeId> = vec![];
    for &a in net.args(n) {
        if literal(net, a).is_none() && !v.contains(&a) {
            v.push(a);
        }
    }
    v
}

/// The operations behind one node, back to the nearest other formulas.
pub struct Inside {
    /// the formula it belongs to
    pub def: usize,
    pub root: NodeId,
    /// how many steps back from the root are drawn
    pub steps: usize,
    /// how many steps back there are
    pub deepest: usize,
    /// all operations there are
    pub total: usize,
    pub graph: Graph,
}

impl Inside {
    pub fn new(net: &Net, def: usize, root: NodeId, steps: usize) -> Inside {
        let other = |n: NodeId| net.def_of_node(n).filter(|_| n != root).map(|d| d as usize);
        // breadth first, so a node's step is its shortest way to the root
        let mut step = HashMap::from([(root, 0usize)]);
        let mut level = vec![root];
        let mut deepest = 0;
        while !level.is_empty() {
            let mut next = vec![];
            for n in level {
                if other(n).is_some() {
                    continue;
                }
                for a in operands(net, n) {
                    step.entry(a).or_insert_with(|| {
                        next.push(a);
                        deepest + 1
                    });
                }
            }
            deepest += !next.is_empty() as usize;
            level = next;
        }
        let steps = steps.clamp(1, deepest.max(1));
        let mut nodes: Vec<NodeId> = step.iter().filter(|s| *s.1 <= steps).map(|s| *s.0).collect();
        // operands always have lower numbers, which is the order `Layout` needs
        nodes.sort_unstable();
        let at: HashMap<NodeId, usize> = nodes.iter().enumerate().map(|(i, n)| (*n, i)).collect();
        let (mut cards, mut from) = (vec![], vec![]);
        for &n in &nodes {
            if let Some(d) = other(n) {
                cards.push(named(net, d));
                from.push(vec![]);
                continue;
            }
            let all = operands(net, n);
            let shown: Vec<usize> = all.iter().filter_map(|a| at.get(a).copied()).collect();
            let whole = n == root && net.defs[def].root == root;
            let mut text = if whole { format!("= {}", net.defs[def].name) } else { net.ty(n).to_string() };
            if shown.len() < all.len() {
                text += &format!(" · {} not shown", all.len() - shown.len());
            }
            cards.push(Card {
                item: if whole { Item::Def(def) } else { Item::Node(n) },
                title: describe(net, n),
                text,
                status: whole.then_some(net.defs[def].status),
            });
            from.push(shown);
        }
        Inside { def, root, steps, deepest, total: step.len(), graph: Graph::new(cards, from) }
    }

    /// The card everything here leads to; it has the highest number.
    pub fn result(&self) -> usize {
        self.graph.cards.len() - 1
    }
}
