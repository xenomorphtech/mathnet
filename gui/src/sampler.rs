//! Samples formulas on a background thread, so the window never waits.
use eframe::egui::Context;
use mathnet::Result;
use mathnet::eval::{Summary, compile, summarize};
use mathnet::net::{Net, NodeId};
use std::collections::HashMap;
use std::sync::mpsc::{Receiver, Sender, channel};

pub const RUNS: usize = 5_000;

type Request = Box<dyn FnOnce() -> (NodeId, Result<Summary>) + Send>;

pub struct Sampler {
    ask: Sender<Request>,
    answers: Receiver<(NodeId, Result<Summary>)>,
    done: HashMap<NodeId, Result<Summary>>,
    latest: Option<NodeId>,
}

impl Sampler {
    pub fn new(ctx: Context) -> Sampler {
        let (ask, requests) = channel::<Request>();
        let (reply, answers) = channel();
        std::thread::spawn(move || {
            while let Ok(mut r) = requests.recv() {
                // only the latest selection matters
                while let Ok(newer) = requests.try_recv() {
                    r = newer;
                }
                if reply.send(r()).is_err() {
                    return;
                }
                ctx.request_repaint();
            }
        });
        Sampler { ask, answers, done: HashMap::new(), latest: None }
    }

    /// Statistics of a node, or `None` while they are being computed.
    pub fn get(&mut self, net: &Net, root: NodeId, seed: u64) -> Option<&Result<Summary>> {
        while let Ok((n, s)) = self.answers.try_recv() {
            self.done.insert(n, s);
        }
        if !self.done.contains_key(&root) && self.latest != Some(root) {
            self.latest = Some(root);
            let program = compile(net, &[root], RUNS, seed);
            // leave half the machine to the server and the agents
            let threads = std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).max(1));
            let _ = self.ask.send(Box::new(move || {
                (root, program.run_on(threads).map(|v| summarize(v.into_iter().flatten())))
            }));
        }
        self.done.get(&root)
    }
}
