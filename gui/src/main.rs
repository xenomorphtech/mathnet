//! A window on a mathnet network. It only reads: nothing here changes the file.
#![cfg_attr(windows, windows_subsystem = "windows")]
mod bits;
mod graph;
mod layout;
mod play;
mod probe;
mod sampler;

use eframe::egui::{self, emath::TSTransform, *};
use graph::{Card, Graph, Inside, Item, operands};
use layout::{CARD, GAP};
use mathnet::eval::Summary;
use mathnet::net::{Def, Kind, NodeId, Status};
use mathnet::render::{describe, literal, num};
use mathnet::store::Store;
use play::{Format, Play, inputs};
use probe::{Probe, is_line};
use sampler::{RUNS, Sampler};
use std::path::PathBuf;
use std::time::{Duration, Instant};

const POLL: Duration = Duration::from_secs(1);
/// How far back the operations of a formula are drawn at first.
const STEPS: usize = 5;
const ZOOM: std::ops::RangeInclusive<f32> = 0.001..=3.0;
/// How large text and everything else can be made.
const SIZES: std::ops::RangeInclusive<f32> = 0.5..=3.0;
const STATUSES: [Status; 5] =
    [Status::Verified, Status::Passed, Status::Proposed, Status::Refuted, Status::Input];

fn main() -> std::process::ExitCode {
    let arg = std::env::args_os().nth(1);
    if arg.as_ref().is_some_and(|a| a == "-h" || a == "--help") {
        tell("Usage: mathnet-gui [NETWORK FILE]\n\nWithout a file it opens $MATHNET, or network.mnet.", false);
        return 0.into();
    }
    let named = arg.or_else(|| std::env::var_os("MATHNET")).map(PathBuf::from);
    let Some(path) = named.or_else(find) else { return 0.into() };
    let run = || -> Result<(), String> {
        if path.to_string_lossy().starts_with("tcp://") {
            return Err("the GUI needs the network file itself; run it on the server machine".into());
        }
        let store = Store::open(&path).map_err(|e| e.0)?;
        let options = eframe::NativeOptions {
            viewport: ViewportBuilder::default().with_inner_size([1280.0, 800.0]).with_app_id("mathnet-gui"),
            // only the text size is kept
            persist_window: false,
            ..Default::default()
        };
        let title = format!("mathnet · {}", path.display());
        eframe::run_native(&title, options, Box::new(|cc| {
            let size = cc.storage.and_then(|s| s.get_string("size")).and_then(|s| s.parse::<f32>().ok());
            if let Some(size) = size.filter(|s| SIZES.contains(s)) {
                cc.egui_ctx.set_zoom_factor(size);
            }
            Ok(Box::new(App::new(path.clone(), store, &cc.egui_ctx)))
        }))
            .map_err(|e| e.to_string())
    };
    match run() {
        Ok(()) => 0.into(),
        Err(e) => {
            tell(&format!("error: {e}"), true);
            2.into()
        }
    }
}

/// The network to open if none was named.
fn find() -> Option<PathBuf> {
    let usual = PathBuf::from("network.mnet");
    // started from the desktop, there is no command line to name it on
    #[cfg(windows)]
    if !usual.exists() {
        let ask = rfd::FileDialog::new().set_title("Open a mathnet network");
        return ask.add_filter("mathnet network", &["mnet"]).add_filter("All files", &["*"]).pick_file();
    }
    Some(usual)
}

/// A Windows program with a window has no terminal to write to.
fn tell(text: &str, is_error: bool) {
    #[cfg(windows)]
    {
        let level = if is_error { rfd::MessageLevel::Error } else { rfd::MessageLevel::Info };
        rfd::MessageDialog::new().set_title("mathnet").set_description(text).set_level(level).show();
    }
    #[cfg(not(windows))]
    if is_error { eprintln!("{text}") } else { println!("{text}") }
}

struct App {
    path: PathBuf,
    store: Store,
    formulas: Graph,
    /// the operations on the canvas, if not the formulas
    inside: Option<Inside>,
    /// a single run being played, instead of formulas on the cards
    play: Option<Play>,
    format: Format,
    /// windows showing the values of one card each, and where they open
    floats: Vec<(Item, Pos2)>,
    probes: Vec<Probe>,
    /// counts changes of the network
    version: u64,
    sampler: Sampler,
    checked: Instant,
    /// why the file could not be read last time; the last good state stays up
    error: Option<String>,
    selected: Option<Item>,
    search: String,
    status: Option<Status>,
    /// from layout to screen coordinates
    view: TSTransform,
    /// fit everything until the user moves the view
    fit: bool,
    /// the view was just opened: start readable, at the result, if all is too much
    opening: bool,
    /// bring this to the middle
    center: Option<Item>,
    /// the text size and the canvas of the last frame
    drawn: Option<(f32, Rect)>,
}

impl App {
    fn new(path: PathBuf, store: Store, ctx: &Context) -> App {
        App {
            formulas: Graph::formulas(&store.net),
            inside: None,
            play: None,
            format: Format::Auto,
            floats: vec![],
            probes: vec![],
            version: 0,
            sampler: Sampler::new(ctx.clone()),
            path, store, checked: Instant::now(), error: None, selected: None, search: String::new(),
            status: None, view: TSTransform::IDENTITY, fit: true, opening: false, center: None, drawn: None,
        }
    }

    fn size(&self) -> f32 {
        self.drawn.map_or(1.0, |d| d.0)
    }

    /// Follow what others append, or the file being replaced.
    fn poll(&mut self, ctx: &Context) {
        if self.checked.elapsed() >= POLL {
            let before = revision(&self.store);
            let result = if self.store.is_current() {
                self.store.refresh().map(|_| ())
            } else {
                Store::open(&self.path).map(|s| {
                    // formulas are found again by name; operations are not
                    self.floats.retain_mut(|(item, _)| match item {
                        Item::Def(i) => match s.net.lookup(&self.store.net.defs[*i].name) {
                            Some(new) => {
                                *i = new as usize;
                                true
                            }
                            None => false,
                        },
                        Item::Node(_) => false,
                    });
                    let name = match self.selected {
                        Some(Item::Def(i)) => Some(self.store.net.defs[i].name.clone()),
                        _ => None,
                    };
                    self.store = s;
                    self.version += 1;
                    self.selected = name.and_then(|n| self.store.net.lookup(&n)).map(|i| Item::Def(i as usize));
                    (self.center, self.fit, self.inside, self.play) = (None, true, None, None);
                    // node numbers mean something else now
                    self.sampler = Sampler::new(ctx.clone());
                })
            };
            self.error = result.err().map(|e| e.0);
            if revision(&self.store) != before {
                self.version += 1;
                self.formulas = Graph::formulas(&self.store.net);
                if let Some(v) = &self.inside {
                    self.inside = Some(Inside::new(&self.store.net, v.def, v.root, v.steps));
                }
                if let Some(p) = &mut self.play {
                    p.compute(&self.store.net);
                }
            }
            self.checked = Instant::now();
        }
        ctx.request_repaint_after(POLL);
    }

    fn matches(&self, d: &Def) -> bool {
        let q = self.search.trim().to_lowercase();
        self.status.is_none_or(|s| s == d.status)
            && (q.is_empty() || d.name.to_lowercase().contains(&q) || d.text.to_lowercase().contains(&q))
    }

    fn card_matches(&self, c: &Card) -> bool {
        match c.item {
            // the status filter is about formulas only
            _ if self.inside.is_some() => {
                let q = self.search.trim().to_lowercase();
                q.is_empty() || c.title.to_lowercase().contains(&q)
            }
            Item::Def(i) => self.matches(&self.store.net.defs[i]),
            Item::Node(_) => true,
        }
    }

    fn graph(&self) -> &Graph {
        self.inside.as_ref().map_or(&self.formulas, |v| &v.graph)
    }

    /// Draw the operations behind a node of a formula.
    fn open(&mut self, def: usize, root: NodeId) {
        let v = Inside::new(&self.store.net, def, root, STEPS);
        self.selected = Some(v.graph.cards[v.result()].item);
        self.inside = Some(v);
        (self.fit, self.opening, self.center) = (true, true, None);
    }

    fn close(&mut self) {
        if let Some(v) = self.inside.take() {
            self.selected = Some(Item::Def(v.def));
            (self.fit, self.opening, self.center) = (true, false, None);
        }
    }

    /// Follow a link from one of the side panels.
    fn go_to(&mut self, item: Item) {
        match (item, &mut self.inside) {
            (Item::Def(i), Some(_)) => return self.open(i, self.store.net.defs[i].root),
            // an operand of something visible is at most one step further
            (Item::Node(_), Some(v)) if v.graph.find(item).is_none() => {
                *v = Inside::new(&self.store.net, v.def, v.root, v.steps + 1);
            }
            _ => {}
        }
        (self.selected, self.center) = (Some(item), Some(item));
    }

    fn scene(&self) -> Option<(NodeId, usize)> {
        self.inside.as_ref().map(|v| (v.root, v.steps))
    }

    fn play_bar(&mut self, ui: &mut Ui) {
        let net = &self.store.net;
        let scene = self.scene();
        let graph = self.inside.as_ref().map_or(&self.formulas, |v| &v.graph);
        let Some(p) = &mut self.play else { return };
        p.on(scene, graph);
        let columns = graph.layout.columns();
        p.advance(net, columns, ui.input(|i| i.stable_dt).min(0.1));
        let mut close = false;
        ui.horizontal(|ui| {
            ui.label("Show as");
            for f in Format::ALL {
                let b = ui.selectable_value(&mut self.format, f, f.name());
                let tip = match f {
                    Format::Hex => "Whole numbers in hex; lists of booleans as one number, element 0 the lowest bit",
                    Format::Bits => "Whole numbers in binary, highest bit first: a full square is 1, an empty one 0.\n\
                        Lists of booleans are one number, with element 0 the lowest bit",
                    _ => continue,
                };
                b.on_hover_text(tip);
            }
            ui.separator();
            ui.label("Draw new");
            if ui.button("all inputs").clicked() {
                p.draw(net, None);
            }
            ScrollArea::horizontal().show(ui, |ui| {
                for (i, n) in inputs(net) {
                    let tip = "Only this input changes; the others keep their values";
                    if ui.button(&net.defs[i].name).on_hover_text(tip).clicked() {
                        p.draw(net, Some(n));
                    }
                }
            });
        });
        ui.horizontal(|ui| {
            for (on, name, tip) in [
                (false, "Flow", "New values move through the graph"),
                (true, "All at once", "Each run is computed in full, then every card changes together"),
            ] {
                if ui.selectable_label(p.at_once == on, name).on_hover_text(tip).clicked() && p.at_once != on {
                    p.set_at_once(on);
                }
            }
            ui.separator();
            if ui.button(if p.playing { "Pause" } else { "Play" }).on_hover_text("Space").clicked() {
                p.toggle(columns);
            }
            if p.at_once {
                ui.label("Runs per second");
                ui.add(Slider::new(&mut p.rate, 0.25..=30.0).logarithmic(true).max_decimals(1));
            } else {
                let mut front = p.front.clamp(0.0, columns as f32);
                if ui.add(Slider::new(&mut front, 0.0..=columns as f32).show_value(false)).changed() {
                    (p.front, p.playing) = (front, false);
                }
                ui.label("Speed");
                ui.add(Slider::new(&mut p.speed, 0.25..=200.0).logarithmic(true).max_decimals(1));
                ui.checkbox(&mut p.follow, "Follow");
                ui.checkbox(&mut p.repeat, "Repeat").on_hover_text("Draw again after each run");
            }
            close = ui.button("Close").clicked();
            if let Some(e) = &p.error {
                ui.colored_label(ui.visuals().error_fg_color, e);
            }
        });
        if p.playing {
            ui.ctx().request_repaint();
        }
        if close {
            self.play = None;
        }
    }

    /// Open a window with the values of a card.
    fn float(&mut self, item: Item, at: Pos2) {
        if !self.floats.iter().any(|f| f.0 == item) {
            self.floats.push((item, at));
        }
    }

    fn float_windows(&mut self, ctx: &Context) {
        let net = &self.store.net;
        let mut run = false;
        self.floats.retain(|&(item, at)| {
            let n = play::node(net, item);
            let ty = net.ty(n);
            let title = match item {
                Item::Def(i) => net.defs[i].name.clone(),
                Item::Node(n) => describe(net, n),
            };
            let line = is_line(ty);
            let height = if line { 44.0 } else { 44.0 + 26.0 * ty.rows.min(16) as f32 };
            let cell = if self.format == Format::Bits { 260.0 } else { 100.0 };
            let mut open = true;
            // a fixed size, so that it does not jump about with the values
            Window::new(title).id(Id::unique(("values", item))).open(&mut open).default_pos(at)
                .default_size([if line { 280.0 } else { (90.0 + cell * ty.cols.min(5) as f32).min(900.0) }, height])
                .min_size([120.0, 40.0])
                .show(ctx, |ui| {
                    let column = {
                        let g = self.inside.as_ref().map_or(&self.formulas, |v| &v.graph);
                        g.find(item).map(|i| g.layout.col[i])
                    };
                    let Some(p) = &self.play else {
                        run |= ui.button("Run once").clicked();
                        return;
                    };
                    ScrollArea::both().auto_shrink(false).show(ui, |ui| match p.elements(n, column) {
                        None => {
                            ui.weak("…");
                        }
                        Some(v) => probe::values(ui, v, None, ty, self.format),
                    });
                });
            open
        });
        if run {
            self.play = Some(Play::new(&self.store.net, self.scene(), self.graph()));
        }
    }

    fn open_probe(&mut self, about: Option<usize>, at: Pos2) {
        let net = &self.store.net;
        // several opened in a row should not hide each other
        let at = at + self.probes.len() as f32 % 8.0 * vec2(-24.0, 24.0);
        self.probes.push(Probe::new(net, about.map(|i| net.defs[i].name.as_str()), at));
    }

    fn probe_windows(&mut self, ctx: &Context) {
        if self.probes.is_empty() {
            return;
        }
        // a probe is about some run
        if self.play.is_none() {
            self.play = Some(Play::new(&self.store.net, self.scene(), self.graph()));
        }
        if let Some(run) = &self.play {
            let seeds = probe::Seeds { observe: self.store.config.seed, probe: self.store.probe_seed() };
            self.probes.retain_mut(|p| p.window(ctx, &self.store.net, self.version, seeds, run, self.format));
        }
    }

    /// Everything about the current run on a card's details.
    fn this_run(&self, ui: &mut Ui, n: NodeId) {
        let Some(p) = &self.play else { return };
        let Some(v) = p.elements(n, None) else { return };
        section(ui, if p.changed(n) { "This run" } else { "This run (same as before)" });
        let kind = self.store.net.ty(n);
        if self.format == Format::Bits {
            ui.push_id("this run", |ui| probe::values(ui, v, None, kind, self.format));
        } else {
            ui.add(Label::new(RichText::new(play::show(v, kind.kind, self.format, 1024)).monospace()).wrap());
        }
    }

    /// Where we are, and how much of it is drawn.
    fn path_bar(&mut self, ui: &mut Ui) {
        let Some(v) = &mut self.inside else { return };
        let net = &self.store.net;
        let (def, root) = (v.def, net.defs[v.def].root);
        let (mut back, mut whole) = (false, false);
        ui.horizontal(|ui| {
            back = ui.button("All formulas").on_hover_text("Back to the formulas (Esc)").clicked();
            ui.weak("›");
            whole = ui.add_enabled(v.root != root, Button::new(&net.defs[def].name)).clicked();
            if v.root != root {
                ui.weak("›");
                ui.add(Label::new(describe(net, v.root)).truncate());
            }
        });
        ui.horizontal(|ui| {
            let mut steps = v.steps;
            ui.label("Steps back");
            let slider = Slider::new(&mut steps, 1..=v.deepest.max(1)).logarithmic(true);
            ui.add_enabled(v.deepest > 1, slider);
            if ui.add_enabled(v.steps < v.deepest, Button::new("All")).clicked() {
                steps = v.deepest;
            }
            ui.weak(format!("{} of {} operations", v.graph.cards.len(), v.total));
            if steps != v.steps {
                *v = Inside::new(net, v.def, v.root, steps);
                (self.fit, self.opening) = (true, true);
            }
        });
        if back {
            self.close();
        } else if whole {
            self.open(def, root);
        }
    }

    fn list(&mut self, ui: &mut Ui) {
        ui.add_space(6.0);
        ui.add(TextEdit::singleline(&mut self.search).hint_text("Search names and formulas").desired_width(f32::INFINITY));
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut self.status, None, "all");
            for s in STATUSES {
                let n = self.store.net.defs.iter().filter(|d| d.status == s).count();
                if n > 0 || self.status == Some(s) {
                    ui.selectable_value(&mut self.status, Some(s), format!("{s} {n}"));
                }
            }
        });
        ui.separator();
        let shown: Vec<usize> =
            (0..self.store.net.defs.len()).filter(|&i| self.matches(&self.store.net.defs[i])).collect();
        if shown.is_empty() {
            ui.weak("No formulas match.");
        }
        let height = ui.spacing().interact_size.y;
        let mut clicked = None;
        ScrollArea::vertical().auto_shrink(false).show_rows(ui, height, shown.len(), |ui, rows| {
            for &i in &shown[rows] {
                if self.link(ui, i, self.selected == Some(Item::Def(i))) {
                    clicked = Some(i);
                }
            }
        });
        clicked.into_iter().for_each(|i| self.go_to(Item::Def(i)));
    }

    /// One line naming a formula. Returns true if it was clicked.
    fn link(&self, ui: &mut Ui, i: usize, selected: bool) -> bool {
        let d = &self.store.net.defs[i];
        ui.horizontal(|ui| {
            icon(ui, d.status).on_hover_text(d.status.to_string());
            ui.add(Button::selectable(selected, &d.name).truncate()).clicked()
        })
        .inner
    }

    fn details(&mut self, ui: &mut Ui, i: usize) {
        let mut clicked = None;
        let mut open = false;
        let mut float = None;
        let mut probe = None;
        ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            let net = &self.store.net;
            let d = &net.defs[i];
            let ty = net.ty(d.root);
            ui.add_space(6.0);
            ui.heading(&d.name);
            ui.horizontal_wrapped(|ui| {
                icon(ui, d.status);
                ui.colored_label(color(d.status, ui.visuals().dark_mode), d.status.to_string());
                ui.weak(format!("· {ty} · by {}", d.agent));
            });
            ui.horizontal(|ui| {
                open = ui.button("Show operations").on_hover_text("Or double-click its card").clicked();
                float = float_button(ui);
                let b = ui.button("Probe").on_hover_text("Change this formula, or what it is built from, and watch the result");
                probe = b.clicked().then(|| pos2(ui.max_rect().left() - 430.0, b.rect.top()));
            });
            ui.add_space(6.0);
            // some formulas are written out over many lines
            ScrollArea::vertical().id_salt("text").max_height(180.0).show(ui, |ui| {
                ui.add(Label::new(RichText::new(&d.text).monospace()).wrap());
            });

            self.this_run(ui, d.root);
            sampled(ui, &mut self.sampler, &self.store, d.root);

            section(ui, &format!("Contracts ({})", d.contracts.len()));
            for c in &d.contracts {
                ui.add(Label::new(RichText::new(&c.text).monospace()).wrap());
                ui.weak(format!("over {} runs", c.runs));
            }
            let deps: Vec<usize> = d.deps.iter().map(|&x| x as usize).collect();
            for (title, ids) in [("Built from", &deps), ("Used by", &self.formulas.layout.users[i])] {
                section(ui, &format!("{title} ({})", ids.len()));
                for &j in ids {
                    if self.link(ui, j, false) {
                        clicked = Some(j);
                    }
                }
            }
        });
        float.into_iter().for_each(|at| self.float(Item::Def(i), at));
        probe.into_iter().for_each(|at| self.open_probe(Some(i), at));
        clicked.into_iter().for_each(|i| self.go_to(Item::Def(i)));
        if open {
            self.open(i, self.store.net.defs[i].root);
        }
    }

    fn operation(&mut self, ui: &mut Ui, n: NodeId) {
        let mut clicked = None;
        let mut open = false;
        let mut float = None;
        ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            let net = &self.store.net;
            ui.add_space(6.0);
            ui.add(Label::new(RichText::new(describe(net, n)).heading()).wrap());
            ui.weak(format!("operation · {}", net.ty(n)));
            ui.horizontal(|ui| {
                open = ui.button("Start from here").on_hover_text("Or double-click its card").clicked();
                float = float_button(ui);
            });
            self.this_run(ui, n);
            sampled(ui, &mut self.sampler, &self.store, n);

            let mut list = |ui: &mut Ui, item: Item| match item {
                Item::Def(i) => {
                    if self.link(ui, i, false) {
                        clicked = Some(item);
                    }
                }
                Item::Node(n) => {
                    if ui.add(Button::selectable(false, describe(net, n)).truncate()).clicked() {
                        clicked = Some(item);
                    }
                }
            };
            section(ui, "Operands");
            for &a in net.args(n).iter().filter(|a| literal(net, **a).is_some()) {
                ui.label(literal(net, a).unwrap());
            }
            for a in operands(net, n) {
                list(ui, net.def_of_node(a).map_or(Item::Node(a), |d| Item::Def(d as usize)));
            }
            let graph = self.graph();
            if let Some(i) = graph.find(Item::Node(n)) {
                section(ui, "Used by, in this view");
                for &u in &graph.layout.users[i] {
                    list(ui, graph.cards[u].item);
                }
            }
        });
        float.into_iter().for_each(|at| self.float(Item::Node(n), at));
        if let Some(item) = clicked {
            // the formula being shown is right here
            if self.graph().find(item).is_some() {
                (self.selected, self.center) = (Some(item), Some(item));
            } else {
                self.go_to(item);
            }
        } else if open && let Some(v) = &self.inside {
            self.open(v.def, n);
        }
    }

    fn canvas(&mut self, ui: &mut Ui) {
        let (area, mut resp) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
        if self.store.net.defs.is_empty() {
            ui.painter().text(area.center(), Align2::CENTER_CENTER, "This network has no formulas yet.",
                FontId::proportional(16.0), ui.visuals().weak_text_color());
            return;
        }
        // larger text makes the cards larger too, around the middle of the view
        let size = ui.ctx().zoom_factor();
        if let Some((old, was)) = self.drawn.replace((size, area)) && old != size {
            let middle = self.view.inverse() * was.center();
            self.view.translation = area.center().to_vec2() - self.view.scaling * middle.to_vec2();
            self.fit = false;
        }
        // --- move the view ---
        if resp.dragged() {
            self.view.translation += resp.drag_delta();
            self.fit = false;
            self.play.iter_mut().for_each(|p| p.follow = false);
        }
        let before = self.view;
        Scene::new()
            .zoom_range(ZOOM)
            .drag_pan_buttons(DragPanButtons::empty())
            .scroll_zooms(true)
            .register_pan_and_zoom(ui, &mut resp, &mut self.view);
        self.fit &= self.view == before;
        if self.fit {
            let b = self.graph().layout.bounds().expand(30.0);
            let scale = (area.size() / b.size()).min_elem().clamp(*ZOOM.start(), 1.25);
            self.view = TSTransform::new(area.center().to_vec2() - scale * b.center().to_vec2(), scale);
            if self.opening && scale < 0.35 && let Some(v) = &self.inside {
                // the result at the right edge, what leads to it on the left
                let card = v.graph.rect(v.result());
                let right = area.right_center() - vec2(30.0, 0.0);
                self.view = TSTransform::new(right.to_vec2() - 0.6 * card.right_center().to_vec2(), 0.6);
            }
        } else {
            self.opening = false;
        }
        if let Some(card) = self.center.take().and_then(|c| self.graph().find(c)).map(|i| self.graph().rect(i))
            && !area.contains_rect(self.view * card)
        {
            self.view.scaling = self.view.scaling.max(0.6);
            self.view.translation =
                area.center().to_vec2() - self.view.scaling * card.center().to_vec2();
            self.fit = false;
        }

        let layout = &self.inside.as_ref().map_or(&self.formulas, |v| &v.graph).layout;
        if let Some(p) = &mut self.play {
            if std::mem::take(&mut p.fresh) {
                p.follow = !area.expand(1.0).contains_rect(self.view * layout.bounds());
            }
            if p.playing && p.follow && !p.at_once {
                self.fit = false;
                if self.view.scaling < 0.35 {
                    self.view.scaling = 0.6;
                }
                let k = self.view.scaling;
                // the middle of the cards the front has just reached
                let last = layout.columns().saturating_sub(1) as f32;
                let front = p.front.clamp(0.0, last);
                let here = layout.bounds().center().y;
                let to = area.center() - k * vec2(front * (CARD.x + GAP.x) + CARD.x / 2.0, here);
                let step = (ui.input(|i| i.stable_dt) * 6.0).min(1.0);
                self.view.translation += (to.to_vec2() - self.view.translation) * step;
            }
        }

        // --- what is under the pointer ---
        let graph = self.graph();
        let under = resp.hover_pos().and_then(|p| {
            let p = self.view.inverse() * p;
            (0..graph.cards.len()).find(|&i| graph.rect(i).contains(p))
        });
        if resp.double_clicked() && let Some(i) = under {
            match (graph.cards[i].item, &self.inside) {
                (Item::Def(d), _) => self.open(d, self.store.net.defs[d].root),
                (Item::Node(n), Some(v)) => self.open(v.def, n),
                _ => {}
            }
            ui.ctx().request_repaint();
            return;
        }
        if resp.secondary_clicked() && let (Some(i), Some(p)) = (under, resp.interact_pointer_pos()) {
            let item = graph.cards[i].item;
            self.float(item, p + vec2(12.0, 12.0));
            ui.ctx().request_repaint();
            return;
        }
        if resp.clicked() {
            self.selected = under.map(|i| graph.cards[i].item);
        }
        let graph = self.graph();
        let selected = self.selected.and_then(|s| graph.find(s));

        // --- draw ---
        let vis = ui.visuals().clone();
        let accent = vis.hyperlink_color;
        let line = vis.widgets.noninteractive.bg_stroke.color;
        let k = self.view.scaling;
        let painter = ui.painter().with_clip_rect(area);
        let focus = under.or(selected);
        // highlighted edges go on top
        for lit in [false, true] {
            for (i, from) in graph.from.iter().enumerate() {
                for &j in from {
                    if (focus == Some(i) || focus == Some(j)) != lit {
                        continue;
                    }
                    let a = self.view * graph.rect(j).right_center();
                    let b = self.view * graph.rect(i).left_center();
                    if !area.intersects(Rect::from_two_pos(a, b).expand(1.0)) {
                        continue;
                    }
                    let bend = vec2(48.0 * k, 0.0);
                    let stroke = if lit { Stroke::new(2.0, accent) } else { Stroke::new(1.2, line) };
                    // thousands of curves are slow, and look straight from afar
                    if k < 0.2 {
                        painter.line_segment([a, b], stroke);
                        continue;
                    }
                    painter.add(epaint::CubicBezierShape::from_points_stroke(
                        [a, a + bend, b - bend, b], false, Color32::TRANSPARENT, stroke,
                    ));
                }
            }
        }
        let net = &self.store.net;
        // new values on their way along the edges
        if let Some(p) = self.play.as_ref().filter(|p| !p.at_once) {
            for (i, from) in graph.from.iter().enumerate() {
                for &j in from {
                    let (start, end) = (graph.layout.col[j] as f32, graph.layout.col[i] as f32);
                    let t = (p.front - start) / (end - start);
                    if !(0.0..1.0).contains(&t) || !p.changed(play::node(net, graph.cards[j].item)) {
                        continue;
                    }
                    let a = self.view * graph.rect(j).right_center();
                    let b = self.view * graph.rect(i).left_center();
                    let bend = vec2(48.0 * k, 0.0);
                    let curve = epaint::CubicBezierShape::from_points_stroke(
                        [a, a + bend, b - bend, b], false, Color32::TRANSPARENT, Stroke::NONE,
                    );
                    let at = if k < 0.2 { a.lerp(b, t) } else { curve.sample(t) };
                    if area.contains(at) {
                        painter.circle_filled(at, (5.0 * k).max(1.5), accent);
                    }
                }
            }
        }
        for (i, card) in graph.cards.iter().enumerate() {
            let r = self.view * graph.rect(i);
            if !area.intersects(r) {
                continue;
            }
            let fade = if self.card_matches(card) { 1.0 } else { 0.25 };
            let c = |c: Color32| vis.panel_fill.lerp_to_gamma(c, fade);
            let radius = 6.0 * k;
            let border = if selected == Some(i) {
                Stroke::new(2.0, accent)
            } else {
                Stroke::new(1.0, c(if under == Some(i) { accent } else { line }))
            };
            let column = graph.layout.col[i];
            let value = self.play.as_ref().map(|p| (p, play::node(net, card.item)));
            // light up when a new value arrives, then fade
            let glow = value.map_or(0.0, |(p, n)| p.glow(n, column));
            let fill = vis.extreme_bg_color.lerp_to_gamma(accent, glow);
            painter.rect(r, radius, c(fill), border, StrokeKind::Middle);
            let state = c(card.status.map_or(line, |s| color(s, vis.dark_mode)));
            painter.rect_filled(Rect::from_min_size(r.min + vec2(0.0, 9.0) * k, vec2(4.0, 36.0) * k), 2.0 * k, state);
            // too small to read
            if k < 0.35 {
                continue;
            }
            let row = |y: f32, text: &str, font: FontId, col: Color32, width: f32| {
                let mut job = text::LayoutJob::simple_singleline(text.into(), font, col);
                job.wrap = text::TextWrapping::truncate_at_width(width * k);
                painter.galley(r.min + vec2(14.0, y) * k, painter.layout_job(job), col);
            };
            let width = if card.status.is_some() { 166.0 } else { 186.0 };
            row(9.0, &card.title, FontId::proportional(14.0 * k), c(vis.strong_text_color()), width);
            if self.format == Format::Bits
                && let Some(words) = value.and_then(|(p, n)| bits::words(p.elements(n, Some(column))?, net.ty(n)))
            {
                let area = Rect::from_min_size(r.min + vec2(14.0, 30.0) * k, vec2(170.0, 17.0) * k);
                bits::paint_in(&painter, area, &words, k, c(vis.text_color()));
            } else {
                let text = value.map(|(p, n)| p.value(net, n, column, self.format));
                row(31.0, text.as_deref().unwrap_or(&card.text), FontId::monospace(11.0 * k), c(vis.text_color()), 186.0);
            }
            let mark = Rect::from_center_size(r.right_top() + vec2(-16.0, 17.0) * k, Vec2::splat(12.0 * k));
            if let Some(s) = card.status {
                draw_icon(&painter, mark, s, state);
            }
        }
        if let Some(i) = under {
            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
            let card = &graph.cards[i];
            resp.on_hover_ui_at_pointer(|ui| {
                ui.strong(&card.title);
                ui.label(&card.text);
                ui.weak("double-click for its operations, right-click for its values");
            });
        }
    }
}

impl eframe::App for App {
    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        storage.set_string("size", self.size().to_string());
    }

    fn persist_egui_memory(&self) -> bool {
        false
    }

    fn ui(&mut self, ui: &mut Ui, _: &mut eframe::Frame) {
        self.poll(ui.ctx());
        if !ui.ctx().egui_wants_keyboard_input() {
            self.fit |= ui.input(|i| i.key_pressed(Key::F));
            let columns = self.graph().layout.columns();
            if ui.input(|i| i.key_pressed(Key::Space)) && let Some(p) = &mut self.play {
                p.toggle(columns);
            }
            if ui.input(|i| i.key_pressed(Key::Escape)) {
                if self.selected.take().is_none() {
                    self.close();
                }
            }
        }
        egui::Panel::bottom("status").show(ui, |ui| {
            ui.horizontal(|ui| {
                if ui.button("Fit").on_hover_text("Show the whole network (F)").clicked() {
                    self.fit = true;
                }
                let tip = "Draw random inputs and watch the values move through the graph";
                if self.play.is_none() && ui.button("Run once").on_hover_text(tip).clicked() {
                    self.play = Some(Play::new(&self.store.net, self.scene(), self.graph()));
                }
                let b = ui.button("New probe").on_hover_text("A formula of your own, computed for every run");
                if b.clicked() {
                    self.open_probe(None, pos2(300.0, 90.0));
                }
                let net = &self.store.net;
                ui.weak(format!("{} formulas · {} operations · {} functions", net.defs.len(), net.len(), net.funcs.len()));
                if let Some(e) = &self.error {
                    ui.colored_label(ui.visuals().error_fg_color, format!("Not updating: {e}"));
                }
                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                    let ctx = ui.ctx().clone();
                    let now = ctx.zoom_factor();
                    let set = |size: f32| ctx.set_zoom_factor(((size * 10.0).round() / 10.0).clamp(*SIZES.start(), *SIZES.end()));
                    if ui.button("A+").on_hover_text("Larger text (Ctrl +)").clicked() {
                        set(now + 0.1);
                    }
                    if ui.button(format!("{:.0}%", now * 100.0)).on_hover_text("Normal size (Ctrl 0)").clicked() {
                        set(1.0);
                    }
                    if ui.button("A-").on_hover_text("Smaller text (Ctrl -)").clicked() {
                        set(now - 0.1);
                    }
                });
            });
        });
        if self.play.is_some() {
            egui::Panel::bottom("play").show(ui, |ui| self.play_bar(ui));
        }
        egui::Panel::left("list").default_size(240.0).show(ui, |ui| self.list(ui));
        if let Some(item) = self.selected {
            egui::Panel::right("details").default_size(320.0).show(ui, |ui| match item {
                Item::Def(i) => self.details(ui, i),
                Item::Node(n) => self.operation(ui, n),
            });
        }
        if self.inside.is_some() {
            egui::Panel::top("path").show(ui, |ui| self.path_bar(ui));
        }
        let frame = Frame::new().fill(ui.visuals().panel_fill);
        CentralPanel::default().frame(frame).show(ui, |ui| self.canvas(ui));
        self.float_windows(&ui.ctx().clone());
        self.probe_windows(&ui.ctx().clone());
    }
}


/// Changes whenever something on a card does.
fn revision(s: &Store) -> (usize, usize, Vec<Status>) {
    (s.net.len(), s.net.funcs.len(), s.net.defs.iter().map(|d| d.status).collect())
}

/// Returns where to open the window if it was clicked.
fn float_button(ui: &mut Ui) -> Option<Pos2> {
    let b = ui.button("Float values").on_hover_text("Keep the values in a window of their own. Or right-click its card");
    b.clicked().then(|| pos2(ui.max_rect().left() - 320.0, b.rect.top()))
}

fn section(ui: &mut Ui, title: &str) {
    ui.add_space(12.0);
    ui.strong(title);
}

fn sampled(ui: &mut Ui, sampler: &mut Sampler, store: &Store, root: NodeId) {
    section(ui, "Values");
    let ty = store.net.ty(root);
    match sampler.get(&store.net, root, store.probe_seed()) {
        None => {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.weak(format!("sampling {RUNS} runs"));
            });
        }
        Some(Err(e)) => {
            ui.colored_label(ui.visuals().error_fg_color, &e.0);
        }
        Some(Ok(s)) => values(ui, s, ty.kind, ty.is_scalar()),
    }
}

fn values(ui: &mut Ui, s: &Summary, kind: Kind, scalar: bool) {
    let accent = ui.visuals().hyperlink_color;
    let pooled = if scalar { "" } else { " · all elements" };
    if s.samples == s.undefined || s.hist.is_empty() {
        ui.label("undefined in every run");
        return;
    }
    if kind == Kind::Bool {
        ui.label(format!("true in {}%{pooled}", num(s.mean * 100.0)));
        let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 8.0), Sense::hover());
        ui.painter().rect_filled(r, 4.0, ui.visuals().extreme_bg_color);
        ui.painter().rect_filled(r.with_max_x(r.left() + r.width() * s.mean as f32), 4.0, accent);
    } else {
        ui.label(format!("mean {} · sd {}{pooled}", num(s.mean), num(s.sd)));
        let (r, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 90.0), Sense::hover());
        let most = s.hist.iter().copied().max().unwrap_or(1).max(1) as f32;
        let w = r.width() / s.hist.len() as f32;
        let step = (s.max - s.min) / s.hist.len() as f64;
        let over = resp.hover_pos().map(|p| (((p.x - r.left()) / w) as usize).min(s.hist.len() - 1));
        for (i, &n) in s.hist.iter().enumerate().filter(|h| *h.1 > 0) {
            let x = r.left() + i as f32 * w;
            let top = r.bottom() - (n as f32 / most * r.height()).max(1.0);
            let bar = Rect::from_min_max(pos2(x, top), pos2(x + w - 2.0, r.bottom()));
            ui.painter().rect_filled(bar, 1.0, if over == Some(i) { accent.gamma_multiply(0.6) } else { accent });
        }
        if let Some(i) = over {
            let from = s.min + i as f64 * step;
            resp.on_hover_text_at_pointer(format!("{} to {}: {}", num(from), num(from + step), s.hist[i]));
        }
        ui.horizontal(|ui| {
            ui.weak(num(s.min));
            ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| ui.weak(num(s.max)));
        });
        ui.weak(format!("5% {} · median {} · 95% {}", num(s.p5), num(s.p50), num(s.p95)));
    }
    if s.undefined > 0 {
        ui.label(format!("{} of {} undefined", s.undefined, s.samples));
    }
}

fn icon(ui: &mut Ui, s: Status) -> Response {
    let (r, resp) = ui.allocate_exact_size(Vec2::splat(12.0), Sense::hover());
    draw_icon(ui.painter(), r, s, color(s, ui.visuals().dark_mode));
    resp
}

/// Drawn, since the built-in fonts lack these symbols. Each status has its own
/// shape, so it never depends on colour alone.
fn draw_icon(p: &Painter, r: Rect, s: Status, color: Color32) {
    let k = r.width() / 12.0;
    let stroke = Stroke::new(1.8 * k, color);
    let at = |x: f32, y: f32| r.min + vec2(x, y) * k;
    match s {
        Status::Verified => {
            p.line(vec![at(1.5, 6.5), at(4.5, 9.5), at(10.5, 2.5)], stroke);
        }
        Status::Passed => {
            p.circle_stroke(r.center(), 5.5 * k, Stroke::new(1.2 * k, color));
            p.line(vec![at(3.5, 6.2), at(5.3, 8.0), at(8.5, 4.2)], Stroke::new(1.4 * k, color));
        }
        Status::Refuted => {
            p.line_segment([at(2.0, 2.0), at(10.0, 10.0)], stroke);
            p.line_segment([at(10.0, 2.0), at(2.0, 10.0)], stroke);
        }
        Status::Proposed => {
            p.text(r.center(), Align2::CENTER_CENTER, "?", FontId::proportional(14.0 * k), color);
        }
        Status::Input => {
            p.text(r.center(), Align2::CENTER_CENTER, "~", FontId::proportional(14.0 * k), color);
        }
    }
}

fn color(s: Status, dark: bool) -> Color32 {
    let (light_mode, dark_mode) = match s {
        Status::Verified | Status::Passed => (0x0a8a1e, 0x2fc748),
        Status::Refuted => (0xc92a2b, 0xf0595a),
        Status::Proposed => (0x9a6700, 0xfbb315),
        Status::Input => (0x666666, 0x9c9c9c),
    };
    let [_, r, g, b] = u32::to_be_bytes(if dark { dark_mode } else { light_mode });
    Color32::from_rgb(r, g, b)
}
