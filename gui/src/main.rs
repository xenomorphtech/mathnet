//! A window on a mathnet network. It only reads: nothing here changes the file.
mod graph;
mod layout;
mod play;
mod sampler;

use eframe::egui::{self, emath::TSTransform, *};
use graph::{Card, Graph, Inside, Item, operands};
use layout::{CARD, GAP};
use mathnet::eval::Summary;
use mathnet::net::{Def, Kind, NodeId, Status};
use mathnet::render::{describe, literal, num};
use mathnet::store::Store;
use play::{Play, inputs};
use sampler::{RUNS, Sampler};
use std::path::PathBuf;
use std::time::{Duration, Instant};

const POLL: Duration = Duration::from_secs(1);
/// How far back the operations of a formula are drawn at first.
const STEPS: usize = 5;
const ZOOM: std::ops::RangeInclusive<f32> = 0.001..=3.0;
const STATUSES: [Status; 5] =
    [Status::Verified, Status::Passed, Status::Proposed, Status::Refuted, Status::Input];

fn main() -> std::process::ExitCode {
    let arg = std::env::args_os().nth(1);
    if arg.as_ref().is_some_and(|a| a == "-h" || a == "--help") {
        println!("Usage: mathnet-gui [NETWORK FILE]\n\nWithout a file it opens $MATHNET, or network.mnet.");
        return 0.into();
    }
    let path: PathBuf = arg.or_else(|| std::env::var_os("MATHNET")).unwrap_or("network.mnet".into()).into();
    let run = || -> Result<(), String> {
        if path.to_string_lossy().starts_with("tcp://") {
            return Err("the GUI needs the network file itself; run it on the server machine".into());
        }
        let store = Store::open(&path).map_err(|e| e.0)?;
        let options = eframe::NativeOptions {
            viewport: ViewportBuilder::default().with_inner_size([1280.0, 800.0]),
            ..Default::default()
        };
        let title = format!("mathnet · {}", path.display());
        eframe::run_native(&title, options, Box::new(|cc| Ok(Box::new(App::new(path.clone(), store, &cc.egui_ctx)))))
            .map_err(|e| e.to_string())
    };
    match run() {
        Ok(()) => 0.into(),
        Err(e) => {
            eprintln!("error: {e}");
            2.into()
        }
    }
}

struct App {
    path: PathBuf,
    store: Store,
    formulas: Graph,
    /// the operations on the canvas, if not the formulas
    inside: Option<Inside>,
    /// a single run being played, instead of formulas on the cards
    play: Option<Play>,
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
}

impl App {
    fn new(path: PathBuf, store: Store, ctx: &Context) -> App {
        App {
            formulas: Graph::formulas(&store.net),
            inside: None,
            play: None,
            sampler: Sampler::new(ctx.clone()),
            path, store, checked: Instant::now(), error: None, selected: None, search: String::new(),
            status: None, view: TSTransform::IDENTITY, fit: true, opening: false, center: None,
        }
    }

    /// Follow what others append, or the file being replaced.
    fn poll(&mut self, ctx: &Context) {
        if self.checked.elapsed() >= POLL {
            let before = revision(&self.store);
            let result = if self.store.is_current() {
                self.store.refresh().map(|_| ())
            } else {
                Store::open(&self.path).map(|s| {
                    let name = match self.selected {
                        Some(Item::Def(i)) => Some(self.store.net.defs[i].name.clone()),
                        _ => None,
                    };
                    self.store = s;
                    self.selected = name.and_then(|n| self.store.net.lookup(&n)).map(|i| Item::Def(i as usize));
                    (self.center, self.fit, self.inside, self.play) = (None, true, None, None);
                    // node numbers mean something else now
                    self.sampler = Sampler::new(ctx.clone());
                })
            };
            self.error = result.err().map(|e| e.0);
            if revision(&self.store) != before {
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
            if ui.button(if p.playing { "Pause" } else { "Play" }).on_hover_text("Space").clicked() {
                if !p.playing && p.front >= columns as f32 {
                    p.restart();
                } else {
                    p.playing = !p.playing;
                }
            }
            let mut front = p.front.clamp(0.0, columns as f32);
            if ui.add(Slider::new(&mut front, 0.0..=columns as f32).show_value(false)).changed() {
                (p.front, p.playing) = (front, false);
            }
            ui.label("Speed");
            ui.add(Slider::new(&mut p.speed, 0.25..=200.0).logarithmic(true).max_decimals(1));
            ui.checkbox(&mut p.follow, "Follow");
            ui.checkbox(&mut p.repeat, "Repeat").on_hover_text("Draw again after each run");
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

    /// Everything about the current run on a card's details.
    fn this_run(&self, ui: &mut Ui, n: NodeId) {
        let Some(p) = &self.play else { return };
        let Some(v) = p.result(&self.store.net, n) else { return };
        section(ui, if p.changed(n) { "This run" } else { "This run (same as before)" });
        ui.add(Label::new(RichText::new(v).monospace()).wrap());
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
            open = ui.button("Show operations").on_hover_text("Or double-click its card").clicked();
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
        clicked.into_iter().for_each(|i| self.go_to(Item::Def(i)));
        if open {
            self.open(i, self.store.net.defs[i].root);
        }
    }

    fn operation(&mut self, ui: &mut Ui, n: NodeId) {
        let mut clicked = None;
        let mut open = false;
        ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            let net = &self.store.net;
            ui.add_space(6.0);
            ui.add(Label::new(RichText::new(describe(net, n)).heading()).wrap());
            ui.weak(format!("operation · {}", net.ty(n)));
            open = ui.button("Start from here").on_hover_text("Or double-click its card").clicked();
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
            if p.playing && p.follow {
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
        if let Some(p) = &self.play {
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
            let glow = match value {
                Some((p, n)) if p.front >= column as f32 && p.changed(n) => {
                    0.12 + 0.4 * (1.0 - (p.front - column as f32) / 1.5).max(0.0)
                }
                _ => 0.0,
            };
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
            let text = value.map(|(p, n)| p.value(net, n, column, 32));
            row(31.0, text.as_deref().unwrap_or(&card.text), FontId::monospace(11.0 * k), c(vis.text_color()), 186.0);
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
                ui.weak("double-click for its operations");
            });
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, _: &mut eframe::Frame) {
        self.poll(ui.ctx());
        if !ui.ctx().egui_wants_keyboard_input() {
            self.fit |= ui.input(|i| i.key_pressed(Key::F));
            if ui.input(|i| i.key_pressed(Key::Space)) && let Some(p) = &mut self.play {
                p.playing = !p.playing;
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
                let net = &self.store.net;
                ui.weak(format!("{} formulas · {} operations · {} functions", net.defs.len(), net.len(), net.funcs.len()));
                if let Some(e) = &self.error {
                    ui.colored_label(ui.visuals().error_fg_color, format!("Not updating: {e}"));
                }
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
    }
}


/// Changes whenever something on a card does.
fn revision(s: &Store) -> (usize, Vec<Status>) {
    (s.net.len(), s.net.defs.iter().map(|d| d.status).collect())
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
    if s.samples == s.undefined {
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
