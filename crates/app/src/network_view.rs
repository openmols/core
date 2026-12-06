//! The Network tab: a STRING interaction network drawn beside the 3D view.
//!
//! The query protein sits in the middle and its partners on a ring around
//! it, strongest first from the top, clockwise. A link's width follows its
//! combined score and its colour its strongest evidence channel. Clicking a
//! protein or a link shows its details in the strip on the right; from there
//! a partner's structure can be loaded into the project.

use crate::workspace::muted;
use gpui::{
    Bounds, Context, DispatchPhase, EventEmitter, FontWeight, Hsla, HitboxBehavior, IntoElement, MouseButton, MouseDownEvent,
    MouseMoveEvent, ParentElement, PathBuilder, Pixels, Point, Render, SharedString, Styled, Window, canvas, div, point,
    prelude::*, px, rgb,
};
use gpui_component::{
    Sizable,
    button::{Button, ButtonVariants},
};
use project::Id;
use sources::string::{CHANNELS, Network};

/// What is picked in the view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Selection {
    Node(usize),
    Edge(usize),
}

pub enum NetworkEvent {
    /// Load this partner's structure (by gene name) from network `Id`.
    LoadPartner(Id, String),
    /// Show another of the project's networks.
    Open(Id),
}

/// One colour per evidence channel, in the order of [`CHANNELS`].
const CHANNEL_COLOURS: [u32; 7] = [0x5fb36b, 0xd65f5f, 0x5f8fd6, 0x2f9e9e, 0xd65fbf, 0x7a8fe0, 0xc9b458];

/// How close (px) a click must come to a link to pick it.
const PICK: f32 = 6.0;
/// Width of the details strip.
const STRIP: f32 = 290.0;

pub struct NetworkView {
    /// The network shown, its id and title.
    current: Option<(Id, String, Network)>,
    /// Every network of the project: id and title, for the picker.
    networks: Vec<(Id, String)>,
    /// Node positions in a unit disc, by node index.
    layout: Vec<[f32; 2]>,
    selected: Option<Selection>,
    hover: Option<usize>,
    /// The drawing area, from the last paint.
    bounds: Bounds<Pixels>,
    /// Dim the partners that share no compartment with the query.
    same_compartment: bool,
}

impl EventEmitter<NetworkEvent> for NetworkView {}

/// Is node `i` dimmed by the compartment filter? Only partners whose
/// locations are known and differ from the query's are.
fn dimmed(net: &Network, i: usize, filter: bool) -> bool {
    let (q, n) = (&net.nodes[0].locations, &net.nodes[i].locations);
    filter && i != 0 && !q.is_empty() && !n.is_empty() && !sources::uniprot::share_compartment(q, n)
}

/// The query in the middle, partners on a ring by score: strongest at the
/// top, clockwise. Past a dozen, partners alternate between two rings so
/// their labels keep apart.
pub fn ring_layout(net: &Network) -> Vec<[f32; 2]> {
    let mut pos = vec![[0.0, 0.0]; net.nodes.len()];
    let order: Vec<usize> = net
        .partners()
        .iter()
        .filter_map(|(node, _)| net.nodes.iter().position(|n| n.string_id == node.string_id))
        .collect();
    let n = order.len().max(1) as f32;
    let two_rings = order.len() > 12;
    for (k, &i) in order.iter().enumerate() {
        let angle = -std::f32::consts::FRAC_PI_2 + std::f32::consts::TAU * k as f32 / n;
        let r = if two_rings && k % 2 == 1 { 0.62 } else { 0.9 };
        pos[i] = [r * angle.cos(), r * angle.sin()];
    }
    pos
}

/// Distance from `p` to the segment `a`–`b`.
fn segment_distance(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let len2 = dx * dx + dy * dy;
    let t = if len2 > 0.0 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0) } else { 0.0 };
    let (cx, cy) = (a[0] + t * dx, a[1] + t * dy);
    ((p[0] - cx).powi(2) + (p[1] - cy).powi(2)).sqrt()
}

fn colour(hex: u32, alpha: f32) -> Hsla {
    let mut c: Hsla = rgb(hex).into();
    c.a = alpha;
    c
}

impl NetworkView {
    pub fn new() -> Self {
        Self {
            current: None,
            networks: Vec::new(),
            layout: Vec::new(),
            selected: None,
            hover: None,
            bounds: Bounds::default(),
            same_compartment: false,
        }
    }

    pub fn current_id(&self) -> Option<Id> {
        self.current.as_ref().map(|c| c.0)
    }

    pub fn has_networks(&self) -> bool {
        !self.networks.is_empty()
    }

    /// The project's networks, for the picker.
    pub fn set_networks(&mut self, networks: Vec<(Id, String)>, cx: &mut Context<Self>) {
        self.networks = networks;
        if self.current.as_ref().is_some_and(|c| !self.networks.iter().any(|n| n.0 == c.0)) {
            self.current = None;
        }
        cx.notify();
    }

    /// Show a network. The selection is kept when the same network is shown again.
    pub fn show(&mut self, id: Id, title: String, network: Network, selected: Option<Selection>, cx: &mut Context<Self>) {
        let same = self.current_id() == Some(id) && self.current.as_ref().is_some_and(|c| c.2.nodes.len() == network.nodes.len());
        self.layout = ring_layout(&network);
        self.selected = selected.or(if same { self.selected } else { None });
        self.hover = None;
        self.current = Some((id, title, network));
        cx.notify();
    }

    pub fn clear(&mut self, cx: &mut Context<Self>) {
        self.current = None;
        self.networks.clear();
        self.selected = None;
        cx.notify();
    }

    /// Scale and centre that map the unit disc into the drawing area.
    fn frame(&self) -> (f32, [f32; 2]) {
        let (w, h) = (f32::from(self.bounds.size.width), f32::from(self.bounds.size.height));
        // Room for labels around the ring.
        let scale = ((w.min(h)) / 2.0 - 48.0).max(20.0);
        (scale, [w / 2.0, h / 2.0])
    }

    /// A node's position in the drawing area (local px).
    fn local(&self, i: usize) -> [f32; 2] {
        let (scale, c) = self.frame();
        let p = self.layout.get(i).copied().unwrap_or_default();
        [c[0] + p[0] * scale, c[1] + p[1] * scale]
    }

    /// The link nearest to a point (local px), if within reach.
    fn edge_at(&self, p: [f32; 2]) -> Option<usize> {
        let (_, _, net) = self.current.as_ref()?;
        let index = |id: &str| net.nodes.iter().position(|n| n.string_id == id);
        net.edges
            .iter()
            .enumerate()
            .filter_map(|(k, e)| Some((k, segment_distance(p, self.local(index(&e.a)?), self.local(index(&e.b)?)))))
            .filter(|(_, d)| *d <= PICK)
            .min_by(|x, y| x.1.total_cmp(&y.1))
            .map(|(k, _)| k)
    }

    fn to_local(&self, position: Point<Pixels>) -> [f32; 2] {
        let o = self.bounds.origin;
        [f32::from(position.x - o.x), f32::from(position.y - o.y)]
    }

    fn paint_links(&self, bounds: Bounds<Pixels>, window: &mut Window) {
        let Some((_, _, net)) = &self.current else { return };
        let index = |id: &str| net.nodes.iter().position(|n| n.string_id == id);
        let focus = |k: usize| match self.selected {
            Some(Selection::Edge(e)) => e == k,
            Some(Selection::Node(n)) => {
                let e = &net.edges[k];
                net.nodes.get(n).is_some_and(|node| e.touches(&node.string_id))
            }
            None => self.hover == Some(k),
        };
        let any_focus = self.selected.is_some();
        // Weak links first, so strong ones are drawn over them.
        let mut order: Vec<usize> = (0..net.edges.len()).collect();
        order.sort_by(|&x, &y| net.edges[x].score.total_cmp(&net.edges[y].score).then((focus(x) as u8).cmp(&(focus(y) as u8))));
        for k in order {
            let e = &net.edges[k];
            let (Some(a), Some(b)) = (index(&e.a), index(&e.b)) else { continue };
            let (pa, pb) = (self.local(a), self.local(b));
            let on = focus(k) || self.hover == Some(k);
            let width = 1.0 + 4.0 * e.score as f32 + if on { 1.5 } else { 0.0 };
            let faded = dimmed(net, a, self.same_compartment) || dimmed(net, b, self.same_compartment);
            let alpha = if (any_focus || faded) && !on { 0.1 } else { 0.3 + 0.6 * e.score as f32 };
            let mut path = PathBuilder::stroke(px(width));
            path.move_to(point(bounds.origin.x + px(pa[0]), bounds.origin.y + px(pa[1])));
            path.line_to(point(bounds.origin.x + px(pb[0]), bounds.origin.y + px(pb[1])));
            if let Ok(path) = path.build() {
                window.paint_path(path, colour(CHANNEL_COLOURS[e.strongest()], alpha));
            }
        }
    }

    fn mouse_down(&mut self, event: &MouseDownEvent, cx: &mut Context<Self>) {
        if event.button != MouseButton::Left {
            return;
        }
        // Proteins are buttons of their own; a click that reaches here is on a link or on nothing.
        self.selected = self.edge_at(self.to_local(event.position)).map(Selection::Edge);
        cx.notify();
    }

    fn mouse_move(&mut self, event: &MouseMoveEvent, cx: &mut Context<Self>) {
        let hover = self.edge_at(self.to_local(event.position));
        if hover != self.hover {
            self.hover = hover;
            cx.notify();
        }
    }

    fn render_nodes(&self, cx: &mut Context<Self>) -> Vec<gpui::AnyElement> {
        let Some((_, _, net)) = &self.current else { return Vec::new() };
        net.nodes
            .iter()
            .enumerate()
            .map(|(i, node)| {
                let [x, y] = self.local(i);
                let query = i == 0;
                let size = if query { 26.0 } else { 18.0 };
                let selected = self.selected == Some(Selection::Node(i));
                let loaded = !node.structures.is_empty();
                let fill = if query { 0xe0a34a } else if node.uniprot.is_some() { 0x8fa3c7 } else { 0x5d6270 };
                div()
                    .id(SharedString::from(format!("net-node-{i}")))
                    .when(dimmed(net, i, self.same_compartment) && !selected, |d| d.opacity(0.3))
                    .absolute()
                    .left(px(x - 60.0))
                    .top(px(y - size / 2.0))
                    .w(px(120.0))
                    .flex()
                    .flex_col()
                    .items_center()
                    .cursor_pointer()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            this.selected = Some(Selection::Node(i));
                            cx.stop_propagation();
                            cx.notify();
                        }),
                    )
                    .child(
                        div()
                            .size(px(size))
                            .rounded_full()
                            .bg(rgb(fill))
                            .border_2()
                            .border_color(if selected {
                                rgb(0xffffff)
                            } else if loaded {
                                rgb(0x7fd18b)
                            } else {
                                rgb(0x181a1f)
                            }),
                    )
                    .child(
                        div()
                            .mt_0p5()
                            .px_1()
                            .rounded_sm()
                            .bg(colour(0x181a1f, 0.8))
                            .text_xs()
                            .when(query || selected, |d| d.font_weight(FontWeight::SEMIBOLD))
                            .text_color(rgb(0xe6e8ec))
                            .child(format!("{}{}", node.name, if loaded { " ●" } else { "" })),
                    )
                    .into_any_element()
            })
            .collect()
    }

    /// Where a protein is in the cell, and whether it meets the query there.
    fn render_locations(&self, net: &Network, i: usize) -> gpui::Div {
        let node = &net.nodes[i];
        let q = net.query_node();
        let mut block = div().flex().flex_col().gap_0p5().child(div().text_color(muted()).child("LOCATION (UniProt)"));
        if node.locations.is_empty() {
            return block.child(div().text_color(muted()).child("Not annotated, or not fetched for this network."));
        }
        for l in &node.locations {
            block = block.child(format!("• {l}"));
        }
        if i != 0 && !q.locations.is_empty() {
            let shared: Vec<&str> = node
                .compartments()
                .into_iter()
                .filter(|c| q.compartments().iter().any(|qc| qc.eq_ignore_ascii_case(c)))
                .collect();
            block = block.child(if shared.is_empty() {
                div().text_color(rgb(0xd6a05f)).child(format!("Shares no compartment with {}", q.name))
            } else {
                div().text_color(rgb(0x7fd18b)).child(format!("Meets {} in: {}", q.name, shared.join(", ")))
            });
        }
        block
    }

    fn render_strip(&self, cx: &mut Context<Self>) -> gpui::Div {
        let mut strip = div()
            .w(px(STRIP))
            .h_full()
            .flex()
            .flex_col()
            .gap_2()
            .p_3()
            .bg(rgb(0x1d2026))
            .border_l_1()
            .border_color(rgb(0x2a2d35))
            .text_xs()
            .text_color(rgb(0xc9ccd3));
        let Some((id, title, net)) = &self.current else {
            return strip.child(div().text_color(muted()).child("No network shown. Ask the assistant for a protein's interaction partners."));
        };
        let id = *id;
        strip = strip.child(div().text_sm().font_weight(FontWeight::SEMIBOLD).text_color(rgb(0xe6e8ec)).child(title.clone()));
        match self.selected {
            Some(Selection::Node(i)) if i < net.nodes.len() => {
                let node = &net.nodes[i];
                let link = net.edge(&net.query, &node.string_id);
                strip = strip
                    .child(div().text_sm().font_weight(FontWeight::SEMIBOLD).child(node.name.clone()))
                    .child(div().text_color(muted()).child(match &node.uniprot {
                        Some(u) => format!("UniProt {u}"),
                        None => "No reviewed UniProt entry found".to_string(),
                    }))
                    .children(link.filter(|_| i != 0).map(|e| format!("Link to {}: {:.3} · {}", net.query_node().name, e.score, CHANNELS[e.strongest()].1)))
                    .child(self.render_locations(net, i))
                    .children((!node.annotation.is_empty()).then(|| div().child(sources::clip(&node.annotation, 420))))
                    .children((!node.structures.is_empty()).then(|| {
                        div().text_color(rgb(0x7fd18b)).child(format!(
                            "In the project: structure {}",
                            node.structures.iter().map(|s| format!("id={s}")).collect::<Vec<_>>().join(", ")
                        ))
                    }));
                let name = node.name.clone();
                let page = sources::string::link(&[&node.string_id], net.taxon);
                strip = strip.child(
                    div()
                        .flex()
                        .gap_1()
                        .children((node.uniprot.is_some()).then(|| {
                            Button::new("net-load").label("Load structure").small().on_click(cx.listener(move |_, _, _, cx| {
                                cx.emit(NetworkEvent::LoadPartner(id, name.clone()));
                            }))
                        }))
                        .child(Button::new("net-open").label("Show in STRING").ghost().small().on_click(move |_, _, cx| cx.open_url(&page))),
                );
            }
            Some(Selection::Edge(k)) if k < net.edges.len() => {
                let e = &net.edges[k];
                strip = strip
                    .child(div().text_sm().font_weight(FontWeight::SEMIBOLD).child(format!("{} – {}", e.name_a, e.name_b)))
                    .child(format!("Combined score {:.3}", e.score));
                for (c, (_, name)) in CHANNELS.iter().enumerate() {
                    let value = e.channels[c] as f32;
                    strip = strip.child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(div().w(px(84.0)).child(*name))
                            .child(
                                div()
                                    .flex_1()
                                    .h(px(8.0))
                                    .rounded_sm()
                                    .bg(rgb(0x2a2d35))
                                    .child(div().h_full().rounded_sm().w(gpui::relative(value.clamp(0.0, 1.0))).bg(rgb(CHANNEL_COLOURS[c]))),
                            )
                            .child(div().w(px(36.0)).text_color(muted()).child(format!("{value:.3}"))),
                    );
                }
                let page = sources::string::link(&[&e.a, &e.b], net.taxon);
                strip = strip.child(Button::new("net-edge-open").label("Show in STRING").ghost().small().on_click(move |_, _, cx| cx.open_url(&page)));
            }
            _ => {
                strip = strip
                    .child(format!("{} partners · {} links · {}", net.nodes.len() - 1, net.edges.len(), net.species))
                    .child(div().text_color(muted()).child("Click a protein or a link for details. A link's colour is its strongest evidence; its width, the combined score."));
                for (c, (_, name)) in CHANNELS.iter().enumerate() {
                    strip = strip.child(div().flex().items_center().gap_2().child(div().w(px(18.0)).h(px(3.0)).bg(rgb(CHANNEL_COLOURS[c]))).child(*name));
                }
                strip = strip.child(self.render_locations(net, 0));
            }
        }
        // The compartment filter, whenever the query's locations are known.
        if !net.query_node().locations.is_empty() {
            use gpui_component::Selectable as _;
            let on = self.same_compartment;
            let apart = (1..net.nodes.len()).filter(|&i| dimmed(net, i, true)).count();
            strip = strip.child(
                Button::new("net-compartment")
                    .label(if on { format!("Showing partners that meet {} ({apart} dimmed)", net.query_node().name) } else { format!("Dim partners not in {}'s compartments", net.query_node().name) })
                    .ghost()
                    .small()
                    .selected(on)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.same_compartment = !this.same_compartment;
                        cx.notify();
                    })),
            );
        }
        if self.networks.len() > 1 {
            let mut list = div().flex().flex_col().gap_0p5().mt_2().child(div().text_color(muted()).child("NETWORKS"));
            for (nid, ntitle) in self.networks.iter().rev() {
                let nid = *nid;
                list = list.child(
                    div()
                        .id(SharedString::from(format!("net-pick-{nid}")))
                        .px_1()
                        .rounded_sm()
                        .cursor_pointer()
                        .when(nid == id, |d| d.bg(rgb(0x2a2d35)))
                        .hover(|d| d.bg(rgb(0x262a33)))
                        .on_click(cx.listener(move |_, _, _, cx| cx.emit(NetworkEvent::Open(nid))))
                        .child(format!("id={nid} {ntitle}")),
                );
            }
            strip = strip.child(list);
        }
        strip.child(div().flex_1()).child(div().text_color(muted()).child("Data: STRING (string-db.org), CC BY 4.0"))
    }
}

impl Render for NetworkView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let entity = cx.entity();
        let drawing = canvas(
            |bounds, window, _| window.insert_hitbox(bounds, HitboxBehavior::Normal),
            move |bounds, hitbox, window, cx| {
                let resized = entity.update(cx, |this, _| {
                    let changed = this.bounds != bounds;
                    this.bounds = bounds;
                    this.paint_links(bounds, window);
                    changed
                });
                if resized {
                    // Proteins are laid out from the size, which the first paint learns.
                    entity.update(cx, |_, cx| cx.notify());
                }
                let e = entity.clone();
                let over = hitbox.clone();
                window.on_mouse_event(move |event: &MouseDownEvent, phase, window, cx| {
                    if phase == DispatchPhase::Bubble && over.is_hovered(window) {
                        e.update(cx, |this, cx| this.mouse_down(event, cx));
                    }
                });
                let e = entity.clone();
                let over = hitbox.clone();
                window.on_mouse_event(move |event: &MouseMoveEvent, phase, window, cx| {
                    if phase == DispatchPhase::Bubble && over.is_hovered(window) {
                        e.update(cx, |this, cx| this.mouse_move(event, cx));
                    }
                });
            },
        )
        .absolute()
        .size_full();
        let nodes = self.render_nodes(cx);
        let strip = self.render_strip(cx);
        div()
            .size_full()
            .flex()
            .bg(rgb(0x14161a))
            .child(div().relative().flex_1().h_full().overflow_hidden().child(drawing).children(nodes))
            .child(strip)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sources::string::{Edge, Node, NetworkType};

    fn star(partners: usize) -> Network {
        let node = |i: usize| Node { string_id: format!("p{i}"), name: format!("P{i}"), annotation: String::new(), uniprot: None, structures: Vec::new(), locations: Vec::new() };
        let edge = |i: usize| Edge {
            a: "p0".into(),
            b: format!("p{i}"),
            name_a: "P0".into(),
            name_b: format!("P{i}"),
            score: 1.0 - i as f64 * 0.01,
            channels: [0.0; 7],
        };
        Network {
            query: "p0".into(),
            taxon: 9606,
            species: "Homo sapiens".into(),
            network_type: NetworkType::Functional,
            required_score: 400,
            nodes: (0..=partners).map(node).collect(),
            edges: (1..=partners).map(edge).collect(),
        }
    }

    #[test]
    fn the_query_is_central_and_the_strongest_partner_on_top() {
        let pos = ring_layout(&star(6));
        assert_eq!(pos[0], [0.0, 0.0]);
        // P1 has the best score: straight up (negative y is up on screen).
        assert!(pos[1][0].abs() < 1e-5 && pos[1][1] < -0.8, "{:?}", pos[1]);
        let r = |p: [f32; 2]| (p[0] * p[0] + p[1] * p[1]).sqrt();
        assert!(pos[1..].iter().all(|&p| (r(p) - 0.9).abs() < 1e-4));
        // Many partners use two rings.
        let many = ring_layout(&star(20));
        assert!(many[1..].iter().any(|&p| (r(p) - 0.62).abs() < 1e-4));
    }

    #[test]
    fn links_are_picked_near_their_line() {
        assert!((segment_distance([5.0, 3.0], [0.0, 0.0], [10.0, 0.0]) - 3.0).abs() < 1e-5);
        assert!((segment_distance([-4.0, 3.0], [0.0, 0.0], [10.0, 0.0]) - 5.0).abs() < 1e-5, "beyond an end, the distance to it");
        assert_eq!(segment_distance([1.0, 1.0], [1.0, 1.0], [1.0, 1.0]), 0.0);
    }
}
