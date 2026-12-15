//! What can be done with the selected object, in a bar over the 3D view, and
//! the panel that lists the mouse and keyboard controls.

use crate::viewer::{PoseMode, Viewer};
use crate::workspace::{Workspace, muted};
use gpui::{AnyElement, Context, Focusable, IntoElement, ParentElement, SharedString, Styled, Window, div, prelude::*, px, rgb};
use gpui_component::{
    Disableable, Sizable, WindowExt as _,
    button::{Button, ButtonVariants},
};
use molecule::AtomKind;
use molecule::align::AlignOptions;

/// The list opened above the bar.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BarMenu {
    Superpose,
    More,
    Attach,
}

/// Fewer matched residues than this cannot be superposed.
const MIN_PAIRS: usize = 3;

/// What the bar needs to know about the selected object.
struct Selected {
    index: usize,
    name: String,
    leader: Option<String>,
    followers: usize,
    offset: bool,
    /// Has enough Cα atoms to be superposed on something.
    protein: bool,
    can_split: bool,
    /// Objects in the scene that could be laid out side by side.
    loose: usize,
    /// Why the object is where it is.
    placement: crate::placement::Placement,
    /// A flat 2D drawing that needs a 3D shape.
    flat: bool,
    frame: usize,
    frames: usize,
}

fn ca_count(structure: &molecule::Structure) -> usize {
    (0..structure.residues.len()).filter(|&r| structure.trace_atom(r).is_some()).count()
}

fn selected(viewer: &Viewer) -> Option<Selected> {
    let index = viewer.active_index()?;
    let e = &viewer.entities()[index];
    let s = &e.structure;
    let has_ligand = s
        .residues
        .iter()
        .any(|r| r.atoms.len() >= 4 && s.kind(r.atoms.start as usize) == AtomKind::Ligand);
    let has_polymer = (0..s.atoms.len()).any(|a| s.kind(a) == AtomKind::Polymer);
    Some(Selected {
        index,
        name: e.name.clone(),
        leader: viewer.leader_of(index).map(|l| viewer.entities()[l].name.clone()),
        followers: viewer.followers_of(index).len(),
        offset: viewer.is_offset(index),
        protein: ca_count(s) >= MIN_PAIRS,
        can_split: has_ligand && has_polymer,
        loose: viewer.tidyable().len(),
        placement: viewer.placement(index).cloned().unwrap_or_default(),
        flat: molecule::sdf::is_flat(s),
        frame: e.frame,
        frames: s.frame_count(),
    })
}

/// A floating box that keeps clicks to itself.
fn card() -> gpui::Div {
    div()
        .occlude()
        .flex()
        .flex_col()
        .gap_1()
        .p_2()
        .rounded_md()
        .bg(rgb(0x1c1f26))
        .border_1()
        .border_color(rgb(0x343946))
}

fn button(id: impl Into<SharedString>, label: impl Into<SharedString>, tip: impl Into<SharedString>) -> Button {
    Button::new(id.into()).label(label.into()).xsmall().tooltip(tip.into())
}

impl Workspace {
    fn toggle_bar_menu(&mut self, menu: BarMenu, cx: &mut Context<Self>) {
        self.bar_menu = (self.bar_menu != Some(menu)).then_some(menu);
        cx.notify();
    }

    fn start_pose(&mut self, mode: PoseMode, window: &mut Window, cx: &mut Context<Self>) {
        self.bar_menu = None;
        self.viewer.update(cx, |v, cx| v.start_pose(mode, cx));
        window.focus(&self.viewer.focus_handle(cx));
    }

    /// Move `mobile` onto `target` and say what happened.
    fn superpose_onto(&mut self, mobile: usize, target: usize, cx: &mut Context<Self>) {
        self.bar_menu = None;
        let names = {
            let v = self.viewer.read(cx);
            match (v.entities().get(mobile), v.entities().get(target)) {
                (Some(m), Some(t)) => (m.name.clone(), t.name.clone()),
                _ => return,
            }
        };
        let result = self
            .viewer
            .update(cx, |v, cx| v.align(mobile, target, &AlignOptions::default(), cx));
        self.status = Some(match result {
            Ok(fit) => format!(
                "Moved {} onto {}: Cα RMSD {:.2} Å over {} of {} pairs (Ctrl+Z to undo)",
                names.0, names.1, fit.rmsd, fit.n_aligned, fit.n_pairs
            ),
            Err(e) => format!("Could not superpose {} onto {}: {e:#}", names.0, names.1),
        });
        cx.notify();
    }

    /// Writing the transform into the coordinates cannot be undone, so ask.
    fn confirm_make_permanent(&mut self, index: usize, name: String, window: &mut Window, cx: &mut Context<Self>) {
        self.bar_menu = None;
        let workspace = cx.entity().downgrade();
        // Everything the dialog shows is passed in: it is built while this
        // workspace is being updated, so it must not read it.
        window.open_dialog(cx, move |dialog, _, _| {
            let workspace = workspace.clone();
            dialog
                .confirm()
                .title(SharedString::from("Make position permanent?"))
                .child(div().text_sm().child(format!(
                    "The current position of {name} is written into its coordinates in this scene. \
                     Nothing moves on screen, but the undo history is cleared and \"Reset position\" \
                     will no longer take it back. Files in the project are not changed."
                )))
                .on_ok(move |_, _, cx| {
                    workspace
                        .update(cx, |ws, cx| {
                            ws.viewer.update(cx, |v, cx| v.apply_transform(index, cx));
                            ws.status = Some("Position made permanent".into());
                            cx.notify();
                        })
                        .ok();
                    true
                })
        });
        cx.notify();
    }

    /// The rows of the open list.
    fn bar_menu_rows(&mut self, menu: BarMenu, s: &Selected, cx: &mut Context<Self>) -> Vec<AnyElement> {
        let note = |text: &str| div().text_xs().text_color(muted()).child(text.to_string()).into_any_element();
        let index = s.index;
        let mut rows: Vec<AnyElement> = Vec::new();
        match menu {
            BarMenu::Superpose => {
                let targets: Vec<(usize, String)> = {
                    let v = self.viewer.read(cx);
                    let mobile = &v.entities()[index];
                    v.entities()
                        .iter()
                        .enumerate()
                        .filter(|(i, t)| *i != index && ca_count(&t.structure) >= MIN_PAIRS)
                        .filter(|(_, t)| {
                            molecule::align::pair_atoms(&mobile.structure, &t.structure, &AlignOptions::default())
                                .is_ok_and(|pairs| pairs.len() >= MIN_PAIRS)
                        })
                        .map(|(i, t)| (i, t.name.clone()))
                        .collect()
                };
                rows.push(note(&format!("Move {} so its Cα atoms fit onto:", s.name)));
                if targets.is_empty() {
                    rows.push(note("No other protein in the scene has enough matching residues."));
                }
                for (target, name) in targets {
                    rows.push(
                        button(format!("superpose-{target}"), name, "Superpose onto this one (it does not move)")
                            .ghost()
                            .on_click(cx.listener(move |this, _, _, cx| this.superpose_onto(index, target, cx)))
                            .into_any_element(),
                    );
                }
            }
            BarMenu::More => {
                if self.project.is_some() {
                    rows.push(
                        button(
                            "export-pose",
                            "Save moved copy to project",
                            "Write the coordinates as they are placed now into the project as a new structure",
                        )
                        .ghost()
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.bar_menu = None;
                            this.status = Some(match this.export_pose(index, cx) {
                                Ok(s) => s,
                                Err(e) => format!("{e:#}"),
                            });
                            cx.notify();
                        }))
                        .into_any_element(),
                    );
                }
                let name = s.name.clone();
                rows.push(
                    button(
                        "make-permanent",
                        "Make position permanent…",
                        "Write the current position into the coordinates (asks first)",
                    )
                    .ghost()
                    .on_click(cx.listener(move |this, _, window, cx| {
                        this.confirm_make_permanent(index, name.clone(), window, cx)
                    }))
                    .into_any_element(),
                );
                if s.flat {
                    rows.push(
                        button(
                            "build-3d",
                            "Build 3D shape",
                            "Make a 3D copy with hydrogens (RDKit, in Docker)",
                        )
                        .ghost()
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.bar_menu = None;
                            this.build_3d_for(index, cx)
                        }))
                        .into_any_element(),
                    );
                }
                let structure_id = self.viewer.read(cx).entities().get(index).and_then(|e| e.structure_id);
                let assemblies = structure_id.map(|id| self.assemblies_of(id)).unwrap_or_default();
                for (which, a) in assemblies.iter().enumerate().take(4) {
                    rows.push(
                        button(
                            format!("assembly-{which}"),
                            Self::assembly_label(a),
                            "Place the copies the entry describes (fibril layers, oligomer subunits) as one object, \
                             kept in the project. It replaces this one in the scene.",
                        )
                        .ghost()
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.bar_menu = None;
                            this.build_assembly(index, which, cx)
                        }))
                        .into_any_element(),
                    );
                }
                if s.can_split {
                    rows.push(
                        button(
                            "split-ligand",
                            "Split ligand off",
                            "Make the bound ligand its own object, so it can be docked or measured against the protein",
                        )
                        .ghost()
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.bar_menu = None;
                            this.split_ligand(index, cx)
                        }))
                        .into_any_element(),
                    );
                }
                match &s.leader {
                    Some(leader) => rows.push(
                        button(
                            "detach",
                            format!("Detach from {leader}"),
                            "Stop moving with it; it stays where it is",
                        )
                        .ghost()
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.bar_menu = None;
                            this.viewer.update(cx, |v, cx| v.detach(index, cx));
                            cx.notify();
                        }))
                        .into_any_element(),
                    ),
                    None => rows.push(
                        button("attach", "Attach to…", "Make it move together with another object")
                            .ghost()
                            .on_click(cx.listener(|this, _, _, cx| this.toggle_bar_menu(BarMenu::Attach, cx)))
                            .into_any_element(),
                    ),
                }
            }
            BarMenu::Attach => {
                let others: Vec<(usize, String)> = {
                    let v = self.viewer.read(cx);
                    let following = v.followers_of(index);
                    v.entities()
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| *i != index && !following.contains(i))
                        .map(|(i, e)| (i, e.name.clone()))
                        .collect()
                };
                rows.push(note(&format!(
                    "{} will move with the object you pick. Where it is now becomes its home.",
                    s.name
                )));
                for (leader, name) in others {
                    rows.push(
                        button(format!("attach-{leader}"), name, "Follow this object")
                            .ghost()
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.bar_menu = None;
                                let done = this.viewer.update(cx, |v, cx| v.attach(index, leader, cx));
                                if let Err(e) = done {
                                    this.status = Some(format!("{e:#}"));
                                }
                                cx.notify();
                            }))
                            .into_any_element(),
                    );
                }
            }
        }
        rows
    }

    /// The bar for the selected object, and the offer to undo a removal.
    /// Hidden while posing: the viewer shows the pose's own instructions there.
    pub(crate) fn render_action_bar(&mut self, cx: &mut Context<Self>) -> Option<gpui::Div> {
        let (selected, posing, can_undo, can_redo, removed, playing, box_turned) = {
            let v = self.viewer.read(cx);
            (
                selected(v),
                v.is_posing(),
                v.can_undo(),
                v.can_redo(),
                v.undoable_removal().map(str::to_string),
                v.is_playing(),
                v.box_left_behind_by_rotation(),
            )
        };
        if posing || (selected.is_none() && removed.is_none()) {
            return None;
        }
        let mut stack = div().flex().flex_col().items_center().gap_1().max_w_full();

        if let Some(name) = removed {
            stack = stack.child(
                card().flex_row().items_center().child(div().text_xs().child(format!("Removed {name}"))).child(
                    button("undo-removal", "Undo", "Put it back (Ctrl+Z)")
                        .primary()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.viewer.update(cx, |v, cx| v.undo(cx));
                        })),
                ),
            );
        }
        if box_turned {
            stack = stack.child(
                card().child(div().text_xs().text_color(rgb(0xd8a657)).child(
                    "The docking box moved with the protein but cannot rotate: check that it still covers the site.",
                )),
            );
        }

        let Some(s) = selected else {
            return Some(stack);
        };
        if let Some(menu) = self.bar_menu {
            let rows = self.bar_menu_rows(menu, &s, cx);
            stack = stack.child(card().w(px(320.0)).children(rows));
        }

        let index = s.index;
        let mut about = Vec::new();
        if let Some(leader) = &s.leader {
            about.push(format!("moves with {leader}"));
        }
        if s.followers > 0 {
            about.push(format!("{} attached", s.followers));
        }
        about.push(s.placement.describe());
        let title = div()
            .flex()
            .items_center()
            .gap_2()
            .text_xs()
            .child(div().font_weight(gpui::FontWeight::SEMIBOLD).child(s.name.clone()))
            .child(div().text_color(muted()).child(about.join(" · ")))
            .when(!s.placement.source.is_measured(), |d| {
                d.child(div().text_color(rgb(0xd8a657)).child("model"))
            })
            .when(s.offset, |d| {
                d.child(div().text_color(rgb(0xd8a657)).child(match &s.leader {
                    Some(leader) => format!("● moved away from its place on {leader}"),
                    None => "● moved from its original position".to_string(),
                }))
            });

        let actions = div()
            .flex()
            .flex_wrap()
            .gap_1()
            .child(button("zoom-to", "Zoom to", "Move the camera to this object").on_click(cx.listener(
                move |this, _, _, cx| {
                    this.viewer.update(cx, |v, cx| v.zoom_to_entity(index, cx));
                },
            )))
            .child(
                button("grab", "Move (G)", "Move it with the mouse. X/Y/Z lock an axis, click confirms, Esc cancels")
                    .on_click(cx.listener(|this, _, window, cx| this.start_pose(PoseMode::Grab, window, cx))),
            )
            .child(
                button("rotate", "Rotate (R)", "Rotate it with the mouse. X/Y/Z lock an axis, click confirms, Esc cancels")
                    .on_click(cx.listener(|this, _, window, cx| this.start_pose(PoseMode::Rotate, window, cx))),
            )
            .child(
                button(
                    "reset-position",
                    "Reset position",
                    match &s.leader {
                        Some(leader) => format!("Put it back in its place on {leader}"),
                        None => "Put it back where its file has it; attached results come along".to_string(),
                    },
                )
                .disabled(!s.offset)
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.viewer.update(cx, |v, cx| v.reset_position(index, cx));
                })),
            )
            .when(s.loose > 1, |d| {
                d.child(
                    button(
                        "arrange",
                        "Arrange",
                        format!(
                            "Lay the {} objects in the scene out side by side, in the order they were added.                              Attached results come along; Ctrl+Z puts them all back",
                            s.loose
                        ),
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.viewer.update(cx, |v, cx| v.tidy_scene(cx));
                    })),
                )
            })
            .when(s.protein, |d| {
                d.child(
                    button(
                        "superpose",
                        "Superpose onto ▾",
                        "Move this protein so it fits onto another one you choose",
                    )
                    .on_click(cx.listener(|this, _, _, cx| this.toggle_bar_menu(BarMenu::Superpose, cx))),
                )
            })
            .child(
                button("undo", "Undo", "Undo the last move or removal (Ctrl+Z)")
                    .disabled(!can_undo)
                    .on_click(cx.listener(|this, _, _, cx| this.viewer.update(cx, |v, cx| v.undo(cx)))),
            )
            .child(
                button("redo", "Redo", "Redo what was undone (Ctrl+Shift+Z)")
                    .disabled(!can_redo)
                    .on_click(cx.listener(|this, _, _, cx| this.viewer.update(cx, |v, cx| v.redo(cx)))),
            )
            .child(
                button("more", "More ▾", "Save a copy, make the position permanent, attach or detach")
                    .on_click(cx.listener(|this, _, _, cx| this.toggle_bar_menu(BarMenu::More, cx))),
            );

        let mut bar = card().child(title).child(actions);
        if s.frames > 1 {
            let (frame, frames) = (s.frame, s.frames);
            let play = button(
                "play",
                if playing { "Pause" } else { "Play" },
                "Play the frames (Space)",
            )
            .on_click(cx.listener(|this, _, _, cx| this.viewer.update(cx, |v, cx| v.toggle_playback(cx))));
            bar = bar.child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .text_xs()
                    .child(button("frame-prev", "◀", "Previous frame").on_click(cx.listener(
                        move |this, _, _, cx| {
                            this.viewer.update(cx, |v, cx| v.set_frame(index, (frame + frames - 1) % frames, cx));
                        },
                    )))
                    .child(format!("frame {}/{}", frame + 1, frames))
                    .child(button("frame-next", "▶", "Next frame").on_click(cx.listener(move |this, _, _, cx| {
                        this.viewer.update(cx, |v, cx| v.set_frame(index, (frame + 1) % frames, cx));
                    })))
                    .child(if playing { play.primary() } else { play })
                    .child(
                        button(
                            "fit-frames",
                            "Remove drift between frames",
                            "Superpose every frame onto frame 1 (Cα). This changes the frames' coordinates",
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            let r = this.viewer.update(cx, |v, cx| v.fit_frames(index, 0, cx));
                            this.status = Some(match r {
                                Ok(rmsd) => format!("Frames fitted to frame 1 (mean Cα RMSD {rmsd:.2} Å)"),
                                Err(e) => format!("{e:#}"),
                            });
                            cx.notify();
                        })),
                    ),
            );
        }
        Some(stack.child(bar))
    }

    /// The list of mouse and keyboard controls, behind the `?` button.
    pub(crate) fn render_help(&self, cx: &mut Context<Self>) -> gpui::Div {
        const GROUPS: [(&str, &[(&str, &str)]); 4] = [
            (
                "Mouse",
                &[
                    ("Drag", "orbit"),
                    ("Shift-drag, or right-drag", "pan"),
                    ("Wheel", "zoom"),
                    ("Click an atom", "select its residue"),
                    ("Right-click", "measure, select, centre, docking box, volume"),
                    ("Drag a box handle", "move or resize the docking box"),
                ],
            ),
            (
                "Move objects",
                &[
                    ("G / R", "move / rotate the selected object"),
                    ("X Y Z", "lock to an axis (twice: its own axis)"),
                    ("Wheel while moving", "depth"),
                    ("Click or Enter", "confirm"),
                    ("Esc or right-click", "cancel"),
                    ("Ctrl+Z / Ctrl+Shift+Z", "undo / redo"),
                ],
            ),
            (
                "Build on a ligand",
                &[
                    ("Right-click an atom", "grow from it, or turn a bond at it"),
                    ("B", "pick the hydrogen to grow a fragment from"),
                    ("T", "turn a bond: click its two atoms"),
                    ("Mouse / wheel", "turn it · wheel steps 5° · Shift snaps"),
                    ("F", "turn the other side of the bond instead"),
                    ("Click or Enter", "keep the angle"),
                    ("Esc", "put it back"),
                ],
            ),
            (
                "View and measure",
                &[
                    ("Home", "fit everything in view"),
                    ("M / A / D", "measure distance / angle / dihedral"),
                    ("Space", "play or pause frames"),
                    ("↑ / ↓", "previous / next result"),
                    ("?", "show or hide this list"),
                ],
            ),
        ];
        let mut panel = card().w(px(380.0)).text_xs().child(
            div()
                .flex()
                .justify_between()
                .items_center()
                .child(div().font_weight(gpui::FontWeight::SEMIBOLD).child("Controls"))
                .child(
                    button("close-help", "×", "Close (?)")
                        .ghost()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.help_open = false;
                            cx.notify();
                        })),
                ),
        );
        for (title, rows) in GROUPS {
            panel = panel.child(div().pt_1().text_color(muted()).child(title.to_uppercase()));
            for (keys, what) in rows {
                panel = panel.child(
                    div()
                        .flex()
                        .gap_2()
                        .child(div().w(px(160.0)).flex_none().child(*keys))
                        .child(div().flex_1().text_color(muted()).child(*what)),
                );
            }
        }
        panel
    }
}
