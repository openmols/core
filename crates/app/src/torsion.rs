//! Turning a bond by hand, with the fit reported while the mouse moves.
//!
//! Like `Pose`, a twist in progress keeps a snapshot of where everything was
//! when it began and recomputes from it on every mouse move. Nothing is
//! applied incrementally, so a long drag cannot accumulate float error and
//! cancelling is just putting the snapshot back.
//!
//! The expensive part would be asking "what does the moving branch now hit?"
//! sixty times a second against a whole protein. It is made cheap exactly,
//! not approximately: the moving atoms turn rigidly about a fixed axis, so
//! every position any of them can *ever* take lies inside one sphere about the
//! pivot. Filtering the rest of the scene with that sphere once, at the start,
//! is therefore valid for the whole drag.

use glam::{Mat4, Vec3};
use gpui::{Pixels, Point};
use molecule::Structure;
use molecule::geometry::{self, ContactKind, Site};
use molecule::topology::Rotatable;

/// Radians per pixel of horizontal mouse travel. The same feel as posing.
pub const TWIST_SPEED: f32 = 0.01;

/// Degrees per wheel detent, for setting an angle exactly.
pub const WHEEL_STEP: f32 = 5.0;

/// How far beyond the swept volume to keep atoms. Contacts are reported to
/// 4 Å and hydrogen bonds to 3.5 Å, so 5 Å leaves room for both.
pub const REACH: f32 = 5.0;

/// Entities larger than this are not twisted: every mouse move re-uploads the
/// entity's buffers, and a protein would not keep up. A ligand is tens of atoms.
pub const MAX_ATOMS: usize = 1000;

/// How the moving branch sits against everything around it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Feedback {
    /// Closer than 75% of the summed van der Waals radii, against other objects.
    pub clashes: usize,
    pub contacts: usize,
    pub hbonds: usize,
    /// Clashes of the molecule with itself, bonded neighbours excluded.
    pub internal: usize,
    /// The worst overlap with another object: how close, and which atoms
    /// (`moving atom`, index into the gathered sites).
    pub worst: Option<(f32, usize, usize)>,
}

impl Feedback {
    /// Is this an arrangement a chemist would accept?
    pub fn is_clear(&self) -> bool {
        self.clashes == 0 && self.internal == 0
    }

    /// One line for the badge.
    pub fn summary(&self) -> String {
        let mut parts = Vec::new();
        if self.clashes > 0 {
            parts.push(format!("{} clash{}", self.clashes, if self.clashes == 1 { "" } else { "es" }));
        }
        if self.internal > 0 {
            parts.push(format!("{} with itself", self.internal));
        }
        if self.hbonds > 0 {
            parts.push(format!("{} H-bond{}", self.hbonds, if self.hbonds == 1 { "" } else { "s" }));
        }
        parts.push(format!("{} contacts", self.contacts));
        parts.join(" · ")
    }
}

/// A twist in progress.
pub struct Torsion {
    pub entity: usize,
    pub bond: Rotatable,
    /// Every atom of the entity as it was when the twist began, in the
    /// structure's own coordinates.
    pub start: Vec<Vec3>,
    /// The dihedral when the twist began, degrees.
    pub start_angle: f32,
    pub start_mouse: Option<Point<Pixels>>,
    pub mouse: Option<Point<Pixels>>,
    /// Wheel detents, [`WHEEL_STEP`] degrees each.
    pub steps: i32,
    /// Snap the angle to whole [`WHEEL_STEP`] degrees (Shift).
    pub snap: bool,
    /// Atoms of *other* objects the moving branch could reach, in world
    /// coordinates, gathered once.
    pub near: Vec<Site>,
    /// Which entity and atom each near site is, for naming the worst contact.
    pub near_origin: Vec<(usize, usize)>,
    pub feedback: Feedback,
}

impl Torsion {
    /// How far the bond has been turned from where it started, radians.
    pub fn turn(&self) -> f32 {
        let dragged = match (self.start_mouse, self.mouse) {
            (Some(a), Some(b)) => f32::from(b.x - a.x) * TWIST_SPEED,
            _ => 0.0,
        };
        let stepped = self.steps as f32 * WHEEL_STEP.to_radians();
        let total = dragged + stepped;
        if self.snap {
            let step = WHEEL_STEP.to_radians();
            (total / step).round() * step
        } else {
            total
        }
    }

    /// The dihedral the readout shows, degrees in (-180, 180].
    pub fn angle(&self) -> f32 {
        let a = self.start_angle + self.turn().to_degrees();
        let wrapped = (a + 180.0).rem_euclid(360.0) - 180.0;
        if wrapped == -180.0 { 180.0 } else { wrapped }
    }

    /// The entity's atom positions at the current angle, from the snapshot.
    pub fn positions(&self) -> Vec<Vec3> {
        let mut positions = self.start.clone();
        molecule::topology::rotate_about_bond(
            &mut positions,
            self.bond.fixed,
            self.bond.moving,
            &self.bond.side,
            self.turn(),
        );
        positions
    }
}

/// Atoms of every *other* visible object that the moving branch could reach,
/// whatever angle the bond is turned to.
///
/// The branch turns rigidly about the bond axis, so each moving atom stays on
/// a circle about the pivot. Everything any of them can reach therefore lies
/// within `max |p - pivot| + reach` of the pivot, and filtering once with that
/// radius is exact for the whole drag rather than a guess at a safe margin.
pub fn gather<'a>(
    others: impl Iterator<Item = (usize, &'a Structure, Mat4, bool)>,
    moving: &[u32],
    start: &[Vec3],
    pivot: Vec3,
    transform: Mat4,
    reach: f32,
) -> (Vec<Site>, Vec<(usize, usize)>) {
    let pivot_world = transform.transform_point3(pivot);
    let radius = moving
        .iter()
        .map(|&a| transform.transform_point3(start[a as usize]).distance(pivot_world))
        .fold(0.0f32, f32::max)
        + reach;

    let mut sites = Vec::new();
    let mut origin = Vec::new();
    for (index, structure, at, visible) in others {
        if !visible {
            continue;
        }
        for (i, atom) in structure.atoms.iter().enumerate() {
            let pos = at.transform_point3(atom.position);
            if pos.distance(pivot_world) <= radius {
                sites.push(Site { pos, element: atom.element, id: sites.len() });
                origin.push((index, i));
            }
        }
    }
    (sites, origin)
}

/// How the moving branch sits at these positions.
pub fn feedback(structure: &Structure, positions: &[Vec3], transform: Mat4, moving: &[u32], near: &[Site]) -> Feedback {
    let mut f = Feedback {
        internal: molecule::topology::internal_clashes(structure, positions).len(),
        ..Default::default()
    };
    if near.is_empty() {
        return f;
    }
    let moving_sites: Vec<Site> = moving
        .iter()
        .map(|&a| Site {
            pos: transform.transform_point3(positions[a as usize]),
            element: structure.atoms[a as usize].element,
            id: a as usize,
        })
        .collect();
    for c in geometry::contacts(&moving_sites, near, 4.0) {
        match c.kind {
            ContactKind::Clash => {
                f.clashes += 1;
                let overlap = 0.75
                    * (structure.atoms[c.a].element.vdw_radius() + near[c.b].element.vdw_radius())
                    - c.distance;
                if f.worst.is_none_or(|(w, _, _)| overlap > w) {
                    f.worst = Some((overlap, c.a, c.b));
                }
            }
            ContactKind::HBond => f.hbonds += 1,
            ContactKind::Contact => f.contacts += 1,
        }
    }
    f
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::px;
    use molecule::topology;

    fn mk1() -> Structure {
        molecule::sdf::parse(include_str!("../../../assets/MK1_ideal.sdf")).unwrap()
    }

    /// The claim the per-frame cost rests on: an atom the sphere left out can
    /// never come within reach of the moving branch, at any angle.
    #[test]
    fn the_filter_cannot_miss_anything_the_twist_could_reach() {
        let s = mk1();
        let bonds = topology::rotatable_bonds(&s);
        let start: Vec<Vec3> = s.atoms.iter().map(|a| a.position).collect();
        // A grid of probe points around the molecule stands in for a protein.
        let probes: Vec<Vec3> = (-12..=12)
            .step_by(2)
            .flat_map(|x| {
                (-12..=12).step_by(2).flat_map(move |y| {
                    (-12..=12).step_by(2).map(move |z| Vec3::new(x as f32, y as f32, z as f32))
                })
            })
            .collect();

        for bond in bonds.iter().take(4) {
            let pivot = start[bond.fixed as usize];
            let radius = bond
                .side
                .iter()
                .map(|&a| start[a as usize].distance(pivot))
                .fold(0.0f32, f32::max)
                + REACH;
            let excluded: Vec<Vec3> = probes.iter().copied().filter(|p| p.distance(pivot) > radius).collect();
            assert!(!excluded.is_empty(), "the test would prove nothing with nothing excluded");

            // Turn the bond the whole way round and check every excluded point
            // stays further than REACH from every moving atom.
            for step in 0..72 {
                let mut p = start.clone();
                topology::rotate_about_bond(
                    &mut p,
                    bond.fixed,
                    bond.moving,
                    &bond.side,
                    (step as f32 * 5.0f32).to_radians(),
                );
                for &a in &bond.side {
                    for e in &excluded {
                        assert!(
                            p[a as usize].distance(*e) > REACH,
                            "atom {a} reached an excluded point at {}°",
                            step * 5
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_angle_follows_the_mouse_and_the_wheel() {
        let s = mk1();
        let bond = topology::rotatable_bonds(&s)[0].clone();
        let start: Vec<Vec3> = s.atoms.iter().map(|a| a.position).collect();
        let start_angle = bond.angle(&start);
        let mut t = Torsion {
            entity: 0,
            bond,
            start,
            start_angle,
            start_mouse: None,
            mouse: None,
            steps: 0,
            snap: false,
            near: Vec::new(),
            near_origin: Vec::new(),
            feedback: Feedback::default(),
        };
        assert_eq!(t.turn(), 0.0);
        // No turn means the dihedral the bond already had.
        let same = (t.angle() - start_angle).rem_euclid(360.0);
        assert!(same < 1e-3 || same > 360.0 - 1e-3, "{} vs {start_angle}", t.angle());

        // Each detent is exactly one step, and they add up.
        t.steps = 4;
        assert!((t.turn().to_degrees() - 4.0 * WHEEL_STEP).abs() < 1e-3);
        t.steps = -2;
        assert!((t.turn().to_degrees() + 2.0 * WHEEL_STEP).abs() < 1e-3);

        // Dragging right turns the bond; the travel scales linearly.
        t.steps = 0;
        t.start_mouse = Some(Point { x: px(100.0), y: px(0.0) });
        t.mouse = Some(Point { x: px(150.0), y: px(0.0) });
        let half = t.turn();
        t.mouse = Some(Point { x: px(200.0), y: px(0.0) });
        assert!((t.turn() - 2.0 * half).abs() < 1e-5);

        // Shift snaps to whole steps.
        t.snap = true;
        assert!((t.turn().to_degrees() / WHEEL_STEP).fract().abs() < 1e-3);

        // The readout always lands in (-180, 180].
        t.snap = false;
        for steps in [-100, -37, 0, 37, 100] {
            t.steps = steps;
            let a = t.angle();
            assert!(a > -180.0 && a <= 180.0, "{steps} detents gave {a}°");
        }
    }

    /// Turning the molecule's own atoms against itself is reported, and the
    /// positions always come from the snapshot rather than the last frame.
    #[test]
    fn folding_a_bond_is_reported_and_is_reversible() {
        let s = mk1();
        let bond = topology::rotatable_bonds(&s)[0].clone();
        let start: Vec<Vec3> = s.atoms.iter().map(|a| a.position).collect();
        let mut t = Torsion {
            entity: 0,
            bond: bond.clone(),
            start: start.clone(),
            start_angle: bond.angle(&start),
            start_mouse: None,
            mouse: None,
            steps: 0,
            snap: false,
            near: Vec::new(),
            near_origin: Vec::new(),
            feedback: Feedback::default(),
        };
        // No turn: exactly the coordinates it began with.
        assert_eq!(t.positions(), start);

        // A full turn comes back to where it started.
        t.steps = (360.0 / WHEEL_STEP) as i32;
        let round = t.positions();
        let drift = start.iter().zip(&round).map(|(a, b)| a.distance(*b)).fold(0.0f32, f32::max);
        assert!(drift < 1e-3, "a full turn drifted {drift} Å");

        // The atoms off the moving side never move, whatever the angle.
        t.steps = 13;
        let turned = t.positions();
        for (i, (a, b)) in start.iter().zip(&turned).enumerate() {
            if !bond.side.contains(&(i as u32)) {
                assert_eq!(a, b, "atom {i} is not on the moving side but moved");
            }
        }

        let clear = feedback(&s, &start, Mat4::IDENTITY, &bond.side, &[]);
        assert_eq!(clear.internal, 0, "the deposited geometry does not clash with itself");
        assert!(clear.is_clear() && clear.summary().contains("0 contacts"));
    }

    /// Only the atoms within the swept sphere are gathered, and they are
    /// reported in world coordinates.
    #[test]
    fn nearby_objects_are_gathered_once_in_world_space() {
        let s = mk1();
        let bond = topology::rotatable_bonds(&s)[0].clone();
        let start: Vec<Vec3> = s.atoms.iter().map(|a| a.position).collect();
        let pivot = start[bond.fixed as usize];
        let shift = Mat4::from_translation(Vec3::new(100.0, 0.0, 0.0));

        // The same molecule, moved far away, is out of reach entirely.
        let (far, _) = gather(
            std::iter::once((1, &s, shift, true)),
            &bond.side,
            &start,
            pivot,
            Mat4::IDENTITY,
            REACH,
        );
        assert!(far.is_empty(), "an object 100 Å away was gathered");

        // Sitting on top of it, everything within the sphere is gathered.
        let (near, origin) = gather(
            std::iter::once((1, &s, Mat4::IDENTITY, true)),
            &bond.side,
            &start,
            pivot,
            Mat4::IDENTITY,
            REACH,
        );
        assert!(!near.is_empty());
        assert_eq!(near.len(), origin.len());
        assert!(origin.iter().all(|(e, _)| *e == 1));
        let radius = bond.side.iter().map(|&a| start[a as usize].distance(pivot)).fold(0.0f32, f32::max) + REACH;
        assert!(near.iter().all(|s| s.pos.distance(pivot) <= radius + 1e-4));

        // A hidden object is left out, and its clashes with it are not reported.
        let (hidden, _) = gather(
            std::iter::once((1, &s, Mat4::IDENTITY, false)),
            &bond.side,
            &start,
            pivot,
            Mat4::IDENTITY,
            REACH,
        );
        assert!(hidden.is_empty());

        // Overlapping itself exactly is every kind of too close.
        let f = feedback(&s, &start, Mat4::IDENTITY, &bond.side, &near);
        assert!(f.clashes > 0 && !f.is_clear());
        let (overlap, _, _) = f.worst.unwrap();
        assert!(overlap > 0.0, "the worst overlap should be a positive distance");
        assert!(f.summary().contains("clash"));
    }
}
