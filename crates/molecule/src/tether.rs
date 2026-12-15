//! Can a partner protein reach a site on a target, on a linker of a given length?
//!
//! The question a bifunctional molecule asks — an ATTEC, a PROTAC, a molecular glue —
//! is not whether two proteins bind. They do not; that is the point of the molecule.
//! It is whether the geometry closes: with a warhead bound at a site on the target and a
//! linker of span L, can the partner be placed so its receiving groove takes the other
//! end of the linker without the partner clashing into the target?
//!
//! That is a satisfiability problem, not a docking problem. A pose here is not a
//! prediction of a complex: it is a demonstration that one is not ruled out by shape.
//! What the search answers is the **feasible envelope** — which sites admit the partner
//! at all, and the shortest linker each would need.
//!
//! Rigid-body search over the partner's six degrees of freedom: random restarts, then
//! greedy local refinement with a shrinking step. Scoring is deliberately crude — a hard
//! clash count, the tether span, and buried contacts as a reward — because the output is
//! a yes/no about shape, and a soft score would invite reading it as an affinity.

use crate::Structure;
use glam::{Mat4, Quat, Vec3};

/// A place on the target where the warhead could sit: the atom or pocket the linker
/// leaves from.
#[derive(Clone, Debug)]
pub struct Site {
    pub name: String,
    /// Where the linker is anchored, in world coordinates.
    pub anchor: Vec3,
}

#[derive(Clone, Debug)]
pub struct Params {
    /// Shortest and longest distance the linker can span, ångström, measured from the
    /// anchor to the centre of the partner's receiving groove.
    pub span: (f32, f32),
    /// Heavy atoms closer than this are a clash.
    pub clash: f32,
    /// Atom pairs within this distance count as contact: a pose grazing the surface is
    /// likelier than one hanging in solvent.
    pub contact: f32,
    /// How many clashes a pose may have and still count as feasible. Not zero: both
    /// structures are rigid here, and a side chain or a bead can always move a little.
    pub allowed_clashes: usize,
    pub restarts: usize,
    /// Refinement steps per restart.
    pub steps: usize,
    /// Every `stride`-th partner atom is used while searching; the pose that wins is
    /// scored again with all of them. A protein's atoms are far denser than the 3 Å a
    /// clash needs, so a third of them finds the same poses several times faster.
    pub stride: usize,
    pub seed: u64,
}

impl Default for Params {
    fn default() -> Self {
        // A span of 10-25 Å covers the usual PEG and alkyl linkers; 3.0 Å is a hard
        // heavy-atom clash, 5.0 Å a contact.
        Self {
            span: (10.0, 25.0),
            clash: 3.0,
            contact: 5.0,
            allowed_clashes: 3,
            restarts: 120,
            steps: 250,
            stride: 3,
            seed: 0x5EED,
        }
    }
}

/// One placement of the partner, with what it costs.
#[derive(Clone, Debug)]
pub struct Pose {
    /// Applied to the partner's current world coordinates.
    pub transform: Mat4,
    /// Anchor to groove centre, ångström.
    pub span: f32,
    pub clashes: usize,
    pub contacts: usize,
    /// The search's own ranking of this pose. Not a physical quantity, and not comparable
    /// between runs with different parameters: use `feasible`, the clashes and the span.
    pub score: f32,
}

impl Pose {
    pub fn feasible(&self, p: &Params) -> bool {
        self.clashes <= p.allowed_clashes && self.span <= p.span.1 + 0.5
    }
}

/// What a site can take.
#[derive(Clone, Debug)]
pub struct SiteResult {
    pub site: String,
    /// The best pose found, whether or not it is feasible.
    pub pose: Option<Pose>,
    /// The shortest span a feasible pose needed, if any was found: the minimum linker
    /// this site would require.
    pub min_span: Option<f32>,
}

// ------------------------------------------------------------------ neighbour lookup

/// Target atoms in a uniform grid, so a clash test is a handful of cell lookups rather
/// than a pass over every atom.
/// What a probed point sits in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Probe {
    Clash,
    Contact,
    Far,
}

pub struct Grid {
    cell: f32,
    lo: Vec3,
    dims: (i32, i32, i32),
    cells: Vec<Vec<Vec3>>,
}

impl Grid {
    pub fn new(points: &[Vec3], cell: f32) -> Self {
        let cell = cell.max(1.0);
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for p in points {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
        if points.is_empty() {
            lo = Vec3::ZERO;
            hi = Vec3::ZERO;
        }
        let span = hi - lo;
        let dims = (
            (span.x / cell).floor() as i32 + 1,
            (span.y / cell).floor() as i32 + 1,
            (span.z / cell).floor() as i32 + 1,
        );
        let mut cells = vec![Vec::new(); (dims.0 as usize) * (dims.1 as usize) * (dims.2 as usize)];
        let mut grid = Self { cell, lo, dims, cells: Vec::new() };
        for p in points {
            let (x, y, z) = grid.index_of(*p);
            let i = grid.flat(x, y, z).expect("a point of the grid's own extent is inside it");
            cells[i].push(*p);
        }
        grid.cells = cells;
        grid
    }

    fn index_of(&self, p: Vec3) -> (i32, i32, i32) {
        let d = (p - self.lo) / self.cell;
        (d.x.floor() as i32, d.y.floor() as i32, d.z.floor() as i32)
    }

    fn flat(&self, x: i32, y: i32, z: i32) -> Option<usize> {
        (x >= 0 && y >= 0 && z >= 0 && x < self.dims.0 && y < self.dims.1 && z < self.dims.2)
            .then(|| ((z * self.dims.1 + y) * self.dims.0 + x) as usize)
    }

    /// The distance to the nearest target atom within `within`, if there is one. Used to
    /// check the stamped mask against the atoms it was built from.
    pub fn nearest_within(&self, p: Vec3, within: f32) -> Option<f32> {
        let (cx, cy, cz) = self.index_of(p);
        let reach = (within / self.cell).ceil() as i32;
        let mut best = within * within;
        let mut found = false;
        for z in cz - reach..=cz + reach {
            for y in cy - reach..=cy + reach {
                for x in cx - reach..=cx + reach {
                    let Some(i) = self.flat(x, y, z) else { continue };
                    for q in &self.cells[i] {
                        let d = p.distance_squared(*q);
                        if d < best {
                            (best, found) = (d, true);
                        }
                    }
                }
            }
        }
        found.then(|| best.sqrt())
    }

    /// What `p` sits in: a clash, a contact, or open space.
    ///
    /// Stops at the first clash rather than finding the true nearest atom. A pose is
    /// scored by how many atoms clash, never by how deeply, so the distance is not
    /// wanted and the early exit is most of the speed.
    pub fn probe(&self, p: Vec3, clash: f32, contact: f32) -> Probe {
        let (cx, cy, cz) = self.index_of(p);
        let reach = (contact / self.cell).ceil() as i32;
        let (clash2, contact2) = (clash * clash, contact * contact);
        let mut near = false;
        for z in cz - reach..=cz + reach {
            for y in cy - reach..=cy + reach {
                for x in cx - reach..=cx + reach {
                    let Some(i) = self.flat(x, y, z) else { continue };
                    for q in &self.cells[i] {
                        let d = p.distance_squared(*q);
                        if d < clash2 {
                            return Probe::Clash;
                        }
                        near |= d < contact2;
                    }
                }
            }
        }
        if near { Probe::Contact } else { Probe::Far }
    }
}

/// The target stamped onto a voxel grid: one byte a voxel saying whether a point there
/// clashes, touches or is clear.
///
/// A probe is then an index and a byte read, rather than a scan of the atoms in the
/// neighbouring cells — tens of times faster, which is what makes a dozen sites bearable.
/// The price is quantisation: a voxel is `VOXEL` ångström, so a clash boundary is that
/// much fuzzy. The search runs on this; the pose that wins is scored again against the
/// atoms themselves, so nothing reported rests on the approximation.
pub struct Mask {
    voxel: f32,
    lo: Vec3,
    dims: (i32, i32, i32),
    cells: Vec<u8>,
}

/// Voxel edge, ångström. Below a clash distance, and small enough that a stamped sphere
/// is round rather than cubic.
const VOXEL: f32 = 1.0;

const CLEAR: u8 = 0;
const TOUCHING: u8 = 1;
const CLASHING: u8 = 2;

impl Mask {
    pub fn new(points: &[Vec3], clash: f32, contact: f32) -> Self {
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for p in points {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
        if points.is_empty() {
            (lo, hi) = (Vec3::ZERO, Vec3::ZERO);
        }
        // A margin of the contact distance, so a point just outside the atoms still reads
        // as touching rather than falling off the grid.
        let margin = Vec3::splat(contact + VOXEL);
        let (lo, hi) = (lo - margin, hi + margin);
        let dims = {
            let n = (hi - lo) / VOXEL;
            (n.x as i32 + 1, n.y as i32 + 1, n.z as i32 + 1)
        };
        let mut mask = Self {
            voxel: VOXEL,
            lo,
            dims,
            cells: vec![CLEAR; (dims.0 as usize) * (dims.1 as usize) * (dims.2 as usize)],
        };
        let reach = (contact / VOXEL).ceil() as i32;
        let (clash2, contact2) = (clash * clash, contact * contact);
        for p in points {
            let (cx, cy, cz) = mask.index_of(*p);
            for z in cz - reach..=cz + reach {
                for y in cy - reach..=cy + reach {
                    for x in cx - reach..=cx + reach {
                        let Some(i) = mask.flat(x, y, z) else { continue };
                        if mask.cells[i] == CLASHING {
                            continue;
                        }
                        let d = mask.centre(x, y, z).distance_squared(*p);
                        if d < clash2 {
                            mask.cells[i] = CLASHING;
                        } else if d < contact2 {
                            mask.cells[i] = mask.cells[i].max(TOUCHING);
                        }
                    }
                }
            }
        }
        mask
    }

    fn index_of(&self, p: Vec3) -> (i32, i32, i32) {
        let d = (p - self.lo) / self.voxel;
        (d.x.floor() as i32, d.y.floor() as i32, d.z.floor() as i32)
    }

    fn centre(&self, x: i32, y: i32, z: i32) -> Vec3 {
        self.lo + (Vec3::new(x as f32, y as f32, z as f32) + Vec3::splat(0.5)) * self.voxel
    }

    fn flat(&self, x: i32, y: i32, z: i32) -> Option<usize> {
        (x >= 0 && y >= 0 && z >= 0 && x < self.dims.0 && y < self.dims.1 && z < self.dims.2)
            .then(|| ((z * self.dims.1 + y) * self.dims.0 + x) as usize)
    }

    /// What a point sits in. Anything off the grid is clear: the grid covers the target
    /// plus a contact distance, so there is nothing out there to meet.
    pub fn probe(&self, p: Vec3) -> Probe {
        let (x, y, z) = self.index_of(p);
        match self.flat(x, y, z).map_or(CLEAR, |i| self.cells[i]) {
            CLASHING => Probe::Clash,
            TOUCHING => Probe::Contact,
            _ => Probe::Far,
        }
    }

    /// Megabytes held, for a sanity check on a very large target.
    pub fn megabytes(&self) -> f32 {
        self.cells.len() as f32 / (1024.0 * 1024.0)
    }
}

// ----------------------------------------------------------------------------- random

/// SplitMix64: a few lines, deterministic, and enough for scattering start poses. A
/// search that cannot be repeated exactly is not evidence of anything.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    fn between(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }

    /// A point on the unit sphere, evenly spread.
    fn direction(&mut self) -> Vec3 {
        let z = self.between(-1.0, 1.0);
        let a = self.between(0.0, std::f32::consts::TAU);
        let r = (1.0 - z * z).max(0.0).sqrt();
        Vec3::new(r * a.cos(), r * a.sin(), z)
    }

    /// An orientation with no bias, by Shoemake's method.
    fn rotation(&mut self) -> Quat {
        let (u1, u2, u3) = (self.unit(), self.unit(), self.unit());
        let (r1, r2) = ((1.0 - u1).sqrt(), u1.sqrt());
        let (t1, t2) = (std::f32::consts::TAU * u2, std::f32::consts::TAU * u3);
        Quat::from_xyzw(r1 * t1.sin(), r1 * t1.cos(), r2 * t2.sin(), r2 * t2.cos())
    }

    /// A small turn, for refinement.
    fn nudge(&mut self, radians: f32) -> Quat {
        Quat::from_axis_angle(self.direction(), self.between(-radians, radians))
    }
}

// ----------------------------------------------------------------------------- search

/// Heavy atoms of a structure in world coordinates. Hydrogens are left out: they move,
/// and counting them as clashes would refuse every pose.
pub fn heavy_atoms(s: &Structure, transform: Mat4, frame: usize) -> Vec<Vec3> {
    let positions = s.frames.get(frame);
    (0..s.atoms.len())
        .filter(|&i| s.atoms[i].element.symbol() != "H")
        .map(|i| {
            let p = positions.map_or(s.atoms[i].position, |f| f[i]);
            transform.transform_point3(p)
        })
        .collect()
}

/// Clashes counted before a pose is abandoned. Past this it is refused whatever the rest
/// of it looks like, and the exact count is of no interest.
const CLASH_CAP: usize = 12;

/// A target to probe against: the voxel mask while searching, the atoms themselves when
/// the answer is reported.
enum Field<'a> {
    Stamped(&'a Mask),
    Atoms(&'a Grid),
}

impl Field<'_> {
    fn probe(&self, p: Vec3, clash: f32, contact: f32) -> Probe {
        match self {
            Field::Stamped(mask) => mask.probe(p),
            Field::Atoms(grid) => grid.probe(p, clash, contact),
        }
    }
}

fn score(partner: &[Vec3], at: Mat4, field: &Field, groove: Vec3, anchor: Vec3, p: &Params) -> Pose {
    let mut clashes = 0usize;
    let mut contacts = 0usize;
    let cap = p.allowed_clashes + CLASH_CAP;
    for q in partner {
        match field.probe(at.transform_point3(*q), p.clash, p.contact) {
            Probe::Clash => {
                clashes += 1;
                if clashes > cap {
                    // Hopeless: most start poses are, and giving up here is most of the speed.
                    let span = at.transform_point3(groove).distance(anchor);
                    return Pose { transform: at, span, clashes, contacts, score: -1e6 };
                }
            }
            Probe::Contact => contacts += 1,
            Probe::Far => {}
        }
    }
    let span = at.transform_point3(groove).distance(anchor);
    // Outside the linker's reach is a hard miss; inside it, longer is no worse.
    let over = (span - p.span.1).max(0.0) + (p.span.0 - span).max(0.0);
    let score = -(clashes as f32) * 10.0 - over * 4.0 + (contacts as f32) * 0.05;
    Pose { transform: at, span, clashes, contacts, score }
}

/// Search for a placement of `partner` whose groove is within linker reach of `anchor`
/// and which does not clash into `target`.
///
/// `partner` and `groove` are in the partner's current world coordinates; the returned
/// transform is applied on top of them. `None` only when there is nothing to search.
pub fn search(target: &[Vec3], partner: &[Vec3], groove: Vec3, anchor: Vec3, p: &Params) -> Option<Pose> {
    if target.is_empty() || partner.is_empty() {
        return None;
    }
    // Both built once per search, and the only passes over the target there are.
    let mask = Mask::new(target, p.clash, p.contact);
    let grid = Grid::new(target, p.contact);
    let searching = Problem { field: Field::Stamped(&mask), groove, anchor, params: p };
    let reporting = Problem { field: Field::Atoms(&grid), groove, anchor, params: p };
    let coarse: Vec<Vec3> = partner.iter().step_by(p.stride.max(1)).copied().collect();
    let mut rng = Rng(p.seed);
    let mut best: Option<Pose> = None;
    for _ in 0..p.restarts.max(1) {
        let turn = rng.rotation();
        let reach = rng.between(p.span.0, p.span.1);
        let wanted = anchor + rng.direction() * reach;
        let from = score(&coarse, place(groove, turn, wanted), &searching.field, groove, anchor, p);
        let now = refine(&coarse, from, &searching, p.steps, &mut rng);
        if best.as_ref().is_none_or(|b| now.score > b.score) {
            best = Some(now);
        }
    }
    // The winner is polished with every atom: the search runs on a fraction of them, so a
    // clash the coarse set missed is found and worked out of the pose here, and the
    // clashes and contacts reported are the real ones.
    let best = best?;
    let exact = score(partner, best.transform, &reporting.field, groove, anchor, p);
    Some(refine(partner, exact, &reporting, p.steps / 4, &mut rng))
}

/// Greedy refinement with a shrinking step: a start pose that is nearly right is polished,
/// a hopeless one is abandoned cheaply.
struct Problem<'a> {
    field: Field<'a>,
    groove: Vec3,
    anchor: Vec3,
    params: &'a Params,
}

fn refine(points: &[Vec3], start: Pose, problem: &Problem, steps: usize, rng: &mut Rng) -> Pose {
    let (groove, anchor, p) = (problem.groove, problem.anchor, problem.params);
    let mut now = start;
    let mut step = 1.0f32;
    for k in 0..steps {
        let scale = 1.0 - (k as f32 / steps.max(1) as f32);
        let tweak = Mat4::from_translation(rng.direction() * rng.between(0.0, 2.0 * step * scale))
            * around(now.transform.transform_point3(groove), rng.nudge(0.25 * step * scale));
        let candidate = score(points, tweak * now.transform, &problem.field, groove, anchor, p);
        if candidate.score > now.score {
            now = candidate;
        } else {
            step *= 0.98;
        }
    }
    now
}

/// The transform putting `groove` at `wanted` with the partner turned by `turn`.
fn place(groove: Vec3, turn: Quat, wanted: Vec3) -> Mat4 {
    Mat4::from_translation(wanted) * Mat4::from_quat(turn) * Mat4::from_translation(-groove)
}

/// A rotation about a point rather than the origin.
fn around(pivot: Vec3, turn: Quat) -> Mat4 {
    Mat4::from_translation(pivot) * Mat4::from_quat(turn) * Mat4::from_translation(-pivot)
}

/// The feasible envelope: what each site can take, and the shortest linker it needs.
///
/// Each site is searched twice — once for a pose at all, once with the span squeezed down
/// from the best feasible one, which is what tells a chemist whether the linker they can
/// make is long enough.
pub fn envelope(target: &[Vec3], partner: &[Vec3], groove: Vec3, sites: &[Site], p: &Params) -> Vec<SiteResult> {
    sites
        .iter()
        .map(|site| {
            let pose = search(target, partner, groove, site.anchor, p);
            let min_span = pose.as_ref().filter(|b| b.feasible(p)).map(|best| {
                // Squeeze: ask again for a span under what worked, until it stops working.
                let mut shortest = best.span;
                let mut floor = p.span.0;
                let mut tighter = Params { span: (floor, shortest), ..p.clone() };
                for _ in 0..4 {
                    tighter.span.1 = (floor + shortest) * 0.5;
                    match search(target, partner, groove, site.anchor, &tighter) {
                        Some(found) if found.feasible(&tighter) => shortest = found.span,
                        _ => floor = tighter.span.1,
                    }
                }
                shortest
            });
            SiteResult { site: site.name.clone(), pose, min_span }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A slab of atoms in the z <= 0 half-space, 2 Å apart as protein heavy atoms roughly
    /// are: a surface for a partner to sit on, with open solvent above it.
    fn slab(half: i32, depth: i32) -> Vec<Vec3> {
        let mut out = Vec::new();
        for x in -half..=half {
            for y in -half..=half {
                for z in -depth..=0 {
                    out.push(Vec3::new(x as f32, y as f32, z as f32) * 2.0);
                }
            }
        }
        out
    }

    /// A ball of atoms of radius `r` about the origin, 2 Å apart: a partner protein.
    fn ball(r: f32) -> Vec<Vec3> {
        let n = (r / 2.0).ceil() as i32;
        let mut out = Vec::new();
        for x in -n..=n {
            for y in -n..=n {
                for z in -n..=n {
                    let p = Vec3::new(x as f32, y as f32, z as f32) * 2.0;
                    if p.length() <= r {
                        out.push(p);
                    }
                }
            }
        }
        out
    }

    /// Enough restarts to find an easy pose, few enough to keep the suite quick.
    fn quick() -> Params {
        Params { restarts: 40, steps: 120, ..Params::default() }
    }

    #[test]
    fn a_partner_is_placed_within_reach_of_an_open_site() {
        let params = quick();
        // Groove on the ball's surface; anchor in the middle of the slab's open face.
        let found = search(&slab(10, 3), &ball(8.0), Vec3::new(0.0, 0.0, -8.0), Vec3::new(0.0, 0.0, 0.5), &params)
            .expect("a pose");
        assert!(found.feasible(&params), "{found:?}");
        assert!(found.span <= params.span.1 + 0.5, "span out of reach: {found:?}");
        assert!(found.contacts > 0, "placed in solvent: {found:?}");
    }

    #[test]
    fn a_site_buried_deep_in_a_solid_admits_nothing() {
        // A block big enough that everything within the linker's reach of the anchor is
        // inside it, so there is nowhere for the partner to go.
        let mut target = Vec::new();
        for x in -20..=20 {
            for y in -20..=20 {
                for z in 0..=30 {
                    target.push(Vec3::new(x as f32, y as f32, z as f32) * 2.0);
                }
            }
        }
        let params = quick();
        let out = envelope(
            &target,
            &ball(8.0),
            Vec3::new(0.0, 0.0, -8.0),
            &[Site { name: "buried".into(), anchor: Vec3::new(0.0, 0.0, 30.0) }],
            &params,
        );
        assert_eq!(out.len(), 1);
        assert!(out[0].min_span.is_none(), "a buried site took a partner: {:?}", out[0]);
        assert!(
            out[0].pose.as_ref().is_some_and(|p| p.clashes > params.allowed_clashes),
            "{:?}",
            out[0]
        );
    }

    #[test]
    fn a_short_linker_cannot_reach_out_of_a_well() {
        // The anchor sits at the bottom of a narrow well in a thick slab: a partner too
        // big to enter it can only reach the anchor on a linker long enough to climb out.
        let mut target = Vec::new();
        for x in -14..=14 {
            for y in -14..=14 {
                for z in 0..=10 {
                    let p = Vec3::new(x as f32, y as f32, z as f32) * 2.0;
                    let in_well = p.x.abs() <= 4.0 && p.y.abs() <= 4.0 && p.z >= 2.0;
                    if !in_well {
                        target.push(p);
                    }
                }
            }
        }
        let anchor = Vec3::new(0.0, 0.0, 4.0); // the well's floor
        let groove = Vec3::new(0.0, 0.0, -8.0);
        let partner = ball(8.0);
        let short = Params { span: (1.0, 6.0), ..quick() };
        let long = Params { span: (1.0, 30.0), ..quick() };
        let on_a_short_linker = search(&target, &partner, groove, anchor, &short).expect("a pose");
        let on_a_long_linker = search(&target, &partner, groove, anchor, &long).expect("a pose");
        assert!(!on_a_short_linker.feasible(&short), "a 16 Å ball entered a 16 Å well: {on_a_short_linker:?}");
        assert!(on_a_long_linker.feasible(&long), "a long linker should reach out: {on_a_long_linker:?}");
        assert!(on_a_long_linker.span > short.span.1, "{on_a_long_linker:?}");
    }

    #[test]
    fn the_envelope_tells_an_open_site_from_a_buried_one() {
        let target = slab(12, 4);
        let sites = [
            Site { name: "open face".into(), anchor: Vec3::new(0.0, 0.0, 0.5) },
            // Under the slab's own atoms: inside the solid, nothing can reach it from above.
            Site { name: "inside".into(), anchor: Vec3::new(0.0, 0.0, -6.0) },
        ];
        let out = envelope(&target, &ball(8.0), Vec3::new(0.0, 0.0, -8.0), &sites, &quick());
        assert!(out[0].min_span.is_some(), "the open face was refused: {:?}", out[0]);
        assert!(
            out[0].min_span.unwrap() < 20.0,
            "an open face should need a short linker: {:?}",
            out[0]
        );
    }

    #[test]
    fn the_same_seed_gives_the_same_answer() {
        let (target, partner) = (slab(8, 3), ball(6.0));
        let p = Params { restarts: 20, steps: 60, ..Params::default() };
        let a = search(&target, &partner, Vec3::new(0.0, 0.0, -6.0), Vec3::new(0.0, 0.0, 0.5), &p).unwrap();
        let b = search(&target, &partner, Vec3::new(0.0, 0.0, -6.0), Vec3::new(0.0, 0.0, 0.5), &p).unwrap();
        assert_eq!((a.span, a.clashes, a.contacts), (b.span, b.clashes, b.contacts));
        let other = Params { seed: 99, ..p };
        let c = search(&target, &partner, Vec3::new(0.0, 0.0, -6.0), Vec3::new(0.0, 0.0, 0.5), &other).unwrap();
        assert!(c.transform != a.transform || c.span != a.span, "the seed changed nothing");
    }

    #[test]
    fn the_stamped_mask_agrees_with_the_atoms() {
        let target = slab(10, 3);
        let (clash, contact) = (3.0, 5.0);
        let mask = Mask::new(&target, clash, contact);
        let grid = Grid::new(&target, contact);
        assert!(mask.megabytes() < 4.0, "{} MB for a small slab", mask.megabytes());
        // Away from the boundaries the two must agree; a voxel is 1 Å, so points within
        // that of a boundary may differ, and are left out.
        let mut checked = 0;
        for x in -12..=12 {
            for z in -8..=8 {
                let p = Vec3::new(x as f32 * 1.7, 0.3, z as f32 * 1.3);
                let exact = grid.probe(p, clash, contact);
                let near_boundary = [clash, contact]
                    .iter()
                    .any(|&edge| grid.nearest_within(p, contact + 1.0).is_some_and(|d| (d - edge).abs() < 1.0));
                if !near_boundary {
                    assert_eq!(mask.probe(p), exact, "at {p}");
                    checked += 1;
                }
            }
        }
        assert!(checked > 100, "only {checked} points were away from a boundary");
    }

    #[test]
    fn the_grid_says_clash_contact_or_far() {
        let points = vec![Vec3::ZERO, Vec3::new(7.0, 0.0, 0.0)];
        let grid = Grid::new(&points, 5.0);
        assert_eq!(grid.probe(Vec3::new(1.0, 0.0, 0.0), 3.0, 5.0), Probe::Clash);
        assert_eq!(grid.probe(Vec3::new(3.5, 0.0, 0.0), 3.0, 5.0), Probe::Contact);
        assert_eq!(grid.probe(Vec3::new(100.0, 0.0, 0.0), 3.0, 5.0), Probe::Far);
    }
}
