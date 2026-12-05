//! The bonding graph: which atoms are joined, which bonds lie in a ring, which
//! bonds can be turned, and what moves when one is.
//!
//! This is what editing a ligand by hand needs. Everything here is pure: it
//! reads a [`Structure`]'s `bonds` and works on a slice of positions, so a
//! caller can rotate a snapshot without touching the structure until the user
//! commits.
//!
//! Bond orders matter to several of these rules, and a ligand read from a PDB
//! file has none (`perceive_bonds` infers bonds from distance alone and calls
//! every one single). Such a ligand reports more rotatable bonds than it really
//! has, because an aromatic ring read from a PDB looks like six single bonds
//! in a ring — the ring test still excludes them, but a conjugated amide will
//! not be recognised. Molecules from SDF, which the builder works with, carry
//! real orders.

use crate::Structure;
use glam::{Mat3, Vec3};

/// Atoms this close to each other through bonds are left out of the internal
/// clash check: their distance is fixed by the bonds themselves, and the 1-4
/// pair is exactly what a torsion is allowed to change.
const BONDED_REACH: usize = 3;

/// A pair closer than this fraction of the sum of their van der Waals radii is
/// a clash. The same rule `geometry::contacts` uses between molecules.
const CLASH_FRACTION: f32 = 0.75;

/// How close a hydrogen may come to an N, O, F or S before it counts as a
/// clash rather than a hydrogen bond.
///
/// Van der Waals radii are the wrong measure for this pair: a hydrogen bond
/// holds its hydrogen about 1.9 Å from the acceptor, well inside 0.75 of the
/// radius sum (1.96 Å for H···O). Judging it by radii alone reports every
/// hydrogen bond in a molecule as a collision — the deposited geometry of
/// indinavir has three.
const HBOND_APPROACH: f32 = 1.5;

/// Atom indices bonded to each atom.
pub fn adjacency(structure: &Structure) -> Vec<Vec<u32>> {
    let n = structure.atoms.len();
    let mut adj = vec![Vec::new(); n];
    for bond in &structure.bonds {
        let (a, b) = (bond.a as usize, bond.b as usize);
        if a >= n || b >= n || a == b {
            continue;
        }
        adj[a].push(bond.b);
        adj[b].push(bond.a);
    }
    adj
}

/// Which bonds lie in a ring, index-aligned with `structure.bonds`.
///
/// A bond is in a ring exactly when it is not a bridge: when removing it would
/// leave its two atoms still connected by some other path. Found with Tarjan's
/// bridge search in one pass, iteratively so that a large structure cannot
/// overflow the stack.
pub fn ring_bonds(structure: &Structure) -> Vec<bool> {
    let n = structure.atoms.len();
    let m = structure.bonds.len();
    let mut in_ring = vec![false; m];
    if n == 0 || m == 0 {
        return in_ring;
    }
    // Adjacency carrying the bond index, so parallel bonds are told apart.
    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    let mut usable = vec![false; m];
    for (e, bond) in structure.bonds.iter().enumerate() {
        let (a, b) = (bond.a as usize, bond.b as usize);
        if a >= n || b >= n || a == b {
            continue;
        }
        usable[e] = true;
        adj[a].push((b, e));
        adj[b].push((a, e));
    }

    let mut discovered = vec![usize::MAX; n];
    let mut low = vec![usize::MAX; n];
    let mut bridge = vec![false; m];
    let mut time = 0usize;

    for start in 0..n {
        if discovered[start] != usize::MAX {
            continue;
        }
        discovered[start] = time;
        low[start] = time;
        time += 1;
        // (atom, the bond we arrived by, how far through its neighbours we are)
        let mut stack = vec![(start, usize::MAX, 0usize)];
        while let Some(&(v, arrived_by, next)) = stack.last() {
            if next < adj[v].len() {
                stack.last_mut().expect("just read").2 += 1;
                let (w, e) = adj[v][next];
                if e == arrived_by {
                    continue; // the way we came
                }
                if discovered[w] == usize::MAX {
                    discovered[w] = time;
                    low[w] = time;
                    time += 1;
                    stack.push((w, e, 0));
                } else {
                    low[v] = low[v].min(discovered[w]);
                }
                continue;
            }
            stack.pop();
            if let Some(&(parent, _, _)) = stack.last() {
                low[parent] = low[parent].min(low[v]);
                // Nothing below v reaches above its parent: the bond is a bridge.
                if low[v] > discovered[parent] {
                    bridge[arrived_by] = true;
                }
            }
        }
    }

    for e in 0..m {
        in_ring[e] = usable[e] && !bridge[e];
    }
    in_ring
}

/// A bond that can be turned, and what turning it moves.
#[derive(Clone, Debug, PartialEq)]
pub struct Rotatable {
    /// Index into `structure.bonds`.
    pub bond: usize,
    /// The atom that stays put, and the one the moving side hangs from.
    pub fixed: u32,
    pub moving: u32,
    /// Every atom that swings, `moving` included (it lies on the axis, so it
    /// stays where it is).
    pub side: Vec<u32>,
    /// Four atoms whose dihedral is the angle shown to the user:
    /// `[neighbour of fixed, fixed, moving, neighbour of moving]`.
    pub reference: [u32; 4],
}

impl Rotatable {
    /// The angle of this torsion in `positions`, degrees.
    pub fn angle(&self, positions: &[Vec3]) -> f32 {
        let [a, b, c, d] = self.reference.map(|i| positions[i as usize]);
        crate::geometry::dihedral(a, b, c, d)
    }
}

/// The atoms on `moving`'s side of the `fixed`–`moving` bond, or `None` when
/// the two are also joined another way round — a ring, which cannot be turned
/// without tearing it.
pub fn moving_side(structure: &Structure, fixed: u32, moving: u32) -> Option<Vec<u32>> {
    side_with(&adjacency(structure), structure.atoms.len(), fixed, moving)
}

fn side_with(adj: &[Vec<u32>], n: usize, fixed: u32, moving: u32) -> Option<Vec<u32>> {
    if fixed as usize >= n || moving as usize >= n || fixed == moving {
        return None;
    }
    let mut seen = vec![false; n];
    seen[moving as usize] = true;
    let mut queue = vec![moving];
    let mut side = vec![moving];
    while let Some(v) = queue.pop() {
        for &w in &adj[v as usize] {
            if w == fixed {
                // Reaching the fixed atom from anywhere but across the bond
                // itself means the two sides are joined in a ring.
                if v == moving {
                    continue;
                }
                return None;
            }
            if !seen[w as usize] {
                seen[w as usize] = true;
                side.push(w);
                queue.push(w);
            }
        }
    }
    side.sort_unstable();
    Some(side)
}

/// Heavy (non-hydrogen) neighbours of an atom.
fn heavy_neighbours(structure: &Structure, adj: &[Vec<u32>], atom: u32) -> Vec<u32> {
    adj[atom as usize]
        .iter()
        .copied()
        .filter(|&w| structure.atoms[w as usize].element != crate::Element::H)
        .collect()
}

/// Is this a C–N bond of an amide? Those are flat and effectively rigid, so
/// offering them as a handle would mislead. Needs real bond orders.
fn is_amide(structure: &Structure, adj: &[Vec<u32>], a: u32, b: u32) -> bool {
    use crate::Element;
    let carbonyl = |carbon: u32, nitrogen: u32| {
        structure.atoms[carbon as usize].element == Element::C
            && structure.atoms[nitrogen as usize].element == Element::N
            && adj[carbon as usize].iter().any(|&w| {
                matches!(structure.atoms[w as usize].element, Element::O | Element::S)
                    && structure
                        .bonds
                        .iter()
                        .any(|bond| bond.order == 2 && ((bond.a == carbon && bond.b == w) || (bond.b == carbon && bond.a == w)))
            })
    };
    carbonyl(a, b) || carbonyl(b, a)
}

/// Every bond the user can turn.
///
/// A bond qualifies when it is single, not in a ring, and has a real branch on
/// each side — both atoms need a second heavy neighbour, so a terminal methyl
/// or hydroxyl is left out: turning one only spins its own hydrogens and would
/// clutter the list. Amide C–N bonds are left out as effectively rigid.
pub fn rotatable_bonds(structure: &Structure) -> Vec<Rotatable> {
    let adj = adjacency(structure);
    let rings = ring_bonds(structure);
    let n = structure.atoms.len();
    let mut out = Vec::new();
    for (e, bond) in structure.bonds.iter().enumerate() {
        if bond.order != 1 || rings[e] || bond.a == bond.b {
            continue;
        }
        let (a, b) = (bond.a, bond.b);
        if a as usize >= n || b as usize >= n {
            continue;
        }
        let (heavy_a, heavy_b) = (heavy_neighbours(structure, &adj, a), heavy_neighbours(structure, &adj, b));
        // Each end needs a heavy neighbour besides the other end.
        if heavy_a.iter().all(|&w| w == b) || heavy_b.iter().all(|&w| w == a) {
            continue;
        }
        if is_amide(structure, &adj, a, b) {
            continue;
        }
        let Some(side) = side_with(&adj, n, a, b) else {
            continue;
        };
        // Reference atoms for the angle readout, heavy where possible.
        let pick = |heavy: &[u32], all: &[u32], other: u32| -> Option<u32> {
            heavy.iter().copied().find(|&w| w != other).or_else(|| all.iter().copied().find(|&w| w != other))
        };
        let (Some(before), Some(after)) = (pick(&heavy_a, &adj[a as usize], b), pick(&heavy_b, &adj[b as usize], a)) else {
            continue;
        };
        out.push(Rotatable { bond: e, fixed: a, moving: b, side, reference: [before, a, b, after] });
    }
    out
}

/// Every hydrogen with the heavy atom it hangs from: the places a fragment
/// can be attached.
///
/// A hydrogen with no heavy neighbour, or more than one, is left out: the
/// first is a stray atom and the second is not a hydrogen in any useful sense.
pub fn hydrogens(structure: &Structure) -> Vec<(u32, u32)> {
    let adj = adjacency(structure);
    structure
        .atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| a.element == crate::Element::H)
        .filter_map(|(i, _)| {
            let heavy = heavy_neighbours(structure, &adj, i as u32);
            (heavy.len() == 1).then(|| (i as u32, heavy[0]))
        })
        .collect()
}

/// Turn `side` about the `fixed`→`moving` axis by `radians`.
///
/// Works on positions rather than a structure so the caller can rotate a copy
/// of the coordinates taken when the drag began: recomputing from that
/// snapshot each time avoids the drift of accumulating small rotations.
pub fn rotate_about_bond(positions: &mut [Vec3], fixed: u32, moving: u32, side: &[u32], radians: f32) {
    let (Some(&origin), Some(&tip)) = (positions.get(fixed as usize), positions.get(moving as usize)) else {
        return;
    };
    let axis = (tip - origin).normalize_or_zero();
    if axis == Vec3::ZERO {
        return;
    }
    // A turn of nothing leaves the coordinates untouched rather than putting
    // them through a rotation that would shift them by a rounding error. A
    // drag starts at zero, so this is the common case, and it means beginning
    // a twist and abandoning it cannot move the molecule at all.
    if radians == 0.0 {
        return;
    }
    let turn = Mat3::from_axis_angle(axis, radians);
    for &i in side {
        if let Some(p) = positions.get_mut(i as usize) {
            *p = origin + turn * (*p - origin);
        }
    }
}

/// Atom pairs within three bonds of each other, which the clash check ignores.
fn close_through_bonds(adj: &[Vec<u32>], n: usize) -> Vec<Vec<bool>> {
    let mut near = vec![vec![false; n]; n];
    for start in 0..n {
        let mut depth = vec![usize::MAX; n];
        depth[start] = 0;
        let mut queue = std::collections::VecDeque::from([start as u32]);
        while let Some(v) = queue.pop_front() {
            let d = depth[v as usize];
            if d == BONDED_REACH {
                continue;
            }
            for &w in &adj[v as usize] {
                if depth[w as usize] == usize::MAX {
                    depth[w as usize] = d + 1;
                    near[start][w as usize] = true;
                    queue.push_back(w);
                }
            }
        }
    }
    near
}

/// How close two atoms may come before it counts as a clash: a fraction of
/// their van der Waals sum, except for a hydrogen meeting an N, O, F or S,
/// which is allowed to hydrogen-bond. See [`HBOND_APPROACH`].
fn closest_allowed(a: crate::Element, b: crate::Element) -> f32 {
    use crate::Element;
    let acceptor = |e: Element| matches!(e, Element::N | Element::O | Element::S) || e == Element::from_symbol("F");
    let hydrogen_bond = (a == Element::H && acceptor(b)) || (b == Element::H && acceptor(a));
    if hydrogen_bond {
        return HBOND_APPROACH;
    }
    CLASH_FRACTION * (a.vdw_radius() + b.vdw_radius())
}

/// Where a molecule runs into itself: pairs closer than
/// [`CLASH_FRACTION`] of their van der Waals sum, closest first.
///
/// Pairs within three bonds are ignored. Their separation is set by the bonds,
/// and the 1-4 pair is the one a torsion is meant to change — flagging every
/// eclipsed rotamer would drown the real finding, which is a group folded back
/// onto a distant part of the same molecule.
///
/// Quadratic in the number of atoms: meant for a ligand, not a protein.
pub fn internal_clashes(structure: &Structure, positions: &[Vec3]) -> Vec<(u32, u32, f32)> {
    let n = structure.atoms.len().min(positions.len());
    if n == 0 {
        return Vec::new();
    }
    let adj = adjacency(structure);
    let near = close_through_bonds(&adj, n);
    let mut out = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            if near[i][j] {
                continue;
            }
            let limit = closest_allowed(structure.atoms[i].element, structure.atoms[j].element);
            let d = positions[i].distance(positions[j]);
            if d < limit {
                out.push((i as u32, j as u32, d));
            }
        }
    }
    out.sort_by(|a, b| a.2.total_cmp(&b.2));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Structure;

    /// Indinavir with explicit hydrogens: 92 atoms, 96 bonds, five rings.
    fn mk1() -> Structure {
        let text = include_str!("../../../assets/MK1_ideal.sdf");
        crate::sdf::parse(text).expect("the bundled MK1 fixture parses")
    }

    fn positions(s: &Structure) -> Vec<Vec3> {
        s.atoms.iter().map(|a| a.position).collect()
    }

    #[test]
    fn rings_are_the_bonds_that_are_not_bridges() {
        let s = mk1();
        assert_eq!((s.atoms.len(), s.bonds.len()), (92, 96));
        let rings = ring_bonds(&s);
        // A connected graph has (bonds - atoms + 1) independent cycles. Every
        // ring bond of indinavir's five rings is found, and nothing else.
        let cycles = s.bonds.len() - s.atoms.len() + 1;
        assert_eq!(cycles, 5);
        let in_ring = rings.iter().filter(|r| **r).count();
        // Indinavir's rings are a pyridine (6), a phenyl (6), an indane whose
        // benzene (6) and cyclopentane (5) share one bond, and a piperazinone
        // (6): 6 + 6 + 6 + 5 + 6 - 1 = 28 distinct bonds.
        assert_eq!(in_ring, 28);
        // A ring bond cannot be rotatable.
        let rotatable = rotatable_bonds(&s);
        for r in &rotatable {
            assert!(!rings[r.bond], "bond {} is in a ring", r.bond);
        }
        // PubChem gives indinavir 12 rotatable bonds, by the same rule this
        // module uses: single, acyclic, not terminal, amides excluded.
        assert_eq!(rotatable.len(), 12);
    }

    #[test]
    fn a_ring_bond_has_no_moving_side() {
        let s = mk1();
        let rings = ring_bonds(&s);
        let e = rings.iter().position(|r| *r).expect("a ring bond");
        let bond = s.bonds[e];
        assert_eq!(moving_side(&s, bond.a, bond.b), None);
        assert_eq!(moving_side(&s, bond.b, bond.a), None);
    }

    #[test]
    fn the_two_sides_of_a_rotatable_bond_partition_the_molecule() {
        let s = mk1();
        let n = s.atoms.len();
        for r in rotatable_bonds(&s) {
            let other = moving_side(&s, r.moving, r.fixed).expect("not a ring");
            assert_eq!(r.side.len() + other.len(), n, "bond {} splits the molecule in two", r.bond);
            for a in &r.side {
                assert!(!other.contains(a), "atom {a} is on both sides");
            }
            assert!(r.side.contains(&r.moving) && other.contains(&r.fixed));
        }
    }

    #[test]
    fn terminal_groups_and_rigid_bonds_are_not_offered() {
        let s = mk1();
        let adj = adjacency(&s);
        for r in rotatable_bonds(&s) {
            assert_eq!(s.bonds[r.bond].order, 1);
            for end in [r.fixed, r.moving] {
                let heavy = heavy_neighbours(&s, &adj, end);
                assert!(heavy.len() >= 2, "atom {end} is terminal, turning it spins only hydrogens");
            }
            assert!(!is_amide(&s, &adj, r.fixed, r.moving), "amide bonds are rigid");
        }
        // Indinavir has two amide C-N bonds; they are excluded.
        let amides = s
            .bonds
            .iter()
            .filter(|b| is_amide(&s, &adj, b.a, b.b))
            .count();
        assert!(amides >= 2, "the fixture should have amide bonds to exclude, found {amides}");
    }

    #[test]
    fn turning_a_bond_moves_one_side_only_and_is_reversible() {
        let s = mk1();
        let start = positions(&s);
        let r = rotatable_bonds(&s).into_iter().next().expect("a rotatable bond");
        let other = moving_side(&s, r.moving, r.fixed).unwrap();

        let mut p = start.clone();
        rotate_about_bond(&mut p, r.fixed, r.moving, &r.side, 1.0);
        for a in &other {
            assert_eq!(p[*a as usize], start[*a as usize], "the fixed side stayed put");
        }
        assert!(
            r.side.iter().any(|a| p[*a as usize].distance(start[*a as usize]) > 0.1),
            "something on the moving side actually moved"
        );
        // Bond lengths across the molecule are unchanged by a rigid turn.
        for bond in &s.bonds {
            let before = start[bond.a as usize].distance(start[bond.b as usize]);
            let after = p[bond.a as usize].distance(p[bond.b as usize]);
            assert!((before - after).abs() < 1e-3, "bond {}-{} changed length", bond.a, bond.b);
        }

        // A full turn comes back to where it started.
        let mut full = start.clone();
        rotate_about_bond(&mut full, r.fixed, r.moving, &r.side, std::f32::consts::TAU);
        for (i, (a, b)) in full.iter().zip(&start).enumerate() {
            assert!(a.distance(*b) < 1e-3, "atom {i} did not return");
        }
    }

    /// The angle is in degrees, not radians. Callers add a turn to it, so a
    /// unit mix-up here shows on screen as a torsion of several thousand
    /// degrees rather than as anything obviously wrong in a test.
    #[test]
    fn the_angle_is_in_degrees() {
        let s = mk1();
        for bond in rotatable_bonds(&s) {
            let positions: Vec<Vec3> = s.atoms.iter().map(|a| a.position).collect();
            let angle = bond.angle(&positions);
            assert!(
                (-180.0..=180.0).contains(&angle),
                "{}-{} gave {angle}, which is not a dihedral in degrees",
                s.atoms[bond.fixed as usize].name,
                s.atoms[bond.moving as usize].name
            );
        }
    }

    #[test]
    fn the_angle_follows_the_turn() {
        let s = mk1();
        let start = positions(&s);
        let r = rotatable_bonds(&s).into_iter().next().unwrap();
        let before = r.angle(&start);
        let mut p = start.clone();
        rotate_about_bond(&mut p, r.fixed, r.moving, &r.side, 40f32.to_radians());
        let moved = (r.angle(&p) - before).rem_euclid(360.0);
        assert!((moved - 40.0).abs() < 0.5, "the readout moved by {moved}°, not 40°");
    }

    #[test]
    fn folding_a_torsion_makes_the_molecule_hit_itself() {
        let s = mk1();
        let start = positions(&s);
        assert!(internal_clashes(&s, &start).is_empty(), "the deposited geometry is clash-free");
        // Turning every rotatable bond halfway round folds it onto itself.
        let mut p = start.clone();
        for r in rotatable_bonds(&s) {
            rotate_about_bond(&mut p, r.fixed, r.moving, &r.side, std::f32::consts::PI);
        }
        assert!(!internal_clashes(&s, &p).is_empty(), "a folded molecule clashes with itself");
    }

    #[test]
    fn an_empty_or_broken_structure_is_handled() {
        let empty = Structure::default();
        assert!(ring_bonds(&empty).is_empty());
        assert!(rotatable_bonds(&empty).is_empty());
        assert!(internal_clashes(&empty, &[]).is_empty());
        assert_eq!(moving_side(&empty, 0, 1), None);
        // Rotating with indices that do not exist does nothing rather than panicking.
        let mut p = vec![Vec3::ZERO; 2];
        rotate_about_bond(&mut p, 0, 9, &[1], 1.0);
        assert_eq!(p, vec![Vec3::ZERO; 2]);
    }
}


