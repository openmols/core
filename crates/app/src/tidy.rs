//! Tidying the scene: where each object goes when the objects should sit side
//! by side instead of wherever their files happen to put them.
//!
//! This is a way of seeing a scene, not a statement about it. Anything that places an
//! object because of evidence belongs elsewhere; objects laid out here are marked
//! [`crate::placement::Source::Tidied`], which says exactly that.
//!
//! Every structure arrives in its own coordinates. Two crystal structures both
//! near the origin interpenetrate; an MD system written in a box sits hundreds
//! of ångström away from them. Neither is a statement about the science, so the
//! scene can be laid out without losing anything: this module says where.

use glam::Vec3;

/// One object to place: the world bounding sphere of it and whatever is
/// attached to it, which travels with it.
#[derive(Clone, Copy, Debug)]
pub struct Item {
    pub center: Vec3,
    pub radius: f32,
}

/// Clear space left between neighbouring cells, ångström. Wide enough to read
/// as a gap at a glance, narrow enough that a row of structures still fits in
/// one view.
const GAP: f32 = 10.0;

/// Where each item's centre should go: a grid in the world XY plane, in the
/// order given, centred on where the items already are.
///
/// Cells are square and sized by the largest item, so no two objects can touch
/// whatever their shape — a bounding sphere is a generous bound, and the point
/// of arranging is that nothing overlaps. Fewer than two items are left alone:
/// a single structure is already where its file puts it, which is the only
/// placement that means anything.
pub fn grid(items: &[Item]) -> Vec<Vec3> {
    if items.len() < 2 {
        return items.iter().map(|i| i.center).collect();
    }
    let cell = 2.0 * items.iter().fold(0.0f32, |m, i| m.max(i.radius)) + GAP;
    let columns = (items.len() as f32).sqrt().ceil().max(1.0) as usize;
    let rows = items.len().div_ceil(columns);
    let middle = items.iter().fold(Vec3::ZERO, |s, i| s + i.center) / items.len() as f32;
    let corner = Vec3::new(
        middle.x - (columns - 1) as f32 * cell * 0.5,
        middle.y + (rows - 1) as f32 * cell * 0.5,
        middle.z,
    );
    (0..items.len())
        .map(|i| corner + Vec3::new((i % columns) as f32 * cell, -((i / columns) as f32) * cell, 0.0))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(center: [f32; 3], radius: f32) -> Item {
        Item { center: Vec3::from(center), radius }
    }

    /// No two objects may end up overlapping, which is the whole point.
    fn assert_clear(items: &[Item], places: &[Vec3]) {
        for a in 0..items.len() {
            for b in a + 1..items.len() {
                let apart = places[a].distance(places[b]);
                let touching = items[a].radius + items[b].radius;
                assert!(apart > touching, "{a} and {b} overlap: {apart:.1} apart, {touching:.1} needed");
            }
        }
    }

    #[test]
    fn one_object_is_left_where_it_is() {
        let items = [item([13.0, -4.0, 2.0], 20.0)];
        assert_eq!(grid(&items), vec![Vec3::new(13.0, -4.0, 2.0)]);
    }

    #[test]
    fn two_piled_structures_are_separated() {
        // Both at the origin, as two crystal structures of the same protein are.
        let items = [item([0.0; 3], 18.0), item([0.0; 3], 25.0)];
        let places = grid(&items);
        assert_clear(&items, &places);
        assert!((places[0].y - places[1].y).abs() < 1e-4, "a pair sits in one row: {places:?}");
    }

    #[test]
    fn a_distant_object_is_brought_in() {
        // An MD system written in a box, 200 Å from a structure at the origin.
        let items = [item([0.0; 3], 30.0), item([200.0, 180.0, 0.0], 40.0)];
        let places = grid(&items);
        assert_clear(&items, &places);
        assert!(places[1].distance(places[0]) < 120.0, "still far apart: {places:?}");
    }

    #[test]
    fn many_objects_make_a_block_around_where_they_were() {
        let items: Vec<Item> = (0..7).map(|i| item([i as f32 * 3.0, 0.0, 50.0], 10.0 + i as f32)).collect();
        let places = grid(&items);
        assert_clear(&items, &places);
        // 7 objects: 3 columns, 3 rows, so 3 distinct x and 3 distinct y.
        let mut xs: Vec<i32> = places.iter().map(|p| p.x.round() as i32).collect();
        let mut ys: Vec<i32> = places.iter().map(|p| p.y.round() as i32).collect();
        xs.sort_unstable();
        xs.dedup();
        ys.sort_unstable();
        ys.dedup();
        assert_eq!((xs.len(), ys.len()), (3, 3), "{places:?}");
        // The block stays where the scene was, so the camera still looks at it.
        let was = items.iter().fold(Vec3::ZERO, |s, i| s + i.center) / items.len() as f32;
        let now = places.iter().fold(Vec3::ZERO, |s, &p| s + p) / places.len() as f32;
        assert!(now.distance(was) < 2.0 * (10.0 + 6.0) + GAP, "the block moved off: {was} to {now}");
        assert!(places.iter().all(|p| (p.z - 50.0).abs() < 1e-4), "the plane changed: {places:?}");
    }

    #[test]
    fn the_order_given_is_the_order_shown() {
        let items: Vec<Item> = (0..4).map(|_| item([0.0; 3], 5.0)).collect();
        let places = grid(&items);
        assert!(places[0].x < places[1].x, "first two read left to right: {places:?}");
        assert!(places[2].y < places[0].y, "the third is on the next row down: {places:?}");
    }
}
