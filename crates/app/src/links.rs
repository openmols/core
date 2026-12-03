//! Attached objects: cavities, docking poses and split-off ligands follow the
//! protein they came from.
//!
//! Every object keeps a world transform. A [`Link`] adds who it follows and
//! where it belongs relative to that leader, so moving the leader carries its
//! followers, and a follower that was moved on its own can be put back.

use glam::Mat4;
use serde::{Deserialize, Serialize};

/// Tolerance on matrix elements for "still where it belongs". Rotations
/// composed many times drift by far less than this.
const SAME: f32 = 2e-3;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Link {
    /// Name of the object followed.
    pub leader: String,
    /// The follower's home is `leader.transform * home`.
    pub home: Mat4,
}

/// Anything in the scene that can lead or follow.
pub trait Placed {
    fn name(&self) -> &str;
    fn transform(&self) -> Mat4;
    fn link(&self) -> Option<&Link>;
    fn set_link(&mut self, link: Option<Link>);
}

fn position<T: Placed>(items: &[T], name: &str) -> Option<usize> {
    items.iter().position(|i| i.name() == name)
}

/// Index of the object `index` follows, if it is in the scene.
pub fn leader_of<T: Placed>(items: &[T], index: usize) -> Option<usize> {
    let link = items.get(index)?.link()?;
    position(items, &link.leader).filter(|&l| l != index)
}

/// Does `index` follow `ancestor`, directly or through others?
pub fn follows<T: Placed>(items: &[T], index: usize, ancestor: usize) -> bool {
    let mut at = index;
    // Bounded, so a damaged saved view with a cycle cannot hang the app.
    for _ in 0..items.len() {
        match leader_of(items, at) {
            Some(l) if l == ancestor => return true,
            Some(l) => at = l,
            None => return false,
        }
    }
    false
}

/// Everything that moves when `index` moves, not counting itself.
pub fn followers<T: Placed>(items: &[T], index: usize) -> Vec<usize> {
    (0..items.len()).filter(|&i| i != index && follows(items, i, index)).collect()
}

/// New transforms for `index` and everything following it, when `index` goes
/// to `to`. Followers keep their placement relative to it.
pub fn moved<T: Placed>(items: &[T], index: usize, to: Mat4) -> Vec<(usize, Mat4)> {
    let Some(item) = items.get(index) else { return Vec::new() };
    let delta = to * item.transform().inverse();
    let mut out = vec![(index, to)];
    out.extend(followers(items, index).into_iter().map(|i| (i, delta * items[i].transform())));
    out
}

/// Where `index` belongs: beside its leader, or its file coordinates.
pub fn home<T: Placed>(items: &[T], index: usize) -> Mat4 {
    match (leader_of(items, index), items.get(index).and_then(Placed::link)) {
        (Some(leader), Some(link)) => items[leader].transform() * link.home,
        _ => Mat4::IDENTITY,
    }
}

/// Has `index` been moved away from where it belongs?
pub fn is_offset<T: Placed>(items: &[T], index: usize) -> bool {
    items.get(index).is_some_and(|i| !i.transform().abs_diff_eq(home(items, index), SAME))
}

/// Detach everything that follows `leader` directly, because it is leaving
/// the scene. Returns what [`reattach`] needs.
pub fn release<T: Placed>(items: &mut [T], leader: &str) -> Vec<(String, Link)> {
    let mut released = Vec::new();
    for item in items.iter_mut() {
        if let Some(link) = item.link().filter(|l| l.leader == leader).cloned() {
            released.push((item.name().to_string(), link));
            item.set_link(None);
        }
    }
    released
}

/// Undo [`release`]; the leader may have come back under another name.
pub fn reattach<T: Placed>(items: &mut [T], leader: &str, released: &[(String, Link)]) {
    for (follower, link) in released {
        if let Some(item) = items.iter_mut().find(|i| i.name() == follower) {
            item.set_link(Some(Link { leader: leader.to_string(), home: link.home }));
        }
    }
}

/// The link that attaches `child` to `leader` with `child` staying where it
/// is now: that becomes its home.
pub fn link_in_place<T: Placed>(items: &[T], child: usize, leader: usize) -> Result<Link, &'static str> {
    if child >= items.len() || leader >= items.len() {
        return Err("no such object");
    }
    if child == leader {
        return Err("an object cannot follow itself");
    }
    if follows(items, leader, child) {
        return Err("that would make the two follow each other");
    }
    Ok(Link {
        leader: items[leader].name().to_string(),
        home: items[leader].transform().inverse() * items[child].transform(),
    })
}

/// Rewrite homes for `index` having its transform `old` written into its
/// coordinates (its transform becomes identity). Nothing moves on screen and
/// no home changes in world space.
pub fn rebase<T: Placed>(items: &mut [T], index: usize, old: Mat4) {
    let Some(name) = items.get(index).map(|i| i.name().to_string()) else { return };
    for i in 0..items.len() {
        let Some(mut link) = items[i].link().cloned() else { continue };
        if i == index {
            link.home *= old.inverse();
        } else if link.leader == name {
            link.home = old * link.home;
        } else {
            continue;
        }
        items[i].set_link(Some(link));
    }
}

/// Where the structure a job produced belongs.
#[derive(Debug, PartialEq)]
pub struct Origin {
    pub job: i64,
    /// Name the receptor had in the scene, and its project structure.
    pub receptor: String,
    pub receptor_structure: Option<i64>,
    /// `Link::home` relative to the receptor.
    pub home: Mat4,
    /// The job did not record where the receptor was, so "unmoved" is assumed.
    pub assumed: bool,
}

/// The job that wrote a project structure, from its `source` (`kvfinder:job3`).
pub fn result_job(source: &str) -> Option<i64> {
    let (tool, job) = source.split_once(":job")?;
    matches!(tool, "kvfinder" | "autodock" | "frodock" | "rosetta").then(|| job.parse().ok())?
}

/// Cavities are computed in the receptor's own coordinates. Docking sends
/// both bodies where they sit in the scene, so its poses are in the world as
/// it was then: undoing the receptor's transform of that moment puts them
/// back in the receptor's coordinates.
pub fn origin(job: i64, tool: &str, params: &serde_json::Value) -> Option<Origin> {
    let text = |key: &str| params[key].as_str().map(str::to_string);
    if tool == "pykvfinder" {
        return Some(Origin {
            job,
            receptor: text("entity")?,
            receptor_structure: params["structure_id"].as_i64(),
            home: Mat4::IDENTITY,
            assumed: false,
        });
    }
    if !matches!(tool, "autodock" | "frodock" | "rosetta") {
        return None;
    }
    let then = serde_json::from_value::<Mat4>(params["receptor_transform"].clone()).ok();
    Some(Origin {
        job,
        receptor: text("receptor")?,
        receptor_structure: params["receptor_structure_id"].as_i64(),
        home: then.map_or(Mat4::IDENTITY, |t| t.inverse()),
        assumed: then.is_none(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Quat, Vec3};

    struct Item {
        name: &'static str,
        transform: Mat4,
        link: Option<Link>,
    }

    impl Placed for Item {
        fn name(&self) -> &str {
            self.name
        }
        fn transform(&self) -> Mat4 {
            self.transform
        }
        fn link(&self) -> Option<&Link> {
            self.link.as_ref()
        }
        fn set_link(&mut self, link: Option<Link>) {
            self.link = link;
        }
    }

    fn item(name: &'static str, leader: Option<&str>) -> Item {
        let link = leader.map(|l| Link { leader: l.into(), home: Mat4::IDENTITY });
        Item { name, transform: Mat4::IDENTITY, link }
    }

    fn shifted(x: f32) -> Mat4 {
        Mat4::from_translation(Vec3::new(x, 0.0, 0.0))
    }

    fn turn() -> Mat4 {
        Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0)) * Mat4::from_quat(Quat::from_rotation_z(1.1))
    }

    fn apply(items: &mut [Item], changes: Vec<(usize, Mat4)>) {
        for (i, t) in changes {
            items[i].transform = t;
        }
    }

    /// protein ← ligand ← pose, plus an unrelated object.
    fn scene() -> Vec<Item> {
        vec![item("protein", None), item("ligand", Some("protein")), item("pose", Some("ligand")), item("other", None)]
    }

    #[test]
    fn followers_move_with_their_leader() {
        let mut s = scene();
        assert_eq!(followers(&s, 0), vec![1, 2]);
        let changes = moved(&s, 0, turn());
        apply(&mut s, changes);
        for i in 0..3 {
            assert!(s[i].transform.abs_diff_eq(turn(), 1e-5), "{i}");
            assert!(!is_offset(&s, i) || i == 0, "{i}");
        }
        assert_eq!(s[3].transform, Mat4::IDENTITY);
    }

    #[test]
    fn a_follower_moved_alone_is_offset_and_has_a_way_home() {
        let mut s = scene();
        let changes = moved(&s, 0, turn());
        apply(&mut s, changes);
        let changes = moved(&s, 1, shifted(10.0) * s[1].transform);
        apply(&mut s, changes);
        assert!(is_offset(&s, 1));
        // The leader stayed; what follows the ligand came with it.
        assert!(s[0].transform.abs_diff_eq(turn(), 1e-5));
        assert!(!is_offset(&s, 2));
        let back = moved(&s, 1, home(&s, 1));
        apply(&mut s, back);
        assert!(!is_offset(&s, 1));
        assert!(s[2].transform.abs_diff_eq(turn(), 1e-5));
    }

    #[test]
    fn an_offset_survives_the_leader_moving() {
        let mut s = scene();
        s[1].transform = shifted(5.0);
        let changes = moved(&s, 0, turn());
        apply(&mut s, changes);
        assert!(s[1].transform.abs_diff_eq(turn() * shifted(5.0), 1e-5));
        assert!(is_offset(&s, 1));
    }

    #[test]
    fn baking_a_leader_or_a_follower_moves_no_home() {
        for baked in [0usize, 1] {
            let mut s = scene();
            let changes = moved(&s, 0, turn());
            apply(&mut s, changes);
            let changes = moved(&s, 1, shifted(4.0) * s[1].transform);
            apply(&mut s, changes);
            // Where a point of each object's file coordinates belongs, in the world.
            let p = Vec3::new(0.5, -1.0, 2.0);
            let old = s[baked].transform;
            let world_home = |s: &[Item], i: usize, local: Vec3| home(s, i).transform_point3(local);
            let local = |i: usize| if i == baked { old.transform_point3(p) } else { p };
            let before: Vec<Vec3> = (1..3).map(|i| world_home(&s, i, p)).collect();
            rebase(&mut s, baked, old);
            s[baked].transform = Mat4::IDENTITY;
            for (k, i) in (1..3).enumerate() {
                assert!(world_home(&s, i, local(i)).abs_diff_eq(before[k], 1e-4), "baked {baked}, object {i}");
            }
        }
    }

    #[test]
    fn cycles_are_refused_and_never_hang() {
        let s = scene();
        assert!(link_in_place(&s, 0, 2).is_err());
        assert!(link_in_place(&s, 0, 0).is_err());
        assert!(link_in_place(&s, 3, 2).is_ok());
        let looped = vec![item("a", Some("b")), item("b", Some("a")), item("c", None)];
        assert!(!follows(&looped, 0, 2));
        assert_eq!(followers(&looped, 2), Vec::<usize>::new());
    }

    #[test]
    fn removing_a_leader_and_undoing_restores_the_links() {
        let mut s = scene();
        let protein = s.remove(0);
        let released = release(&mut s, protein.name);
        assert_eq!(released.len(), 1, "only the direct follower");
        assert!(s[0].link.is_none() && s[1].link.is_some());
        s.insert(0, protein);
        reattach(&mut s, "protein", &released);
        assert_eq!(followers(&s, 0), vec![1, 2]);
    }

    #[test]
    fn attaching_keeps_the_object_where_it_is() {
        let mut s = scene();
        s[3].transform = shifted(7.0);
        s[0].transform = turn();
        let link = link_in_place(&s, 3, 0).unwrap();
        s[3].link = Some(link);
        assert!(!is_offset(&s, 3));
        assert!(home(&s, 3).abs_diff_eq(shifted(7.0), 1e-5));
    }

    #[test]
    fn docking_poses_land_on_a_receptor_that_moved_during_the_run() {
        let at_export = turn();
        let params = serde_json::json!({ "receptor": "protein", "receptor_transform": at_export });
        let found = origin(4, "autodock", &params).unwrap();
        assert!(!found.assumed);
        // The receptor has moved on since the job started.
        let now = shifted(25.0) * at_export;
        // A pose atom where the engine put it, next to a receptor atom.
        let receptor_atom = Vec3::new(1.0, 1.0, 1.0);
        let pose_atom = at_export.transform_point3(receptor_atom) + Vec3::X;
        let placed = (now * found.home).transform_point3(pose_atom);
        assert!((placed.distance(now.transform_point3(receptor_atom)) - 1.0).abs() < 1e-4);
    }

    #[test]
    fn results_name_the_job_that_made_them() {
        assert_eq!(result_job("kvfinder:job3"), Some(3));
        assert_eq!(result_job("autodock:job12"), Some(12));
        assert_eq!(result_job("rosetta:job5"), Some(5));
        assert_eq!(result_job("rcsb:1HSG"), None);
        assert_eq!(result_job("pose:job2"), None);
        let old = origin(1, "frodock", &serde_json::json!({ "receptor": "p" })).unwrap();
        assert!(old.assumed && old.home == Mat4::IDENTITY);
        let cavities = origin(2, "pykvfinder", &serde_json::json!({ "entity": "p", "structure_id": 7 })).unwrap();
        assert_eq!((cavities.receptor_structure, cavities.assumed), (Some(7), false));
    }

    #[test]
    fn without_a_leader_home_is_the_file_coordinates() {
        let mut s = vec![item("orphan", Some("gone"))];
        s[0].transform = shifted(3.0);
        assert_eq!(home(&s, 0), Mat4::IDENTITY);
        assert!(is_offset(&s, 0));
    }
}
