//! Building an entry's biological assembly: the copies its file describes
//! (the layers of a fibril, the subunits of an oligomer) placed as one object.

use crate::workspace::Workspace;
use anyhow::{Context as _, Result};
use glam::Mat4;
use gpui::Context;
use molecule::assembly::{self, Assembly};
use project::Id;

impl Workspace {
    /// The assemblies of a project structure that add copies, read from its
    /// file the first time they are asked for.
    pub(crate) fn assemblies_of(&mut self, id: Id) -> Vec<Assembly> {
        if let Some(found) = self.assemblies.get(&id) {
            return found.clone();
        }
        let found: Vec<Assembly> = self
            .project
            .as_ref()
            .and_then(|p| {
                let entry = p.structure(id).ok().flatten()?;
                assembly::read(p.structure_path(&entry)).ok()
            })
            .unwrap_or_default()
            .into_iter()
            .filter(|a| !a.is_trivial())
            .collect();
        self.assemblies.insert(id, found.clone());
        found
    }

    /// Menu label for an assembly: "Build assembly 1 (trimeric, 3 copies)".
    pub(crate) fn assembly_label(a: &Assembly) -> String {
        let copies = a.copies();
        match a.details.as_deref().filter(|d| !d.contains("assembly")) {
            Some(d) => format!("Build assembly {} ({d}, {copies} copies)", a.id),
            None => format!("Build assembly {} ({copies} copies)", a.id),
        }
    }

    pub(crate) fn build_assembly(&mut self, index: usize, which: usize, cx: &mut Context<Self>) {
        self.status = Some(match self.try_build_assembly(index, which, cx) {
            Ok(message) => message,
            Err(e) => format!("Could not build the assembly: {e:#}"),
        });
        cx.notify();
    }

    /// Replace the deposited model in the scene by its assembly, kept in the
    /// project as a structure of its own. Returns what to tell the user.
    pub(crate) fn try_build_assembly(&mut self, index: usize, which: usize, cx: &mut Context<Self>) -> Result<String> {
        let (id, transform, old_name) = {
            let v = self.viewer.read(cx);
            let e = v.entities().get(index).context("no such entity")?;
            let id = e.structure_id.context("only structures kept in a project have their assembly file at hand")?;
            (id, e.transform, e.name.clone())
        };
        let chosen = self.assemblies_of(id).into_iter().nth(which).context("the file describes no such assembly")?;
        // The operators are written for the deposited coordinates, so start
        // from the file, then put the result where the model sits now.
        let deposited = self.read_structure(id)?;
        let built = assembly::build(&deposited, &chosen, transform)?;
        let chains = built.residues.iter().map(|r| r.chain.as_str()).collect::<std::collections::BTreeSet<_>>().len();
        let pdb = molecule::write_pdb(&built, Mat4::IDENTITY, |_| true);

        let project = self.project.as_ref().context("open or create a project first")?;
        let entry = project.structure(id)?.context("the structure is gone from the project")?;
        let name = format!("{} assembly {}", entry.name, chosen.id);
        let file = format!("{}_assembly{}.pdb", crate::add_molecule::slug(&entry.name), crate::add_molecule::slug(&chosen.id));
        let saved = project.add_structure_bytes(&file, pdb.as_bytes(), &name, Some(&format!("assembly:{id}:{}", chosen.id)))?;
        self.remember_metadata(
            saved.id,
            &project::Metadata::new(project::Kind::Assembly, format!("{} — {}", entry.name, chosen.id))
                .with_origin(project::Origin::new("deposited symmetry operators", &chosen.id, "", project::now_seconds()))
                .fact("built from", format!("structure id={id} ({})", entry.name))
                .fact("copies", chosen.copies().to_string())
                .fact("chains", chains.to_string())
                .because(format!("the {} assembly of {}, built from the deposited operators", chosen.id, entry.name)),
        );

        // Results that followed the deposited model follow the assembly.
        let followers = self.viewer.read(cx).follower_links(index);
        self.viewer.update(cx, |v, cx| v.remove_entity(index, cx));
        let new = self.add_structure_to_scene(saved.id, cx)?;
        self.viewer.update(cx, |v, cx| v.take_over(new, &old_name, transform, followers, cx));
        self.viewer.update(cx, |v, cx| v.reset_view(cx));

        let copies = chosen.copies();
        let mut message = format!(
            "Built {name}: {copies} copies, {chains} chains, {} atoms, saved to the project. It replaces {old_name} in the scene (Ctrl+Z brings that back).",
            built.atoms.len()
        );
        if let Some((rise, twist)) = assembly::screw(&chosen)
            && rise > 1.0
            && twist < 30.0
        {
            message.push_str(&format!(" Layers are {rise:.2} Å apart with a {twist:.2}° twist."));
        }
        Ok(message)
    }
}
