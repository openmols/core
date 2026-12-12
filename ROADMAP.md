# openmols roadmap

An open-source drug-discovery workbench in Rust: a GPUI desktop app with a
Mol\*-quality molecular viewer, projects for discovery campaigns, an LLM
assistant that drives the app, and open-source engines (docking, MD, cavity
detection) run in Docker containers.

Status date: 2026-12-13.

## Architecture

| Crate | Purpose |
| --- | --- |
| `crates/molecule` | Data model, PDB/mmCIF/SDF parsing, bonds, secondary structure, superposition, PDB writing |
| `crates/render` | wgpu renderer (UI-agnostic): impostors, meshes, cartoon, Gaussian surface, picking |
| `crates/project` | One folder + SQLite per campaign: structures, views, chats, notes, jobs |
| `crates/jobs` | Running external tools in Docker; per-tool command building and output parsing |
| `crates/llm` | Streaming chat client for OpenAI-compatible endpoints, with tool calls |
| `crates/app` | The GPUI application: viewport, drawers, chat, tool implementations |

External tools run in Docker images built from `docker/<tool>/Dockerfile`.

---

## Done

### M1 — Multi-structure scene
Several structures in one scene, each with its own rigid transform,
representations, selection and frame. Entity-aware picking. Ensembles and
multi-model files load as frames with playback.

### M2 — Posing (Blender-style)
**G** grabs, **R** rotates, **X/Y/Z** lock an axis, click/Enter confirms,
Esc cancels, Ctrl+Z/Ctrl+Shift+Z undo and redo. "Make position permanent" bakes the
move into the coordinates; "Save moved copy to project" writes the posed structure into the
project as docking input.

### M3 — Alignment
PyMOL-`align`-style superposition: Needleman–Wunsch sequence alignment
(BLOSUM62, affine gaps) → Cα pairing → Kabsch fit → iterative outlier
rejection. Also pairing by residue number, chain restriction, and per-frame
fitting of trajectories. *Verified: 1HSG chain A onto B, and 3OXC onto 1HSG at
0.61 Å over 197/198 pairs.*

### M4 — Docker job runner
Images built on demand from Dockerfiles embedded in the binary. Each job runs
in `jobs/<id>/` inside the project with the project mounted at `/work`, logging
to `log.txt`. Jobs are recorded in the project database, can be cancelled, and
show live status in the **Tools & jobs** panel.

### M5 — Cavity detection (pyKVFinder)
Detects and characterises pockets: volume, area, depth, hydropathy and lining
residues per cavity. Cavities become their own scene entity rendered as
surfaces, one colour each, plus a sortable table that selects lining residues
on click. *Verified: 1HSG active site at 690 Å³, lined by Asp25/Asp25′.*

### Representations
Cartoon (own DSSP, with strand arrowheads), Gaussian surface, ball & stick,
spacefill, licorice, backbone. Colour by element, chain, secondary structure or
residue. Targets: all, polymer, ligand, water, selection.

Coarse-grained models are drawn too: a residue's trace atom is Cα, else P, else
`BB` (`Structure::trace_atom`), so a Martini or CALVADOS system draws as a
backbone trace rather than loose beads. A bead model opens as **Backbone**, not
Cartoon — there is no C=O to orient a ribbon by — and the same trace drives the
residue count, sequence superposition and per-frame fitting.

---

### M8 — Ensemble pocket detection *(done; detection validated, UI run pending)*
The pocket half of the AR-V7 pipeline (Karatzas, Brotzakis & Sarimveis,
*JCTC* 2025), for any ensemble loaded as frames.

- pyKVFinder runs on **every frame** in a single container (`frames/*.pdb` →
  `out/<frame>/`). Measured: 12 frames in 7 s, so ~350 frames in ~3.5 min.
- Cavities are filtered with that paper's criteria as defaults (>5 lining
  residues, hydropathy < 0, area 80–2480 Å², volume > 120 Å³) and merged into
  **consensus pockets** when they share ≥60% of their lining residues.
- Each pocket reports **persistence** (fraction of frames it appears in),
  max/mean volume, mean area and hydropathy, and residues ranked by how often
  they line it. Frames with no cavities still count towards persistence.
- Panel lists pockets by persistence; clicking one jumps to the frame where it
  is largest and selects its lining residues.
- RMSF, mean positions, radius of gyration and frame RMSD are computed
  straight from the frames (`crates/molecule/src/analysis.rs`) — no trajectory
  reader needed.
- **Every cavity is kept.** Detection is the expensive half (1000 frames of a
  24-chain fibril took ~43 min and found 43,122 cavities), so nothing is
  discarded: the per-frame results stay in the job folder and the filters are
  applied on top. Changing a filter re-merges in ~30 ms (~230 ms with no
  filters at all), with no container and no re-detection. A job from an
  earlier session is re-read in the background when the project opens, so
  runs made before this existed can be re-filtered too.
- **You write the filters.** The panel holds an editable rule list, one per
  line, and `Apply filters` re-merges immediately:

  ```text
  residues >= 6          # any metric, or a per-residue property
  hydropathy <= 0        # such as rmsf or bfactor
  area 80 .. 2480        # both bounds at once
  volume >= 120
  overlap 0.6            # residues two cavities must share to merge
  ```

  `#` starts a comment, `>`/`<` read as `>=`/`<=`, and an empty list means no
  filtering. `No filters` and `Published filters` are one click. A name that is
  not a built-in metric is read as a per-residue property, so a misspelling
  is reported with the names available rather than silently rejecting every
  cavity.
- **Statistics before filtering.** The panel reports how many cavities were
  found, how many frames held one, the most in any frame, and for every
  metric its range, median and 10th/90th percentiles — so a threshold comes
  from the data. It also shows what each rule keeps **on its own**, which
  identifies the one doing the damage. On that 1000-frame run: median cavity
  volume is 29 A^3, so `volume >= 120` alone drops 85%; `hydropathy <= 0`
  keeps 38%; all four together keep 7% (2,960 cavities) and give 41 pockets —
  the same count as the paper.
- Metrics: `volume`, `area`, `max_depth`, `avg_depth`, `hydropathy`,
  `residues`, `persistence`, or the mean over a pocket's lining residues of
  any per-residue property the app supplies. Two ship today — `rmsf`
  (computed from the ensemble's own frames, superposed first so it measures
  internal motion) and `bfactor` — and they are stored beside the job, so
  filtering on them later does not recompute RMSF over every frame. Adding
  another MD-derived measure means adding it to `residue_properties()` in
  `crates/app/src/jobs_ui.rs`; it becomes filterable by name with no change
  to the filter code. A metric whose value cannot be determined rejects the
  cavity, so a filter never passes silently.
- Panel lists pockets by persistence; clicking one jumps to the frame where it
  is largest and selects its lining residues.
- RMSF, mean positions, radius of gyration and frame RMSD are computed
  straight from the frames (`crates/molecule/src/analysis.rs`) — no trajectory
  reader needed.
- Assistant tools: `detect_pockets_ensemble`, `refilter_ensemble_pockets`
  (re-filter without re-running), `cavity_statistics` (the distributions
  above) and `list_ensemble_pockets`.
- Dev tool: `cargo run -p jobs --example ensemble -- <job-dir> [filters-file]`,
  which prints the same statistics and accepts the same filter text (`-` for
  stdin).

Still to do: run it once from the UI on a real ensemble. Further MD-derived
filters worth adding to `residue_properties()`: per-residue SASA,
secondary-structure propensity, hydrogen-bond occupancy, and contact
frequency with a chosen partner.

## Next

### M6 — FRODOCK protein–protein docking *(built, not yet run)*
FRODOCK has **no licence file** in its repository, so openmols never downloads
or redistributes it. You point openmols at your own copy ("Set FRODOCK
folder…" in the Tools panel) and the image is built locally from that folder.
It uses the supplied Linux binaries if they are executables, otherwise it
compiles with FRODOCK's own `compile_frodock.sh`.

Done:
- Images that build from a user-supplied folder, and the setting that holds it.
- The pipeline, following FRODOCK's guide: `frodockgrid` receptor maps (van der
  Waals, electrostatics `-m 1 -t A/E/O`, desolvation `-m 3`) and the ligand
  desolvation map → `frodock` → `frodockcluster` → `frodockview -p`.
- Local docking around the ligand's current position (`--around x,y,z`) and
  residue-pair restraints (`frodockonstraints`).
- Solution parsing (rank, Euler angles, position, score) and a poses table.
- The top poses are combined into one multi-model PDB, so they load as **frames
  of a single entity** and the frame slider scrubs through them.
- Assistant tools `run_frodock` and `list_docking_poses`.

The image builds and all six tools compile. Quirks found and handled:
- Only `frodock_gcc` ships prebuilt; the rest are compiled. `compile_frodock.sh`
  also walks the Intel (`icpc`) and MPI (`mpiCC`) variants, which abort the
  run, so the image builds the GCC targets directly in dependency order.
- `-lfftw3f` is required (`libfftw3-dev`).
- `libpdb` has a second target, `Release2_gcc`, producing `libpdb2_gcc.a`,
  which the cluster and constraint tools link against.
- `libfrodockcluster`'s directory is spelled `Relase_gcc` upstream.
- A Windows checkout leaves CRLF endings that bash and make reject.
- **The tools exit non-zero even when they succeed**, so the pipeline checks
  for each output file rather than trusting exit status.
- `frodockgrid -m 3` does write `<input>_ASA.pdb`, as the guide implies.
- FRODOCK's pose PDBs stop at column 66 with no element column, which strict
  readers reject. `molecule`'s loader now pads short `ATOM`/`HETATM` lines and
  fills in an element guessed from the atom name, so tool output loads
  whatever its width.

**Validated** on FRODOCK's own 1MLC antibody/antigen test (unbound–unbound):
the pipeline produced 10 clustered poses, and pose 4 sits **4.86 Å** from the
native complex (`1MLC_l_b.pdb`), measured as ligand RMSD without
superposition over all 1001 shared atoms; every other pose is 16–26 Å away.
Upstream's note says their 3rd solution is the near-native one — the likely
difference is clustering with `--nc 10` here versus `--nc 100` there.
The 10 poses combine into one multi-model PDB and load back as 10 frames,
which is the path the app uses.

Still to do:
- Speed: the image is sequential and took **2.7 h** for 1MLC on one core under
  WSL2. Adding OpenMPI and building the `Release_MPI_GCC` targets would give
  roughly a 4x speed-up, and is close to required for routine use.
- Surface a progress estimate: `frodock` prints `Searching <percent>`, which
  the Jobs panel could show instead of a bare log tail.
- "Export for Rosetta": posed complex plus a `docking_protocol` flags file.
  Rosetta needs your own licensed copy, same arrangement as FRODOCK.

### M7 — Trajectories, ensembles and MD runs
1. Readers: GROMACS `.xtc` (via the `molly` crate), `.dcd`, `.gro`, with
   stride/range/memory limits. Trajectories stored in the project. Also
   "load a folder of PDBs as frames", which several generative pipelines need.
2. Analysis: the measures in `analysis.rs` are done; what remains is the
   `Property` colouring fed from RMSF and the plots in an Analysis panel.
3. Launch GROMACS in Docker with a protein-only protocol: `pdb2gmx`
   (AMBER99SB-ILDN/TIP3P) → solvate → ions → minimise → NVT → NPT →
   production on the GPU, with progress read from `md.log`.
4. On completion, `trjconv -pbc mol -center` then auto-load as a multi-frame
   entity.
5. Protein–ligand MD (ligand parametrisation) is a follow-up, not in v1.

---

## Backlog

### Viewer
- Structures are read on a worker thread and queued one at a time, so opening
  a gigabyte trajectory no longer freezes the window. Assistant and job paths
  (`add_structure_to_scene`) are still synchronous; those files are small.
- Remaining Mol\* representations: molecular (SES) and solvent-accessible
  surfaces, putty, labels, density maps.
- Transparency, so a surface can sit over a cartoon.
- Ambient occlusion and outlines (the main reason Mol\* looks better).
- Restrict cavity detection to a box around the selection (pyKVFinder `-B`).
- Manual check of the G/R posing controls with a real mouse.

### Assistant
- Native Anthropic and Google Gemini clients (OpenRouter covers both for now).
- Strip chat-template tokens such as `<|im_start|>` leaked by some local models.
- A system-prompt pass to stop small models acting before tool results arrive.

### M9 — AutoDock Vina, AutoDock4 and covalent docking *(done; verified in the container)*
`docker/autodock` (conda-forge + bioconda: vina 1.2, autodock 4.2, autogrid,
Meeko 0.8, RDKit, Open Babel). Meeko prepares receptor and ligand; the search
box is the one drawn in the viewport. Poses load as frames of one entity.

- Vina redock of the 1HSG inhibitor: −11.5 kcal/mol; AutoDock4: −10.9.
- **Covalent** (Cys, Lys, Ser, Tyr) uses Meeko's tethered method: the
  ligand's warhead is turned into its adduct with a stand-in for the residue's
  side chain by `covalent_prep.py`, superposed on the residue's CA/CB and
  docked as a flexible side chain with a one-atom dummy ligand. Warheads:
  acrylamide, vinyl sulfonamide, chloroacetamide (Cys, Lys), sulfonyl fluoride
  (Lys sulfonamide, Ser/Tyr sulfonate ester), aldehyde (Lys imine).
  Neither engine includes the bonded residue in its reported energy, so
  covalent poses are ranked (AutoDock4 by inter + internal energy) but shown
  without a score. Checked against crystal complexes (nearest-atom RMSD of the
  best of five poses): BTK Cys481–ibrutinib 5P9J 0.7 Å; chymotrypsin Ser195–PMS
  1EQ9 0.5 Å; Tyr41–PMS 1WB8 1.1 Å; aspartate aminotransferase Lys258–PLP
  1AAW 0.7 Å (best pose; Vina ranks the 0.9 Å pose second, AutoDock4 third).
- Limits: receptor = polymer only; no flexible receptor side chains yet;
  AutoDock4 evaluations fixed at 2.5 M; Thr, His, Asp/Glu and non-covalent
  warheads (boronic acids, β-lactams) not covered.

### M10 — Compact rail and measurement tools *(done)*
Icon-less rail (Project · Scene · Jobs · Results · Measure · Views). Click-to-
measure distances, angles and dihedrals (M/A/D), contact sets (H-bonds,
contacts, clashes) between entities, a docking box, and SASA / van der Waals
volume / buried fraction / pocket overlap. Drawn as a 2D overlay (no depth
test yet). Assistant tools: `measure`, `find_contacts`, `set_dock_box`,
`list_annotations`, `clear_annotations`, `run_autodock`.

### Platform
- First commit and push to `github.com/openmols/core`.
- GPUI 0.3 upgrade (needs gpui-component 0.6 and a newer wgpu).
- Windows note: `target/debug` debug info is capped in `Cargo.toml` because
  full debug info overflows MSVC's PDB limit on this project.

---

## Results stay with their protein, and clearer actions

- Cavities, docking poses and split-off ligands follow the protein they came from, including
  through undo, reset and superposition. The docking box's centre follows too; it cannot rotate,
  so the app says when the protein has turned. A result moved on its own is marked "moved" and
  **Reset position** puts it back. Docking jobs record where the receptor was, so a run that
  finishes after you moved it still lands on it. Jobs from before this assume it had not moved.
- Clicking a cavity, pocket or pose loads what is missing, marks and labels it, and leaves the
  camera alone; previous / next (↑ ↓) step through, **Zoom to** moves the camera on request.
- An action bar under the 3D view replaces the per-row and Scene-tab buttons; "Align" became
  **Superpose onto…**, which names both objects. One undo history covers moves and removals.
- Every button has a tooltip; **?** lists the controls.

## Adding molecules

One **+ Add molecule…** button for SMILES and files. SMILES (and flat 2D drawings) get a 3D
shape from RDKit in the AutoDock image: one conformer, not a conformer search; salts are
dropped and unspecified stereocentres are reported. Small-molecule CIF and V3000 are read
natively. Not covered: MOL2, crystal symmetry expansion, more than 25 molecules per SDF.
*Verified in the container: aspirin from SMILES through docking's ligand preparation; a flat
drawing keeps its stereochemistry.*

---

## Building molecules in the pocket

The **Build** tab grows a bound ligand where it sits. Pick a hydrogen in the 3D view, choose
from 43 bundled fragments (or your own `.tsv` folder), and RDKit bonds it on in the AutoDock
image. Everything is reachable by right-clicking an atom as well as from the panel: a hydrogen
offers *Grow a fragment from this hydrogen*, and any atom lists the bonds at it that turn, by
the name of the atom at the far end — one click instead of two, with the atom you pointed at
held still. Turn any bond by hand with `T` too: the mouse turns it, the wheel steps 5°, Shift snaps,
`F` turns the other side, and a badge reports the clashes, H-bonds and contacts live, naming
the residue the ligand is pressing into. Then score it with Vina, on demand only — **Settle
and score** (`--local_only`) or **Score as it is** (`--score_only`). Every edit becomes a
project version linked to its parent, so the tab shows the path the design took with each
step's score and the change from the step before, and any earlier version can be reopened.

The attachment keeps the pose, which is the whole point: the fragment is shaped on its own,
placed rigidly along the direction the hydrogen already pointed in, turned about the new bond
to the angle that fits the pocket best, and then relaxed with **every inherited atom held
fixed**. Constrained embedding was rejected for this: it re-embeds the whole molecule and only
*restrains* the existing atoms, so a docked ligand drifts out of the pose it was docked into.

Turning a bond stays interactive against a whole protein because the branch moves rigidly about
a fixed axis, so everything it can ever reach lies inside one sphere about the pivot. Filtering
the scene with that sphere once, at the start, is exact for the whole drag rather than a guess
at a safe margin — and there is a test that samples the full turn and proves nothing excluded
is ever reachable.

Not covered: no 2D drawing canvas; no stereochemistry control at the new bond; attachment only
at hydrogens, so no ring fusion or scaffold replacement; no R-group enumeration or automatic
growing; no conformer search over all torsions at once; the protein is rigid throughout and is
not in RDKit's force field; protonation is not recomputed after an attach; macrocycles are
treated as rigid; a minimised pose is scored but its coordinates are not offered back as a
version; and a ligand with no hydrogens or with bond orders guessed from distances (anything
taken straight from a PDB) must be rebuilt from SMILES first — the tab says so and offers the
button.

*Verified in the container on 1HSG: indinavir rebuilt with hydrogens in the crystal pocket,
then grown at five positions. All 91 inherited atoms moved **0.000000 Å**; the new C–C bond came
out at 1.525 Å. The pocket scan is real — with a wall placed where the fragment had gone, it
turned from 110° to 195° to avoid it. Fragment size orders the outcome as a tight pocket should:
fluorine and hydroxyl always clear the protein (2.2–3.3 Å), methyl is marginal (0.04–0.35 Å
overlap), phenyl clashes everywhere, which is correct for an optimised drug that already fills
its site. Ring and torsion counts for indinavir (28 ring bonds, 12 rotatable) match PubChem.*

---

## Protein–protein docking with Rosetta

`Dock proteins…` (Jobs tab) is one guided dialog over three engines. What it does, and what was
measured with Rosetta 2025.51 (image `rosettacommons/rosetta:serial-420`) on a 24-thread laptop:

- **Methods:** refine in place (`-docking_local_refine`), local search (`-dock_pert 3 8`), global
  search (`-randomize1 -randomize2 -spin`), and a hybrid where FRODOCK's best poses are refined.
  Ensembles: several frames of a partner become several starting poses, ranked together.
- **Ranking uses the interface score `I_sc`.** On barnase–barstar, the lowest *total* score was a wrong
  pose (7.9 Å off) and the best `I_sc` was the right one (1.1 Å). `InterfaceAnalyzer` then gives
  binding energy, buried area and unsatisfied H-bonds; it also scores a hand-placed pair in seconds.
- **Cost, measured:** about 12 s per decoy for 199 residues and 80 s for 791 (SARS-CoV-2 RBD with
  ACE2), and 623 s for 3,924 residues (SARS-CoV-2 spike trimer with a 24-chain Aβ42 filament frame;
  about 15 min per process including start-up, 1.9 GB; prepacking it took 83 s). A power law through the
  first two predicted 730 s for the third. At that size a global search needing thousands of decoys
  would take days even on 24 threads, which is why the app recommends FRODOCK first. Running 12
  processes at once was about twice as slow per decoy as running 4 (memory bandwidth and shared
  cores), so the estimate shows a range. The app corrects it from the first decoys of a run.
- **What a run looks like, measured:** RBD–ACE2 moved 8 Å and 25° from the crystal pose, 96 local
  decoys on 12 processes, 908 s (estimated 11–16 min): 42 decoys within 4 Å interface RMSD of the
  crystal pose, none within 2 Å; 9 of the 10 best by interface score were within 4 Å, the single best
  was 5.0 Å. So the ranking enriches good poses but 96 decoys do not settle it; 5 decoys from a random
  start on barnase–barstar found nothing near the native pose. Rosetta practice is hundreds to thousands
  of decoys, which is what the presets use. A docking score ranks poses; it does not show that a
  complex forms.
- **The hybrid stage, run on real data:** the top 2 poses of your earlier FRODOCK job (a 583-residue
  protein against a 24-chain, 1,008-residue filament frame, 26 chains), 4 decoys, 341 s, ranked with
  interface scores. FRODOCK poses are exact rigid motions of the ligand sent (fit RMSD 0.0005 Å) and
  omit hydrogens; the hand-off matches on heavy atoms. The first partner keeps its position (verified: 0.000 Å
  shift) and the second moves, so poses are attached to the first.
- **Not yet verified:** the hybrid on a spike-sized pair, the dialogs by hand (they were opened in the real app and drawn correctly, but not clicked through), arm64 images.
- **Not used yet:** Foundry (RoseTTAFold3 complex prediction, ProteinMPNN, RFdiffusion3), AlphaRED,
  PatchMAN, PiCAP: see the plan in the repository history.

---

## Placing objects meaningfully *(planned; only the bottom two tiers exist)*

Every structure arrives in its own coordinates, which say nothing about where it sits
relative to anything else: two crystal structures interpenetrate at the origin, an MD
system written in a box sits hundreds of ångström away. **Tidy** (`crates/app/src/arrange.rs`,
`Viewer::arrange_scene`) lays objects out in a grid so they can all be seen. That answers
"I cannot see anything"; it does not answer "where does this sit". These are the tiers
that do, strongest first. The rule throughout: *a placement is only as good as its source,
and the scene must say what the source was.*

### P0 — Provenance on every object *(prerequisite for all of the below)*
A `Placement { source, evidence, score, placed_at }` per entity, written by whatever moved
it, shown in the object bar, saved with the view, and carried into exported poses.
`source` is one of: `file` (as deposited), `assembly` (symmetry operators), `template`
(homology transfer), `docked` (FRODOCK/Rosetta, with rank), `tethered` (linker-constrained
search), `heuristic` (brought into contact), `manual` (posed by hand), `tidied`.
Without this, a docked guess and a cryo-EM assembly are indistinguishable a month later,
and that is how a figure becomes a claim nobody can trace. Build this first: every tier
below writes into it.

### P1 — Inherited from experiment *(done, as assemblies)*
Crystal and cryo-EM assembly operators: `crates/molecule/src/assembly.rs` and the
assembly picker. Nothing is predicted, so nothing can be wrong but the choice of operator
count. *Verified: 8A9L's three BIOMT operators, rise 4.76888 Å and twist 0.867° per layer.*

### P2 — Transferred from a homologous complex *(not started; the most defensible route that is missing)*
If any PDB entry holds a relative of A bound to a relative of B, superpose each partner
onto its counterpart and the placement is inherited from that experiment rather than
predicted.
- RCSB sequence search (the same API `fetch_pdb` uses) for each partner;
- keep entries where both hits occur and their chains are in contact (heavy-atom contacts
  under 5 Å across a chain pair);
- pair chains, superpose with the existing Needleman–Wunsch + Kabsch machinery
  (`molecule::align`), apply the transform to the partner;
- provenance: "placed by homology to 2ZJD chains A/B, 61% identity over 118 residues",
  plus the template's resolution and the fraction of the interface the alignment covers.
- Honest limits: a template says this *family* can bind this way, not that these two do;
  low identity over a short interface is close to a guess, so the identity and coverage
  belong next to the placement, not in a log.
- For LC3 this removes the prediction entirely: deposited LC3–LIR peptide complexes fix
  the groove geometry, so an ATTEC's LC3 end does not need docking at all.

### P3 — Docking restrained by data *(engine done, entry missing)*
`jobs::frodock::Restraint` already writes FRODOCK's constraints file
("at least one atom pair of these two residues within d Å") and filters poses that
violate it; Rosetta refinement and interface scoring follow. What is missing is a way to
*enter* restraints from what a paper reports — mutagenesis that abolishes binding,
crosslinks, NMR chemical-shift perturbations, a known motif — rather than hand-editing
settings. Needs: a restraint editor (pick residues in the viewer on each partner, set a
distance), restraints stored with the job and shown with its results, and the count of
poses that survived filtering reported as part of the score.

### P4 — Unrestrained global docking *(done; see the FRODOCK and Rosetta sections)*
FFT global search then Rosetta refinement. Gives *possible* positions, ranked. Already
measured on real pairs here: ranking enriches good poses, 96 decoys do not settle a pair,
and a docking score does not show that a complex forms. Placement from this tier must
carry its rank and interface score, and should be plural — several poses, not one answer.

### P5 — Tether-constrained placement *(not started; what the ATTEC work actually needs)*
For a bifunctional molecule the question is not whether two proteins bind — they do not,
which is the point — but whether the geometry closes:

> given a warhead bound in a groove on the fibril surface and a linker of span L, can the
> E3/autophagy partner be placed so its receiving groove takes the other end, without the
> protein clashing into the fibril?

A satisfiability problem, not a docking problem, and cheap to solve exactly:
- rigid-body search over the partner's six degrees of freedom, random restarts plus local
  refinement, scored by a clash penalty against a grid of the target, a tether restraint
  (warhead anchor atom to the receiving groove's centre within the linker's extended span,
  roughly 10–25 Å for typical PEG or alkyl linkers), and a reward for buried surface,
  since a pose grazing the surface is likelier than one hanging in solvent;
- thousands of poses a second in Rust, no new dependencies, no container;
- the output is not "the structure" but **the feasible envelope**: which surface sites
  admit a partner at all, and the minimum linker span each demands — an answer that can be
  checked against the chemistry that can actually be synthesised;
- inputs come from what is already here: cavity detection (pyKVFinder) for the surface
  sites, the assembly for the fibril, the template tier (P2) for the receiving groove.

### P6 — Complex prediction *(not started; external)*
AlphaFold-Multimer, Boltz or RoseTTAFold3 for the complex itself. The strongest answer for
a pair that really does bind, and the heaviest: a container, weights, a GPU and minutes to
hours. Worth it for a genuine partner; wasted on a bifunctional molecule's two ends, which
is tier P5's job. Noted in the Rosetta section as Foundry, still unused.

### P7 — Brought into contact *(done)*
`molecule::complex::bring_together`: turn partner 2 so a chosen patch faces partner 1's,
leave a gap. A starting pose for docking, worthless as a claim, and labelled `heuristic`.

### P8 — Tidied *(done)*
**Tidy**: a grid, cells sized by the largest object, attached results travelling with
their protein, one undo step, the camera refitted. Says nothing about biology, and should
not be named as though it does — rename **Arrange** to **Tidy**.

### Order of work
P0 (provenance) → P5 (tether search, the project's own question, self-contained) →
P2 (template transfer, the general win) → P3 (restraint entry) → P6 (prediction) when a
real complex needs it.

---

## Interaction partners from STRING *(done; verified on AR and TP53)*

- **`string_network`:** the assistant finds a protein's partners in STRING and the links among them, each
  with its seven evidence channels. The protein can be named by a project structure, a UniProt accession or a
  gene name. A PDB structure is mapped to UniProt chain by chain through SIFTS (PDBe), and an AlphaFold model
  carries its accession. Partners are mapped to reviewed UniProt entries (UniProt's STRING cross-reference,
  then gene name in that species). The network is stored in the project's `networks` table. STRING is paced to
  one request a second, and only identifiers are sent.
- **`string_edge`:** one link in full, taken from the stored network, or asked of STRING for two proteins not in it.
- **`load_network_proteins`:** partners' structures go into the project and the scene. `auto` takes the
  best-resolved PDB entry and falls back to AlphaFold. The report gives how much of the protein the entry
  covers, since the best-resolved entry is often one domain (EP300: 114 of 2414 residues). A partner already in
  the project is reused.
- **Network tab:** next to 3D in the centre. The query is in the middle and partners sit on a ring by score.
  A link's colour is its strongest channel and its width the combined score. Clicking a protein or a link
  shows its details, a protein's structure can be loaded from there, and partners already loaded are marked.
  Data: STRING, CC BY 4.0.
- **Verified:** a scripted run (`OPENMOLS_TOOL_SCRIPT`) went from 2AM9 to the AR network (10 partners, 16 partner
  links), then an edge, then 3 partners loaded; the tab was checked on screen.
- **Not yet:** pan and zoom, a force layout for large networks, marks across networks (a partner loaded from one
  network is not marked in another).

## Saved chats
Every message is written to the project as it is sent (`conversations` and `messages`), and the title is the
first 60 characters of the first question. Opening a project restores the latest chat; **History** in the
assistant's header lists all of this project's chats, newest first, with their message counts. Click one to
reopen it and carry on in it; `x` twice deletes one. *Verified in the app: two saved chats listed, the older one
reopened.*

## MD system builder and runs *(scripts verified locally; md-run image built)*
Assistant tools `build_md_system`, `run_md` and `md_status` (`crates/app/src/md_tools.rs`). Each takes scene
entities in their current poses, and every field of `jobs::md::SystemSpec` can be set through `options`. The scripts
are `crates/jobs/src/md_*.py`; the images are `docker/{md-build,md-martini,calvados,md-run}`.
- **All-atom** (`md_build.py`, OpenMM 8):
  - PDBFixer repair (`fill_missing`: atoms, internal loops or everything);
  - protonation by OpenMM's rules or PROPKA (pdb2pqr);
  - CHARMM36m (2024 port), ff19SB or ff14SB with their own or another water; OpenFF or GAFF2 ligands from an SDF
    or a PDB plus SMILES;
  - cubic, dodecahedral or octahedral box, padding, salt;
  - one-lipid membranes. Transmembrane proteins use `addMembrane`. A peripheral protein is set 0.4 nm above a bare
    bilayer, and the box is extended and refilled. `addMembrane` cannot do this itself: it relaxes lipids in the
    patch's few-nm box, where a protein above the bilayer meets the lower leaflet's image and the run gives NaN;
  - minimisation as the check.
  - OpenMM gets `system.xml` and a PDB. GROMACS: CHARMM36m is built with `pdb2gmx` from the official port, and AMBER
    is converted by ParmEd.
  - ParmEd's conversion is refused when it would lose terms: ff19SB's 13 residue-specific CMAP grids collapsed into
    one, and OPC's virtual site was dropped. Both were seen on 1UGM, so ff19SB and four-site water run on OpenMM.
- **Martini 3** (`md_martini.py`):
  - PDBFixer, then martinize2 (DSSP through mdtraj; elastic network, Go model or neither);
  - insane for water, salt and mixed membranes (peripheral or transmembrane);
  - the Martini 3.0.0 release files (Apache-2.0);
  - grompp and minimisation as the check.
  - Lipids are those in the 3.0.0 release: no cholesterol or PIPs yet.
- **CALVADOS 3** (`md_calvados.py`):
  - whole chains (PDBFixer builds the gaps and termini);
  - folded domains from pLDDT, DSSP or given ranges, restrained harmonically. Confident stretches shorter than 25
    residues stay free and are listed, as AR's polyQ helix is;
  - a 1000-step CPU run as the check.
- **Runs** (`md_run.py`):
  - OpenMM (CUDA, then OpenCL, then CPU): restrained equilibration, then NPT production, semi-isotropic with a
    membrane; heavy hydrogens for a 4 fs step;
  - GROMACS with POSRES equilibration;
  - CALVADOS with its own 10 fs step;
  - `progress.json` for `md_status`;
  - the trajectory without water and ions, made whole, as DCD beside a PDB, which loads as frames
    (`molecule::dcd`, `Structure::load` picks up `x.dcd` beside `x.pdb`, thinned to 2000 frames);
  - chains recovered from the geometry when the engine writes none: consecutive residues of one chain are a
    bond apart, so a jump over 0.8 nm is a chain break. *Verified: 8 chains found in a GROMACS-written
    fibril trajectory that carried a blank chain column.*
- **Living with a run of days** (`crates/app/src/{md_tools,jobs_ui}.rs`):
  - **resume**: every stage is skipped if its output is there, and GROMACS, OpenMM and CALVADOS each restart
    from their checkpoint (`-cpi`, `md.chk`, `restart: checkpoint`), checkpointing every 2 minutes. A resumed
    run cannot quietly become a different one: to change a run's length, run it in a new folder.
    *Verified: a run killed mid-production at 0.12 ns skipped minimisation and equilibration, appended its log
    and trajectory, and finished.*
  - **pause**: `docker stop` with a 120 s grace, and `md_run.py` forwards the signal to the engine — the script
    is PID 1, and the kernel drops unhandled signals to PID 1, so without forwarding a stop can only kill the
    run and throw away everything since the last periodic checkpoint. GROMACS answers TERM by finishing its
    step, checkpointing and exiting non-zero, so a stop we asked for is reported as a pause (exit code
    `md::PAUSED_EXIT`, `phase: paused`, no `error.txt`) rather than a failure, and the row keeps Resume.
    *Verified: stop in 0.87 s against a live GPU run, then resumed twice.*
  - **frames so far**: the frames already written, loaded into the scene while the run goes on, in a CPU-only
    container that copies the trajectory before reading it, logs to `snapshot.log` and replaces the run's
    previous snapshot structure instead of piling up copies.
  - **adoption**: a run outlives the app that started it, so opening a project looks for a container working in
    each job's folder (`jobs::job_container`) and follows it again — Cancel works, progress shows, and the
    finish step runs when it ends. Two containers in one folder would write over each other, so a job with a
    live container refuses to be started again.
- **Verified here (Windows, Python venv, no Docker):**
  - LC3B (1UGM) built with ff14SB for GROMACS, CHARMM36m for OpenMM and ff19SB/OPC for OpenMM;
  - LC3B in Martini 3, in water and on POPC:POPE (peripheral, about 1.1 nm above the phosphates). Topology and
    coordinates matched atom for atom.
  - Full-length AR (AlphaFold) in CALVADOS: DBD and LBD restrained, NTD free.
  - LC3B peripheral on all-atom POPE (CHARMM36m): 179k atoms, 508 lipids, a 12.3 x 11.7 nm patch (OpenMM tiles
    whole patches); minimised without clashes. It is slow: about 10 minutes, mostly `addSolvent`.
  - Short runs of all three on OpenMM (OpenCL on the RTX 4070) gave loadable trajectories.
- **Dialog** (`crates/app/src/md_dialog.rs`), from the Jobs tab: **Molecular dynamics...** and
  **Run a built system...**. One form with two tabs, over the same code as the assistant's tools.
  - Build: the scene objects, each shown as what it would be (protein, AlphaFold protein with pLDDT, small
    molecule, or a molecule whose bond orders are missing); resolution, and only the fields that resolution uses;
    the membrane; CALVADOS domains. `SystemSpec::check()` runs on every keystroke, so a refused combination is
    shown, with its warnings, before anything starts, and Build is greyed out until it passes.
  - Run: the project's finished builds (each read from its own `spec.json`), the lengths, and the GPU, which
    follows what was detected and cannot be ticked when Docker has no GPU.
  - The form's values are remembered in `Config.job_defaults.md` for next time.
- **GPU** (`crates/jobs/src/gpu.rs`): `nvidia-smi` on the host, then a container asked for `--gpus all`, so a
  missing container toolkit is caught before a job. Settings -> Tools names the card. A GPU image whose run is
  refused by Docker anyway is rerun on the CPU, and the job folder gets a `gpu.txt` saying so.
- **Membranes and lipids — the gaps** (what an autophagy project needs and cannot yet build):
  - **Martini 3** carries only the 3.0.0 release lipids: PC, PE, PG, PS, PA, PI and cardiolipin with the usual
    tails. Missing: **cholesterol**, which is 20–40% of a neuronal membrane and changes order and thickness, and
    the **phosphoinositides** — PI3P above all, the mark that recruits the autophagy machinery to a forming
    phagophore. Both exist as published Martini 3 parameters outside the release; the work is vendoring them
    with their licences and extending `insane`'s composition parsing.
  - **All-atom** builds one lipid type (OpenMM `addMembrane`). Mixed bilayers need **packmol-memgen** or
    CHARMM-GUI-style packing: a new image, and a composition editor in the dialog.
  - **LC3-II**: the Gly120–phosphatidylethanolamine amide is what puts LC3 *on* the membrane, and every ATTEC
    story depends on it. Still refused, because the link has no parameters in either force field — all-atom
    needs a CGenFF/GAFF patch for the Gly–PE amide, Martini needs a bonded link between the LC3 C-terminus bead
    and a PE headgroup bead. Until then LC3 can only be placed *beside* a bilayer, which is a different claim.
  - **Why it matters here:** an ATTEC brings cargo to a PI3P-marked phagophore whose LC3 is anchored by PE in a
    cholesterol-rich membrane. Every one of those three is currently out of reach, so membrane work in this
    project is restricted to bare PC/PE patches with LC3 floating above them.
- **Not yet:**
  - running the four images end to end (md-run builds; the others are unbuilt here, and GROMACS `pdb2gmx`/grompp
    are unchecked);
  - the CHARMM36m GROMACS route;
  - mixed all-atom membranes (packmol-memgen);
  - the LC3-II Gly-PE anchor (refused until the link has parameters);
  - CGenFF ligands; Espaloma (left out of the image: PyTorch).

## Binding free energies with OpenFE *(planned, not started)*
The largest gap against commercial suites: docking ranks poses, but not affinities. OpenFE
([docs.openfree.energy](https://docs.openfree.energy/), MIT) computes relative binding free energies on OpenMM,
which is already in `md-run`. Researched 2026-12-06; the numbers below are from its docs and need checking against
the version pinned.
- **Image** `docker/openfe`: the published `ghcr.io/openfreeenergy/openfe` at a version tag, with `cuda-version`
  matched to the driver as its install guide says. OpenFE is POSIX-only, so the container is the only route on
  Windows. `gpu: true`.
- **`jobs::openfe`**: a `FepSpec` (protein, ligands with poses, mapper, network, lambda windows, production ns,
  repeats, charge method), `check()` for what the protocol refuses, and the three steps it drives:
  `openfe plan-rbfe-network -M ligands.sdf -p protein.pdb -o net/`, then `openfe quickrun` per transformation
  JSON (two legs, complex and solvent, per edge x repeats), then `openfe gather --report ddg --tsv`.
- **Defaults to expose**: 11 lambda windows, 3 repeats, 4 fs with heavy hydrogens, HREX, ff14SB with
  openff-2.2.1 ligands, TIP3P, 0.15 M NaCl, kartograf mapping and a minimal spanning network. Each is a field,
  as in `SystemSpec`.
- **Cost is the design problem.** An edge is 11 windows x 2 legs x 3 repeats of a few ns: hours per edge on one
  4070, days for a series. So the job runs leg by leg, writes `progress.json` after each, and resumes
  (`quickrun --resume`), and the dialog states the estimate before it starts. One repeat and fewer windows make a
  cheap first pass.
- **Results**: a table of ΔΔG per edge and ΔG per ligand with uncertainties, anchored to one measured affinity if
  the user gives it; ChEMBL activities, which the app already fetches, for comparison. The ligand network is drawn
  in the Network tab, which already draws graphs. Failed legs show as failed rather than silently dropping a
  ligand.
- **Say what it cannot do**: close analogues in one known pose only; roughly 1 kcal/mol at best; not scaffold hops
  or uncertain binding modes. The tool's own text should say this, as the MD builder's notes do.
- **Open questions**: default equilibration/production lengths (read `default_settings()`); whether absolute
  binding (`AbsoluteBindingProtocol`) and `SepTop` are steady enough to offer; am1bcc charging cost on CPU
  (ambertools SQM) versus NAGL; the real per-edge time here, which only a measured run will tell.

---

## File formats

Structures load from PDB (`.pdb`, biological assemblies `.pdb1`…, `.ent`,
`.brk`) and mmCIF (`.cif`, `.mmcif`), each optionally gzipped; small-molecule CIF and
MDL (`.sdf`, `.mol`), uncompressed. Short `ATOM`/`HETATM` lines from external tools are padded and given
an element guessed from the atom name, so FRODOCK poses and pyKVFinder cavity
grids load as they are.

`fetch_pdb` downloads **PDB format** from RCSB and only falls back to mmCIF
for entries too large for it (1HSG is served as `.pdb`; the 4V6X ribosome
only as `.cif`). Everything openmols writes itself — posed structures,
docking poses, cavity grids — is PDB.

## Conventions

- External tools never link into openmols; they run as processes in containers,
  which also keeps GPL-licensed tools (pyKVFinder) at arm's length.
- `crates/render` must not depend on any UI toolkit.
- Every parser has a unit test against a real captured output file.
- Tools the assistant can call live in `crates/app/src/tools.rs`; each returns a
  short text summary that is fed back to the model.
