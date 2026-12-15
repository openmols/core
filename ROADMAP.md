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

### M-GPU — Docking on the GPU, and libraries to feed it *(GPU built 2026-12-13; libraries next)*
**AutoDock-GPU is in** — `openmols/autodock-gpu:1`, a third engine beside Vina and AutoDock4,
46× on the docking step here and verified on the fibril. What is left is what feeds it:
**automatic download from the big chemical libraries** (ChEMBL bulk, PubChem, ZINC22 tranches,
Enamine REAL behind its licence gate) into a library store beside the projects, with projects
keeping selections rather than copies, and then `--filelist` batch jobs so one grid serves
thousands of ligands. Full design, with the storage, dedup, filter, provenance and honesty
constraints, in *Screening libraries, and docking at their scale*.

### M-ML — Models that predict, rescore and generate *(agreed 2026-12-13; not started)*
A molecule in a project has a structure and a score and nothing about whether it could ever be
a drug. Three strands, kept apart because they fail differently: **ADME/tox prediction**
(RDKit rules first, then ADMET-AI in batch, with the applicability-domain figure shown beside
every number — and the standing caveat that an ATTEC is far outside the chemistry every one of
these models was trained on), **ML rescoring** of poses the docking path already writes (GNINA
first; Boltz-2 later and only after its cost on 8 GB is measured), and **generation where the
question is already constrained** — linkers for the tether search (DiffLinker, LinkINVENT),
behind a retrosynthesis gate, never a general "make molecules" button. The highest-value item
is the least glamorous: **active learning**, which is what makes a billion-compound library
touchable on this hardware at all. Full design in *Machine learning: properties, scoring, and
generated molecules*; the arc after it, and its hard boundaries, in *The clinical side*.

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

## Screening libraries, and docking at their scale *(not started)*

Everything above handles molecules one at a time: a SMILES, a file, 25 to an SDF. A screening
campaign is a different kind of object — millions of molecules that never all exist on this
disk, a GPU run measured in days, and a hit list that has to carry where every row came from.
Two problems, and they are worth keeping apart, because each is useless without the other:
getting the molecules, and docking them fast enough to matter.

### A — Downloading from the big libraries

What is worth having, and what each actually is:
- **ChEMBL** (~2.4 M bioactive molecules): already here — `sources::chembl` with search,
  similarity, substructure and activities. The piece missing is bulk: the full dump rather
  than one query at a time.
- **PubChem** (~119 M): public-domain bulk SDF over FTP plus PUG REST. The widest net, the
  dirtiest: mixtures, salts, wrong structures, no purchasability.
- **ZINC22** (billions, by tranche): purchasable and make-on-demand, sliced by heavy-atom
  count and logP, which is what makes a subset downloadable without the whole thing. Free.
  The natural default for structure-based screening. **Probed 2026-12-13, no key, no login:**
  - `POST https://cartblanche22.docking.org/substances.txt -F zinc_ids=@ids.txt
    -F output_fields=zinc_id,smiles,catalogs,tranche_name` → `{"task":"<uuid>"}`, then
    `GET https://cartblanche.docking.org/search/saveResult/<uuid>.txt` until it stops saying
    `{"status":"PROGRESS"}`. Every CartBlanche call works this way: submit, poll. The result
    is TSV with a header (`tranche zincid SMILES`), so a reader is twenty lines.
  - `POST /substance/random.txt -F count=N -F subset=lead-like` returns a random sample —
    the cheapest way to size a pipeline, and it answered in under a second here.
  - `POST /smiles.txt -F smiles=@q.smi -F dist=4 -F adist=4` is the similarity search.
    It accepted the query and returned a task, but the task was still empty minutes later,
    twice, including for a molecule copied out of ZINC22 itself — so **search is not
    something to build on until it is seen to answer**. Lookup and random sampling are.
  - Bulk is plain HTTPS: `https://files.docking.org/zinc22/zinc-22<a–z>/H<nn>/H<nn>P<nnn>/`
    holds per-tranche `.smi.gz`, generation by generation (`g` is "ZINC20 in stock", `n` is
    the largest). No API at all — a directory walk and a GET per tranche.
  - The licence there is the constraint that shapes the design: results derived from the
    files may be shared, but *"you may not redistribute major portions without the express
    written permission of John Irwin"*. So openmols downloads into the user's own library
    store and never re-hosts, and the store records where each tranche came from.
  - ZINC20's web interface now answers with a CAPTCHA, so nothing may be scraped from it;
    ZINC22 through the endpoints above is the only route.
- **Enamine REAL** (billions): make-on-demand, high synthesis success rate, free for academic
  use after registering and accepting the terms — so the download needs a place to record
  that the user accepted them, as the Rosetta licence gate already does.
- **Mcule, WuXi, ChemDiv and other catalogues**: in-stock compounds, i.e. what can be bought
  this month rather than made in eight weeks.
- **Benchmarks** (DUD-E, LIT-PCBA, and property-matched decoys): not for finding hits, but
  the only way to know whether a screening protocol here retrieves anything at all.

Design, in the order the decisions bind:
- **Not in the project folder.** A million SMILES is tens of megabytes; a billion is tens of
  gigabytes and must not be copied per project. One **library store** beside the projects
  directory, with projects holding *selections*: a named subset, as ids plus the filters that
  produced it, so a campaign records what it screened without duplicating it.
- **SMILES in, 3D later.** Store canonical SMILES and the catalogue id, nothing more.
  Conformers are generated during preparation, in the container, and thrown away. Storing 3D
  for a library is a hundredfold storage cost for work that is cheap to redo.
- **Dedup on InChIKey**, with the tautomer and salt handling written down, because the same
  compound arrives from four catalogues under four ids and a hit list that counts it four
  times is worse than useless.
- **Filters at ingestion, recorded with the selection**: heavy atoms, logP, rotatable bonds,
  Veber/Ro5 where it applies, PAINS and reactive-group removal. Every filter is a scientific
  choice and belongs next to the result, not in a shell history.
- **Provenance per molecule**, the same discipline as structures: catalogue, id, retrieval
  date. A screening hit nobody can trace back to a purchasable catalogue entry is not a hit.
- **Paced and polite**: rate limits, resumable downloads, checksum per tranche. A tranche
  fetch that cannot be resumed is a tranche fetch that fails.

### B — AutoDock-GPU *(built 2026-12-13)*

`Engine::AutoDockGpu` beside Vina and AutoDock4, in `openmols/autodock-gpu:1`
(`docker/autodock-gpu/Dockerfile`): AutoDock-GPU v1.6 built from source for Turing through
Hopper (`make DEVICE=CUDA NUMWI=128 TARGETS="75 80 86 89 90"`), on top of the same Meeko,
AutoGrid, RDKit and Open Babel the CPU image has, so one container still prepares and docks.
Nothing upstream publishes it on conda-forge or bioconda; it is compiled in a first stage and
only the binary is kept. 1.94 GB.
- It reads the `.fld`/`.map` grids `autogrid4` already writes, so **the preparation half did
  not change**: the receptor command gained `-g` for the new engine, and the final line became
  `autodock_gpu_128wi --ffile rec.maps.fld --lfile ligand.pdbqt --nrun N --heuristics 0
  --nev E --resnam lig`. `--heuristics 0` so the evaluations asked for are the evaluations
  run — left on, it picks its own number and a run is not comparable with an AutoDock4 one.
- It writes AutoDock4's DLG, pose for pose: **`parse_dlg` reads it unchanged**, verified on a
  real run against the α-synuclein fibril (5 poses, −7.18 to −6.75 kcal/mol, all inside the box).
- **Measured here** (α-synuclein fibril receptor, 14,808 atoms; 56-atom ligand; 22 Å box;
  5 runs × 10⁶ evaluations; and an MD run holding the same GPU throughout):

  | step | CPU (AutoDock4) | GPU (AutoDock-GPU) |
  |---|---|---|
  | receptor + ligand preparation | 10 s | 10 s (same code) |
  | `autogrid4` maps | 10 s | 10 s (same code) |
  | the docking itself | 21 s | **0.45 s** (1.5 s including setup) |

  So ~46× on the step that was the whole cost, and **preparation is now the bottleneck,
  exactly as predicted** — 20 s of CPU around 0.45 s of GPU. In a screen the grids are paid
  once and the per-ligand cost is Meeko plus RDKit, which is why the screening job must be a
  sharded pipeline rather than a loop.
- **The grid box is the limit, not the GPU.** AutoGrid maps the whole box before docking
  starts and its cost grows with the cube of the side: the 22 Å box takes 10 s, and a 60 Å box
  on the same receptor is 160 points a side and AutoGrid's own estimate was **1 h 24 m per
  atom type** (eight of them). The dialog now warns above 30 Å and says to search a whole
  surface with Vina instead. A fibril surface therefore needs a *campaign of sites*, not one
  big box — which is the ensemble-pockets list (P-E) feeding the screen.
- **Not on the GPU yet, and it says so:** covalent docking (AutoDock-GPU has `--flexres`, but
  it has not been tested here) and scoring or minimising a pose as it stands. Both refuse with
  a message naming the engine to use instead, rather than silently doing something else.
- No CPU fallback, unlike MD: `ToolImage::gpu_only` marks it, and a job refuses up front with
  `gpu::detect`'s reason instead of starting a container that can only fail. The engine is
  offered in the dialog only where Docker can reach the GPU.
- Vina has no upstream GPU build. Vina-GPU 2.x and QuickVina-W are community forks with their
  own scoring behaviour; they must not sit behind the same button as Vina as though the
  numbers were comparable.
- The GPU is one device. An MD run holds it for days (job 10 did throughout this build, and
  the docking still took 0.45 s), so GPU docking and GPU MD contend; the dialog says so.

Still to do: batch mode. `--filelist` docks many ligands in one invocation against one `.fld`,
which is the form a screen needs — one job, one grid, thousands of ligands — and it is a
different job kind from "dock this molecule", not a bigger version of it.

### C — The pipeline, and what it can honestly claim

Shard → prepare → dock → rescore the top fraction → cluster by scaffold → human review.
- A docking score ranks poses, not affinities. At a million compounds the top of the list is
  enriched in artefacts as well as binders, which is why the top fraction gets rescored
  (Rosetta, or MM-GBSA, or free energies via the OpenFE section) and why a hit list must show
  the rank, the score, the filters, and the cluster it represents — never a single number.
- Known enrichment on a benchmark is the only evidence that a protocol works. Screening
  before measuring retrieval on DUD-E or LIT-PCBA produces a ranked list of unknown value.
- **For this project specifically:** you do not screen whole ATTECs. The library screen is for
  the *fibril-binding warhead* against a surface site; the autophagy end comes from known LIR
  chemotypes and deposited LC3 complexes; the linker is enumerated, and whether a pair closes
  is the tether search's question (P5), not docking's. A campaign that docks bifunctional
  molecules whole is asking the wrong question at a million times the cost.

### Order of work
AutoDock-GPU first — it is contained, it reuses the existing grid path, and nothing else is
worth doing until a million poses is hours instead of months. Then ingestion, smallest source
first (ChEMBL bulk, which is already half-built, then PubChem, then ZINC22 tranches, then
Enamine behind its licence gate), then the sharded pipeline, then benchmark retrieval before
any real campaign.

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

## What each structure is, and why it is here *(done)*

Placement provenance (P0 below) answers *who decided where this object is*. It says nothing
about *what the object is*, and until now nothing did: a project folder held `8a9l.pdb` and
a name, while the database it came from knew the title, the method, the resolution, the
protein in each chain and the paper, and a simulation knew its engine, force field and
conditions. All of it was thrown away at the download.

`project::metadata` keeps it, as a record per structure in a `structure_metadata` table
(created on opening an older project, so no migration). Three questions, deliberately
separate:
- **What is it?** `Kind` — experiment, assembly, prediction, simulation, docked pose, built
  here, derived, imported — and the title the source gave it. Only `experiment` and
  `assembly` count as measured; everything else is marked *a model, not an observation*
  wherever it is shown, since a predicted or simulated file looks exactly like a measured
  one.
- **Where did it come from?** `Origin`: database, accession, URL and the date of retrieval.
  The date matters: an entry can be revised, and the record says when this copy was taken,
  never "today".
- **Why is it here?** The one thing no database can answer, and the first thing forgotten.
  `fetch_pdb` and `fetch_alphafold` take a `purpose`; `set_structure_purpose` records one
  later. It is never invented: a structure with none reads *"not recorded"*.

`facts` is an ordered label/value list rather than a struct of known fields, because each
source has its own vocabulary — a resolution for a crystal, a pLDDT for a prediction, a
thermostat for a run — and a common schema would either lose most of it or sit empty.

Captured where a structure enters: `fetch_pdb` (RCSB entry plus the chains' UniProt
proteins through SIFTS, in the same off-thread step, best-effort so a download never fails
for want of metadata), `fetch_alphafold` (mean pLDDT in words as well as a number),
`run_md` and *Frames so far* (the run spec *and* the build job's system spec: engine, force
field, water, salt, pH, box, membrane, temperature, time step, length, frames), the
assembly picker, AutoDock/Vina, Rosetta, pyKVFinder, and `export_pose`, which writes the
whole record into the file as `REMARK` lines — the exported copy is the one most likely to
be read by someone with no access to the project.
- Shown in the Project tab: every row names its kind, and an **i** button opens the record
  underneath, with the model mark in amber and the purpose last.
- Assistant tools: `structure_metadata` (one structure or all of them),
  `set_structure_purpose`, `refresh_metadata` (fetches what was never kept; for a file
  downloaded by hand, whose source is a path on a disk, `pdb_id` or `accession` says which
  entry it holds). `get_project_overview` now lists each structure's kind and purpose.
- A structure that predates all this still reads honestly: `Metadata::from_source` maps the
  `source` string to at least the right kind, and an unknown `scheme:rest` reads as *built
  here by scheme*, not as a file from outside.
- *Backfilled on the α-syn project: 32 structures, 16 refreshed from RCSB, 17 given a
  purpose. The other 15 are left saying "not recorded" rather than guessed at.*
- **Not yet:** typing a purpose in the UI (it is assistant-only), facts for a model built
  outside the app (only the purpose carries them), and no equivalent record for jobs,
  views or notes.

## Placing objects meaningfully *(planned; only the bottom two tiers exist)*

Every structure arrives in its own coordinates, which say nothing about where it sits
relative to anything else: two crystal structures interpenetrate at the origin, an MD
system written in a box sits hundreds of ångström away. **Tidy** (`crates/app/src/tidy.rs`,
`Viewer::tidy_scene`) lays objects out in a grid so they can all be seen. That answers
"I cannot see anything"; it does not answer "where does this sit". These are the tiers
that do, strongest first. The rule throughout: *a placement is only as good as its source,
and the scene must say what the source was.*

### C — Where in the cell: localisation databases *(mostly not started; the data is already fetched)*
The tiers below all answer *where is A relative to B*. A localisation database answers a
question one scale up — *which compartment is A in* — and that is why none of them places
anything on its own: a compartment is set membership, not a position. The cytosol has no
frame; a cytosolic protein has no x, y, z to look up, because it diffuses. What these
databases do give is **constraints, a frame when a membrane is involved, and a sanity
check on the scene**, and that is worth having.

What is available, and what each is actually good for:
- **UniProt `cc_subcellular_location`** — the compartment, with evidence codes, free, and
  **already in the app**: `sources::uniprot::{locations_of, compartment, share_compartment}`,
  fetched for STRING networks and used to grey out partners that share no compartment
  (`network_view.rs`, `string.rs`). Nothing new to fetch; it simply is not read by the viewer.
- **UniProt `ft_transmem` / `ft_topo_dom` and `ft_lipid`** — which span crosses a bilayer
  and which side faces the cytosol, and what lipid anchor a protein carries (GPI,
  palmitoyl, myristoyl, prenyl, or LC3's PE). An anchor is a *tether with a known length to
  a surface*, which is exactly the kind of constraint tier P5 can already consume.
- **OPM, PDBTM, MemProtMD** — the only ones that hand over geometry: a bilayer normal, the
  hydrophobic thickness, and each atom's depth for a deposited membrane structure. Real
  coordinates, measured, so a membrane protein can be placed in a bilayer at tier P1
  strength rather than guessed.
- **Human Protein Atlas** (`subcellular_location.tsv`) — immunofluorescence, with a
  reliability tier (enhanced / supported / approved / uncertain) and single-cell variation.
  Human, cell lines, ~200 nm resolution: good for "is this annotation trustworthy", useless
  for coordinates.
- **COMPARTMENTS** (Jensen lab) — UniProt, HPA and text mining unified into one confidence
  score, all species, bulk download. The right source for breadth; includes text-mined
  claims, so the score has to travel with it.
- **PaxDb / HPA abundance** — copy numbers per cell. Not placement, but it answers whether
  two proteins meet often enough for a placement to mean anything.

What this buys, in order of how much it is worth:
1. **A compartment per object in the scene, shown and checked.** Each structure already
   maps to UniProt chain by chain through SIFTS, so the label is nearly free. Two objects
   annotated to different compartments should say so, because a figure that puts a
   lysosomal enzyme beside a nuclear receptor is wrong before any coordinate is computed.
   Provenance for it is the evidence code, not the label alone.
2. **A membrane as a real object with a frame.** Once there is a bilayer in the scene with
   a normal and a thickness, a lipid-anchored protein has an orientation and a standoff,
   and everything else gains a half-space it may not enter.
3. **The ATTEC case, which is the point here.** LC3-II is not a free protein: it is
   conjugated to phosphatidylethanolamine at Gly120 and sits on the autophagosome
   membrane, LIR groove facing the cytosol. Add that and the tether envelope stops being
   permissive — a pose is feasible only if the receiving groove faces away from the
   bilayer, the bilayer does not cut through the fibril, and the PE anchor still reaches.
   This is the same missing constraint P5 already flags as "the groove as a direction, not
   a point", arriving from the annotation rather than from geometry.
4. **Compartment as a docking and network filter.** Already true for networks; not yet for
   placement jobs.

Honest limits: an annotation is per protein, not per conformer or per state — nothing in
UniProt says where an *aggregated* α-synuclein fibril is, and the cytosolic label of the
monomer is not evidence about the fibril; many annotations are inferred (IEA) or
text-mined; multi-localising proteins get several labels with no way to choose; and
compartment agreement is necessary for an interaction, never sufficient. So the label
belongs beside an object as context with its evidence code, and must never itself move
anything — except through a membrane frame, which is measured geometry.

### P0 — Provenance on every object *(done)*
`crates/app/src/placement.rs`: a `Placement { source, evidence, score }` per entity,
written by whatever moved it, shown in the object bar (with a `model` mark when the
position is not experimental), saved with the view, and written into exported poses as
`REMARK placement:` lines. A view saved before placements existed reads as "as deposited"
rather than failing. `placement::from_source` maps a project structure's `source` string
to a placement, so anything added from the project is labelled without the caller doing
anything: `assembly:` is experiment, `frodock:`/`rosetta:`/`autodock:` are docked,
`superpose:` is superposed, `tether:` is a reach search, `md:` is a file (an MD frame is a
model of a molecule, but nothing *placed* it — placement provenance answers only "who
decided where this is").
`source` is one of: `file` (as deposited), `assembly` (symmetry operators), `template`
(homology transfer, P2, unused until it exists), `superposed` (onto another object here),
`docked` (FRODOCK/Rosetta, with rank), `tethered` (linker-reach search), `heuristic`
(brought into contact), `manual` (posed by hand), `tidied`. Only the first three count as
measured. Without this, a docked guess and a cryo-EM assembly are indistinguishable a
month later, and that is how a figure becomes a claim nobody can trace.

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

### P5 — Tether-constrained placement *(done, first cut; verified on the fibril and LC3)*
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

**Built** as `molecule::tether` (the search; no dependencies, no container) and the
assistant tool `place_by_tether` (`crates/app/src/tether_tools.rs`). Select the receiving
groove on the partner and either the warhead's site on the target or `sites=cavities` to
try every detected pocket; it reports per site whether the partner fits, the clashes, the
span, the contacts and the shortest linker that site would need, and places the partner at
the best one with a `tethered` placement. Deterministic: same seed, same answer.
- Two stages: a coarse search against a 1 Å voxel mask of the target (one byte a voxel:
  clashing, touching, clear) on every third partner atom, then the winning pose polished
  against the atoms themselves, so nothing reported rests on the quantisation. A pose is
  abandoned once it is past a clash cap, which is most of the speed.
- *Measured on the 8-layer fibril (8,104 heavy atoms) against LC3 (1,086): **94,000
  poses/s** in release, 3 sites with their linker-squeeze passes in 1.0 s. Debug is 20×
  slower; the mask itself is a 4× gain at equal optimisation.*
- **What it found, and the warning in it:** every site tried on the 8-layer fibril admits
  LC3 on a 10–15 Å linker, the centre of the filament included — because an 8-layer stub is
  only ~38 Å long, so nothing on it is deeply buried. A real fibril is microns long. Site
  feasibility from a stub is therefore optimistic everywhere except at its ends: envelope
  work needs a longer assembly, and the discriminating cases are short linkers, recessed
  grooves, and the orientation of the receiving groove, which this first cut scores only
  through contacts.
- **Not yet:** the receiving groove as a direction rather than a point (an LIR groove has a
  mouth, and a pose that buries it is useless); the linker modelled as a chain rather than
  a straight span; a dialog — this is assistant-driven only.

### P6 — Complex prediction *(not started; external)*
AlphaFold-Multimer, Boltz or RoseTTAFold3 for the complex itself. The strongest answer for
a pair that really does bind, and the heaviest: a container, weights, a GPU and minutes to
hours. Worth it for a genuine partner; wasted on a bifunctional molecule's two ends, which
is tier P5's job. Noted in the Rosetta section as Foundry, still unused.

### P7 — Brought into contact *(done)*
`molecule::complex::bring_together`: turn partner 2 so a chosen patch faces partner 1's,
leave a gap. A starting pose for docking, worthless as a claim, and labelled `heuristic`.

### P8 — Tidied *(done; renamed)*
**Tidy**: a grid, cells sized by the largest object, attached results travelling with
their protein, one undo step, the camera refitted. Says nothing about biology, and is not
named as though it does: **Arrange** was renamed **Tidy** (`crates/app/src/tidy.rs`,
`Viewer::tidy_scene`, assistant tool `tidy_scene`), and what it moves is marked `tidied`.

### Order of work
P0 (provenance) and P5 (tether search) are done. Next: P2 (template transfer, the general
win), then P3 (restraint entry), then P6 (prediction) when a real complex needs it. Within
P5, the groove's direction and a longer fibril assembly come before anything else, since
without them the envelope says yes too often. Tier C's first step — the compartment label
per object, from data the app already fetches — is the cheapest thing on this list and can
go in beside any of them; its membrane frame is what finally constrains the ATTEC envelope,
so it belongs with P5's unfinished half rather than after it.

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

## Machine learning: properties, scoring, and generated molecules *(planned, not started)*

Three different things get called ML here, and they fail in different ways, so they are kept
apart: **predicting a property** of a molecule that exists, **rescoring a pose** that docking
produced, and **generating a molecule** that does not exist yet. One thing is common to all
three and is the whole design problem: a model returns a number for any input, including
inputs nothing like its training set, and openmols must never show that number as if it were
a measurement. The assistant in `crates/llm` is not this section — a language model's prose
about solubility and a solubility model's prediction must never look alike on screen.

### A — ADME and tox prediction

The gap this fills: today a molecule in a project has structure, a score, and nothing about
whether it could ever be a drug. Docking a billion compounds is pointless if the hits cannot
cross a membrane.

- **Start with what needs no ML at all.** RDKit already computes TPSA, cLogP, molecular
  weight, rotatable bonds, HBD/HBA, aromatic rings, QED and the SA score, and from those,
  Lipinski, Veber, Ghose and PAINS/reactive-group flags. These are rules and descriptors, not
  predictions; they are free, deterministic, and explain most of what a medicinal chemist
  wants at a glance. They belong in the molecule panel before any model does.
- **ADMET-AI** (Swanson et al., Chemprop-RDKit multitask over the TDC ADMET group; check the
  licence at the pinned version) is the pragmatic open model set: ~40 endpoints in one pass —
  aqueous solubility, lipophilicity, Caco-2 and PAMPA permeability, plasma protein binding,
  microsomal clearance and half-life, CYP1A2/2C9/2C19/2D6/3A4 inhibition and substrate, hERG,
  Ames, DILI, BBB penetration, bioavailability, volume of distribution, clearance. Fast in
  batch, which matters: a screening campaign filters on these, not one molecule at a time.
- **Others worth a line**: `pkasolver` for pKa (ionisation changes everything downstream and
  the rule calculators ignore it); **OPERA** (US EPA, public domain, QSAR models built for
  regulatory use, with applicability domain and a documented QMRF per endpoint) where a number
  has to survive a regulator rather than a meeting; **Chemprop** itself where a project has
  its own assay data and should train on it rather than borrow someone's average. **SwissADME
  is web-only** and its terms do not allow automated use: it can be linked to, never called.
- **Applicability domain is not optional, it is the feature.** ADMET-AI reports the nearest
  neighbour Tanimoto to its training set; whatever model is used must report something
  equivalent, and it goes *beside every number*, not in a tooltip. Below roughly 0.4 the
  prediction is a guess with a decimal point, and the UI should say so in words.
  **For this project this is the honest headline: an ATTEC is a bifunctional molecule far
  outside Ro5 space, and every ADME model here is trained on small drug-like molecules.**
  Predicted permeability for a 900 Da bivalent compound is not evidence of anything. PROTAC
  and molecular-glue literature says the same: beyond-Ro5 permeability is governed by
  conformational chameleonicity, which none of these models see. The app must print that
  caveat on the panel, not bury it in a roadmap.
- **Image and crate**: `docker/mlprops` (RDKit, Chemprop, ADMET-AI, weights pinned by version
  and checksum), `jobs::mlprops` with a TSV of SMILES in and a TSV of predictions plus domain
  distances out — a batch interface from the start, because the screening pipeline is the main
  caller and the single-molecule panel is just a batch of one.
- **Storage**: predictions are facts on the molecule's record, reusing the `project::Metadata`
  discipline already built — but with the model, its version and the weights hash in the
  origin, and the kind marked as predicted. `Kind::Prediction` exists for structures; the
  same distinction has to hold for numbers. A prediction and a ChEMBL-measured value may sit
  in the same table, never in the same column.

### B — Scoring and rescoring poses

Docking's own score is the weakest link in the chain the app already has. Options, in order of
how contained they are:

- **GNINA** (GPL-2.0, published image, CUDA): Vina-compatible docking with a CNN rescoring
  step, usable purely as a rescorer over poses AutoDock already produced. The most contained
  win: same inputs, same pose files, one more job kind. Reports a CNN score and CNN affinity
  alongside the empirical score, which is exactly the "never one number" rule.
- **RTMScore, KarmaDock** and similar graph rescorers: better benchmark enrichment, weaker
  provenance (academic licences, less packaging). Later, if at all.
- **Boltz-2** (MIT, 2025): co-folding *and* binding affinity prediction in one model — the
  most interesting recent development, and a different proposition from rescoring, since it
  needs no pose. Worth a tier of its own, with one caution measured rather than assumed: the
  8 GB on this laptop's 4070 is a real limit for co-folding anything large, and a fibril plus
  ligand is large.
- **DiffDock-L** (MIT) generates poses rather than scoring them. Interesting for blind pose
  prediction, dangerous as a default: a confident pose with no energy function behind it is
  the easiest kind of wrong result to believe.
- **What must be said with all of them**: ML rescoring improves *enrichment on benchmarks*. It
  does not make a score an affinity, and nearly every one of these models was trained on
  PDBbind-style globular pockets with drug-like ligands. **An amyloid fibril surface is out of
  domain for all of them.** So the benchmark requirement from the screening section applies
  doubly: retrieval measured on this target class, or the ranking means nothing.

### C — Generative models

Generation is the cheapest step in discovery and the least valuable on its own; evaluation is
the bottleneck, and a model that proposes ten thousand molecules has produced ten thousand
hypotheses and zero compounds. So the plan is deliberately narrow: **generate only where the
question is already geometric and constrained**, which here means linkers.

- **Linker design is the ATTEC problem, exactly.** Two ends are fixed — a fibril-binding
  warhead and an LC3-binding ligand, each in a pose — and the question is what connects them
  such that both can bind at once. That is what the tether search (P5) answers with distance
  envelopes today, and what a linker generator answers with molecules.
  - **DiffLinker** (Igashov et al.; 3D diffusion over linkers, conditioned on the anchor
    fragments and optionally the pocket) takes precisely the input the app already has: two
    posed fragments and the protein around them. This is the first generative model to build.
  - **REINVENT 4** (AstraZeneca, Apache-2.0) includes **LinkINVENT** for the same task in 2D
    plus scaffold decoration and de novo modes, driven by a scoring function the user composes
    — which is where the ADME models from A and the docking scores from B become the reward.
- **Structure-based 3D generation in a pocket** (Pocket2Mol, TargetDiff, ResGen): the
  "grow a molecule in this cavity" button. It pairs with the cavity work (M5/M8) and the
  in-pocket building section, but its output is notoriously unsynthesisable, so it stays
  behind the synthesis filter below.
- **Synthesis accessibility is the gate, not a note.** Everything generated passes SA score and
  then real retrosynthesis — **AiZynthFinder** (MIT) — before it is allowed into a selection.
  Synthesis-aware generation over purchasable space (**SyntheMol**-style, generating within
  Enamine REAL reactions) sidesteps the problem entirely and may be the better default once
  the library store exists.
- **Provenance for molecules that were never in a catalogue.** A generated molecule has no
  ZINC id and no supplier. The library store needs a `generated` origin carrying the model,
  its version, the weights hash, the seed, the anchors or pocket it was conditioned on, and
  the run that made it — and generated molecules must never be silently mixed into a
  catalogue selection, because the whole value of a catalogue selection is that it can be
  bought.

### D — The plumbing all of it needs first

- **Weights are not code.** They are large, versioned separately from the software, and often
  licensed non-commercially. They live in a model cache beside the library store (never in a
  project), downloaded once, checksummed, with a licence gate for the ones that need it —
  the Rosetta gate already built is the pattern.
- **One image per model, pinned.** Tempting to build a single "ML" image; wrong, because the
  reproducibility unit is model + weights + dependency set, and they move independently.
- **A prediction record**, the same shape as a job record: model, version, weights hash, input
  hash, date, and the applicability-domain figure. A number on screen that cannot be traced
  back to the run that produced it is a liability, not a result.
- **Active learning is the highest-value ML item here, and it is barely a model.** A billion
  compounds cannot be docked on a laptop, ever. Docking a random million, training a cheap
  surrogate (a fingerprint model, or Chemprop) on those scores, predicting the rest, and
  docking only the predicted top — the Deep Docking idea — turns 10⁹ dockings into ~10⁶ with
  most of the enrichment retained. It is the difference between a screening feature that
  exists on this hardware and one that does not, and it needs no pretrained weights at all:
  it trains on the campaign's own numbers. The surrogate's honest output is a *probability of
  being worth docking*, and the panel should show how much of the library was skipped.
- **The GPU is still one device.** MD, GPU docking, co-folding and generation all want it; the
  jobs panel has to show the queue rather than let four jobs discover each other at runtime.
- **What not to build**: a model zoo, a training UI, or anything that emits a number without a
  domain estimate beside it. Three well-chosen models with honest error bars beat thirty.

### Order of work
RDKit rules and descriptors in the molecule panel first — free, and most of the value. Then
ADMET-AI in batch, with the applicability-domain figure wired through to the UI from day one.
Then GNINA rescoring, since it reuses the pose files the docking path already writes. Then
active learning, once the library store from the screening section exists, because that is
what makes screening possible here at all. Then DiffLinker, tied to the tether search rather
than offered as a general molecule generator. Boltz-2 and 3D pocket generation last, and only
after something on this machine has measured what they cost.

---

## The clinical side *(horizon; nothing started, and much of it deliberately out of scope)*

With the sections above, openmols covers discovery end to end: find the target, see it, find
the site, build and buy molecules, dock and score them, simulate them, predict their
properties, compute free energies. The next frontier is what happens to a molecule after it
works in a dish — and it is a different discipline, with different failure modes and, above
all, different rules about data. This section exists so the arc is written down and so the
boundaries are set *before* anything is built against them.

### What openmols can honestly hold

- **The landscape.** `clinicaltrials.gov` has a public JSON API (v2, no key) and the WHO ICTRP
  and the EU CTIS cover the rest: what has been tried against this target or indication, in
  what phase, with which endpoints, and what stopped. For α-synuclein this is directly useful
  — the antibody trials (prasinezumab, cinpanemab) and their endpoint choices are the prior
  art that any new programme argues against. This is a `sources::trials` module and a panel;
  it is the same shape as the STRING and ChEMBL work already done.
- **The safety and label record.** openFDA (FAERS adverse events, labels, recalls) and
  DailyMed give what is known about drugs that hit the same target or pathway. Also the one
  place where the target itself gets judged: expression across tissues (HPA, GTEx — already
  fetched for the localisation tier) is the first read on what inhibiting it will break.
- **The dose rationale.** PK/PD is ODEs, not magic: a compartmental model, allometric scaling
  from preclinical species, a first-in-human starting dose from NOAEL/MABEL as the regulatory
  guidance defines it, and a simulated exposure against the exposure the pharmacology needs.
  Open implementations exist in R (`mrgsolve`, `nlmixr2`, `PKPDsim`); a small solver could also
  live in Rust, since the model is a handful of compartments. This is the honest bridge from
  the preclinical numbers the app already computes to a clinical hypothesis.
- **Endpoints and biomarkers, written down and argued.** For a synucleinopathy programme that
  means MDS-UPDRS and its known insensitivity, DaTscan, CSF and skin α-synuclein seed
  amplification assays, and the plain fact that a target-engagement biomarker for an
  autophagy-based mechanism barely exists. A project should be able to state its endpoint, its
  biomarker, and what each would and would not prove — as text with provenance, like every
  other claim in a project.
- **Documents as drafts.** An Investigator's Brochure outline or an IND module skeleton
  assembled from what the project actually contains, clearly marked as a draft, is a real
  convenience. A document that *looks* regulatory and was written by a language model is a
  hazard, so the marking is not cosmetic.

### What it must not pretend to be

- **No patient data. None.** openmols is a desktop app with a SQLite file in a folder. It is
  not an EDC, a CTMS, an eTMF or a safety database, and it has no validation package, no audit
  trail to 21 CFR Part 11, no access control, no data residency story. Putting identifiable
  patient data into it would be a compliance incident, not a feature. If a user needs those
  systems they need validated ones, and the app should say so plainly rather than offer a
  table that looks close enough.
- **No regulatory claims.** Nothing in openmols is GxP, nothing it computes is a validated
  method, and no output of it is a submission. Predicted tox is not preclinical tox; a
  simulated exposure is not a PK study.
- **No clinical advice.** A trial landscape is public-record reading. Choosing an endpoint for
  a real protocol is a clinician-and-regulator decision, and the app's role is to lay out the
  evidence, not to recommend.

### Order of work, when it comes
Trial and label search first — public APIs, read-only, the same pattern as the sources already
built, and immediately useful while everything above is still discovery. Then the target-safety
read from expression data, which shares the localisation work. Then PK/PD simulation, which is
the first piece with real modelling in it. Documents last, and only with the draft marking
built before the drafting.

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
