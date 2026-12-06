"""All-atom MD systems for openmols: proteins, ligands, water, ions, membranes.

    python md_build.py spec.json

Proteins are repaired with PDBFixer, protonated (OpenMM's rules or PROPKA),
ligands parameterised with openmmforcefields (OpenFF, GAFF2 or Espaloma),
then the system is solvated (or embedded in a membrane), neutralised and
salted, minimised briefly as a check, and written for GROMACS (topol.top,
conf.gro) or OpenMM (system.xml, system.pdb). Every choice and assumption
goes to summary.json.
"""

import math
import os
import subprocess
import sys

from md_common import (
    OUTPUT_DIR, BuildError, Summary, count_topology, fix_protein, load_spec, run_main, safe, step,
)

import openmm as mm
import openmm.app as app
import openmm.unit as u

# Force-field files, tried in order: the first that loads is used and named
# in the summary, so a newer OpenMM or openmmforcefields is picked up.
PROTEIN_FF = {
    "charmm36m": [["charmm36_2024.xml"], ["charmm36.xml"]],
    "amber19sb": [["amber19-all.xml"], ["amber/protein.ff19SB.xml"]],
    "amber14sb": [["amber14-all.xml"]],
}
WATER_FF = {
    ("charmm36m", "tip3p_charmm"): [["charmm36_2024/water.xml"], ["charmm36/water.xml"]],
    ("charmm36m", "tip3p"): [["charmm36_2024/tip3p-pme-b.xml"], ["charmm36/tip3p-pme-b.xml"]],
    ("charmm36m", "tip4p_ew"): [["charmm36_2024/tip4pew.xml"], ["charmm36/tip4pew.xml"]],
    ("charmm36m", "spce"): [["charmm36_2024/spce.xml"], ["charmm36/spce.xml"]],
    ("amber19sb", "opc"): [["amber19/opc.xml"], ["amber/opc_standard.xml"]],
    ("amber19sb", "tip3p"): [["amber19/tip3p.xml"]],
    ("amber19sb", "tip4p_ew"): [["amber19/tip4pew.xml"]],
    ("amber19sb", "spce"): [["amber19/spce.xml"]],
    ("amber14sb", "tip3p"): [["amber14/tip3p.xml"]],
    ("amber14sb", "opc"): [["amber14/opc.xml"]],
    ("amber14sb", "tip4p_ew"): [["amber14/tip4pew.xml"]],
    ("amber14sb", "spce"): [["amber14/spce.xml"]],
}
# What Modeller.addSolvent calls each water.
# OPC is placed from TIP4P-Ew's box (same four sites); its force field then
# gives each water OPC's geometry and charges, and minimisation settles them.
SOLVENT_MODEL = {"tip3p": "tip3p", "tip3p_charmm": "tip3p", "opc": "tip4pew", "tip4p_ew": "tip4pew", "spce": "spce"}
# amber14-all and amber19-all already include Lipid17 and Lipid21; charmm36 its lipids.
LIPID_FF = {"amber19sb": [[]], "amber14sb": [[]], "charmm36m": [[]]}
NATIVE_WATER = {"charmm36m": "tip3p_charmm", "amber19sb": "opc", "amber14sb": "tip3p"}
SMALL_MOLECULE_FF = {"openff": "openff-2.2.0", "gaff2": "gaff-2.11", "espaloma": "espaloma-0.3.2"}
BOX = {"cubic": "cube", "dodecahedron": "dodecahedron", "octahedron": "octahedron"}
OPENMM_LIPIDS = {"POPC", "POPE", "DLPC", "DLPE", "DMPC", "DOPC", "DPPC"}


def first_loadable(options, what):
    for files in options:
        try:
            app.ForceField(*files)
            return files
        except Exception:  # noqa: BLE001 - try the next candidate
            continue
    raise BuildError(f"no force-field file for {what} could be loaded (tried {options})")


def propka_variants(fixed_pdb, topology, ph, summary, name):
    """Protonation states from PROPKA, as OpenMM residue variants."""
    out = fixed_pdb.replace(".pdb", ".pqr")
    cmd = ["pdb2pqr", "--ff", "AMBER", "--ffout", "AMBER", "--titration-state-method", "propka",
           "--with-ph", str(ph), "--keep-chain", fixed_pdb, out]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not os.path.exists(out):
        raise BuildError(f"PROPKA (pdb2pqr) failed on {name}: {result.stderr.strip()[-300:]}")
    states = {}
    for line in open(out):
        if line.startswith(("ATOM", "HETATM")):
            resname, chain, number = line[17:20].strip(), line[21].strip(), line[22:26].strip()
            states[(chain, number)] = resname
    variants, changed = [], []
    default = {"HIS": "HIE", "ASP": "ASP", "GLU": "GLU", "LYS": "LYS", "CYS": "CYS"}
    for res in topology.residues():
        state = states.get((res.chain.id, str(res.id).strip()))
        if res.name in ("HIS", "ASP", "GLU", "LYS", "CYS") and state in ("HID", "HIE", "HIP", "ASH", "GLH", "LYN", "CYX", "CYM"):
            variants.append(state)
            if state != default[res.name] and state not in ("CYX",):
                changed.append(f"{res.chain.id}:{res.name}{res.id}->{state}")
        else:
            variants.append(None)
    summary.note(f"{name}: PROPKA at pH {ph}: " + (", ".join(changed) if changed else "all titratable residues in their usual states"))
    return variants


def load_ligand(component, summary):
    """An OpenFF Molecule with hydrogens and bond orders, at the posed coordinates."""
    from openff.toolkit import Molecule
    from rdkit import Chem
    from rdkit.Chem import AllChem

    name, path, smiles = component["name"], component["file"], component.get("smiles")
    if path.lower().endswith(".sdf"):
        mol = Chem.MolFromMolFile(path, removeHs=False, sanitize=True)
        if mol is None:
            raise BuildError(f"{name}: RDKit cannot read {path}")
    else:
        if not smiles:
            raise BuildError(f"{name}: a PDB ligand needs its SMILES for the bond orders")
        mol = Chem.MolFromPDBFile(path, removeHs=False, sanitize=False)
        template = Chem.MolFromSmiles(smiles)
        if mol is None or template is None:
            raise BuildError(f"{name}: cannot read the ligand or its SMILES")
        heavy = Chem.RemoveHs(mol, sanitize=False)
        try:
            mol = AllChem.AssignBondOrdersFromTemplate(template, heavy)
        except Exception as e:  # noqa: BLE001
            raise BuildError(f"{name}: its atoms do not match the SMILES ({e}); the structure may be missing atoms") from e
        summary.note(f"{name}: bond orders taken from its SMILES; protonation as drawn there, not adjusted to pH")
    before = mol.GetNumAtoms()
    mol = Chem.AddHs(mol, addCoords=True)
    if mol.GetNumAtoms() > before:
        summary.note(f"{name}: added {mol.GetNumAtoms() - before} hydrogens")
    off = Molecule.from_rdkit(mol, allow_undefined_stereo=True, hydrogens_are_explicit=True)
    off.name = name
    charge = off.total_charge.m_as("elementary_charge") if hasattr(off.total_charge, "m_as") else float(off.total_charge)
    if abs(charge) > 0.01:
        summary.note(f"{name}: net charge {charge:+.0f}")
    return off


def ligand_residue_name(index, name):
    letters = "".join(c for c in name.upper() if c.isalnum())[:3]
    return letters if len(letters) == 3 and not letters.isdigit() else f"L{index:02d}"[:3]


def solute_charge(system, topology):
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    total = 0.0
    from md_common import ION_RESIDUES, WATER_RESIDUES
    for atom in topology.atoms():
        rname = atom.residue.name.strip()
        if rname.upper() in WATER_RESIDUES or rname in ION_RESIDUES or rname.upper() in ION_RESIDUES:
            continue
        q, _, _ = nb.getParticleParameters(atom.index)
        total += q.value_in_unit(u.elementary_charge)
    return round(total, 3)


def minimise(system, topology, positions, steps, summary):
    step(f"checking: {steps} steps of energy minimisation")
    integrator = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
    platform = mm.Platform.getPlatformByName("CPU")
    sim = app.Simulation(topology, system, integrator, platform)
    sim.context.setPositions(positions)
    mm.LocalEnergyMinimizer.minimize(sim.context, 10.0, steps)
    state = sim.context.getState(getEnergy=True, getForces=True, getPositions=True)
    energy = state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    forces = state.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
    biggest = float(max((f[0] ** 2 + f[1] ** 2 + f[2] ** 2) ** 0.5 for f in forces))
    summary.data["energy_kj"] = round(energy, 1)
    summary.data["max_force"] = round(biggest, 1)
    if not math.isfinite(energy) or energy > 0:
        raise BuildError(f"the minimised energy is {energy:.3g} kJ/mol: atoms overlap badly (check the inputs' placement)")
    if biggest > 1e4:
        summary.note(f"largest force after the check is {biggest:.0f} kJ/mol/nm: minimise longer before dynamics")
    return state.getPositions()


def add_position_restraints(top_path, skip):
    """Heavy-atom restraints for each solute molecule type (any residue not in
    `skip`: water, ions, lipids), under `#ifdef POSRES`."""
    lines = open(top_path).read().splitlines()
    out, current, atoms, residues, section = [], None, [], set(), None

    def flush():
        if current is not None and atoms and not residues <= skip:
            out.append("")
            out.append("#ifdef POSRES")
            out.append("[ position_restraints ]")
            out.append(";  ai  funct  fcx    fcy    fcz")
            for index in atoms:
                out.append(f"{index:6d}     1  1000   1000   1000")
            out.append("#endif")
            out.append("")

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("["):
            new_section = stripped.strip("[] ").lower()
            if new_section in ("moleculetype", "system"):
                flush()
                current, atoms, residues = None, [], set()
            section = new_section
        elif section == "moleculetype" and stripped and not stripped.startswith(";") and current is None:
            current = stripped.split()[0]
        elif section == "atoms" and stripped and not stripped.startswith(";"):
            parts = stripped.split()
            # nr type resnr residue atom cgnr charge mass
            if len(parts) >= 8:
                residues.add(parts[3])
                if float(parts[7]) > 1.5:
                    atoms.append(int(parts[0]))
        out.append(line)
    flush()
    with open(top_path, "w") as f:
        f.write("\n".join(out) + "\n")


EM_MDP = """; openmols: a short minimisation to check the system
integrator      = steep
emtol           = 1000.0
nsteps          = {steps}
cutoff-scheme   = Verlet
coulombtype     = PME
rcoulomb        = 1.2
rvdw            = 1.2
vdw-modifier    = {vdw_modifier}
rvdw-switch     = {rvdw_switch}
pbc             = xyz
"""


def write_gromacs(topology, forcefield, positions, spec, summary, skip):
    """AMBER-family systems: OpenMM's parameters, converted by ParmEd.

    The conversion is made from a system without constraints (GROMACS adds its
    own), and any force ParmEd cannot carry over stops the build: a topology
    missing terms would run, and be wrong.
    """
    import warnings

    import parmed

    step("writing GROMACS files")
    export = forcefield.createSystem(topology, nonbondedMethod=app.PME, nonbondedCutoff=1.2 * u.nanometer,
                                     constraints=None, rigidWater=False, removeCMMotion=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        structure = parmed.openmm.load_topology(topology, export, xyz=positions)
    lost = sorted({str(w.message) for w in caught if "Unsupported Force" in str(w.message) or "Unknown functional form" in str(w.message)})
    if lost:
        raise BuildError("these force-field terms cannot be written for GROMACS: " + "; ".join(lost) + ". Use the OpenMM engine for this force field")
    top = os.path.join(OUTPUT_DIR, "topol.top")
    gro = os.path.join(OUTPUT_DIR, "conf.gro")
    structure.save(top, overwrite=True)
    structure.save(gro, overwrite=True)
    # ParmEd keys CMAP types by atom type, so residue-specific grids (ff19SB) collapse into one.
    used = set()
    for force in export.getForces():
        if isinstance(force, mm.CMAPTorsionForce):
            used = {force.getTorsionParameters(i)[0] for i in range(force.getNumTorsions())}
    written = cmaptype_count(top)
    if len(used) > written:
        raise BuildError(f"the force field uses {len(used)} CMAP grids but only {written} survive conversion to GROMACS; "
                         "use the OpenMM engine for this force field (or ff14SB / CHARMM36m for GROMACS)")
    add_position_restraints(top, skip)
    charmm = spec["protein_ff"] == "charmm36m"
    with open(os.path.join(OUTPUT_DIR, "em.mdp"), "w") as f:
        f.write(EM_MDP.format(steps=max(spec["check_steps"], 50),
                              vdw_modifier="force-switch" if charmm else "potential-shift",
                              rvdw_switch="1.0" if charmm else "0"))
    for name in ("topol.top", "conf.gro", "em.mdp"):
        summary.file(f"{OUTPUT_DIR}/{name}")
    # grompp reads everything back: the strongest check that the files hold together.
    if shutil_which("gmx"):
        step("checking the GROMACS files with grompp")
        result = subprocess.run(["gmx", "grompp", "-f", "em.mdp", "-c", "conf.gro", "-p", "topol.top", "-o", "em.tpr", "-maxwarn", "1"],
                                cwd=OUTPUT_DIR, capture_output=True, text=True)
        if result.returncode != 0:
            tail = [l for l in result.stderr.splitlines() if l.strip()][-6:]
            raise BuildError("GROMACS cannot read the written topology: " + " | ".join(tail))
        summary.note("GROMACS grompp read the topology and coordinates")
    else:
        summary.note("GROMACS is not in this image, so grompp was not run on the files")


def cmaptype_count(top_path):
    count, section = 0, None
    for line in open(top_path):
        stripped = line.strip()
        if stripped.startswith("["):
            section = stripped.strip("[] ")
        elif section == "cmaptypes" and stripped and not stripped.startswith(";"):
            parts = stripped.split()
            if len(parts) >= 8 and parts[5] == "1":
                count += 1
    return count


def shutil_which(name):
    import shutil
    return shutil.which(name)


def write_openmm(topology, system, positions, summary):
    step("writing OpenMM files")
    with open(os.path.join(OUTPUT_DIR, "system.xml"), "w") as f:
        f.write(mm.XmlSerializer.serialize(system))
    with open(os.path.join(OUTPUT_DIR, "system.pdb"), "w") as f:
        app.PDBFile.writeFile(topology, positions, f, keepIds=True)
    summary.file(f"{OUTPUT_DIR}/system.xml")
    summary.file(f"{OUTPUT_DIR}/system.pdb")


HEAD_GROUP_NM = 2.2   # bilayer centre to phosphate, about, for PC/PE
GAP_NM = 0.4          # water left between a peripheral protein and the head groups


def build_membrane(modeller, forcefield, spec, summary, water):
    """Embed the solute in a one-lipid bilayer, or set it on one. Returns the Modeller."""
    m = spec["membrane"]
    lipids = m["lipids"]
    if m.get("anchor"):
        raise BuildError(
            "anchoring a protein to a lipid (LC3-II's Gly-PE link) needs parameters for that link, which are not in this "
            "version yet; build LC3 on the membrane without the anchor, or as LC3-I in water"
        )
    if len(lipids) != 1:
        raise BuildError("all-atom membranes are one lipid in this version; build mixed membranes in Martini 3")
    lipid = lipids[0][0].upper()
    if lipid not in OPENMM_LIPIDS:
        raise BuildError(f"{lipid} is not a lipid OpenMM can build ({', '.join(sorted(OPENMM_LIPIDS))})")
    positions = modeller.positions.value_in_unit(u.nanometer)
    xs, ys, zs = ([p[k] for p in positions] for k in range(3))
    width = max(max(xs) - min(xs), max(ys) - min(ys))
    pad = spec["padding_nm"]
    size = m.get("size_nm") or width + 2 * pad
    if size < width + 2:
        raise BuildError(f"a {size} nm membrane is too small for a {width:.1f} nm wide protein: give at least {width + 2:.0f} nm")
    if m.get("placement", "transmembrane") != "peripheral":
        summary.note("transmembrane: the protein is taken as already oriented along z with the membrane centre at z = 0 (as in OPM / PPM coordinates)")
        step(f"embedding in a {lipid} bilayer")
        modeller.addMembrane(forcefield, lipidType=lipid, membraneCenterZ=0 * u.nanometer,
                             minimumPadding=max(0.5, (size - width) / 2) * u.nanometer, positiveIon="Na+", negativeIon="Cl-",
                             ionicStrength=spec["salt_molar"] * u.molar, neutralize=True)
        return modeller
    return peripheral_membrane(modeller, forcefield, spec, summary, water, lipid, size)


def peripheral_membrane(solute, forcefield, spec, summary, water, lipid, size):
    """A protein resting on a bilayer. addMembrane relaxes lipids in the patch's
    own few-nm box, where a protein above the bilayer meets the periodic image of
    the lower leaflet; so the bilayer is built bare (around one placeholder ion),
    then the protein is set above it and the box is extended and filled."""
    step(f"building a bare {lipid} bilayer, {size:.1f} nm across")
    # A neutral placeholder with some size (addMembrane scales over the solute's extent).
    top = app.Topology()
    chain = top.addChain()
    for name, element in (("NA", app.element.sodium), ("CL", app.element.chlorine)):
        top.addAtom(name, element, top.addResidue(name, chain))
    bilayer = app.Modeller(top, [mm.Vec3(0, 0, 0), mm.Vec3(0.6, 0, 0)] * u.nanometer)
    bilayer.addMembrane(forcefield, lipidType=lipid, membraneCenterZ=0 * u.nanometer,
                        minimumPadding=max(0.5, (size - 0.6) / 2) * u.nanometer, positiveIon="Na+", negativeIon="Cl-",
                        ionicStrength=spec["salt_molar"] * u.molar, neutralize=False)
    placeholder = list(bilayer.topology.residues())[:2]
    bilayer.delete(placeholder)
    phosphorus = [bilayer.positions[a.index].value_in_unit(u.nanometer)[2]
                  for a in bilayer.topology.atoms() if a.element is not None and a.element.symbol == "P"]
    upper = [z for z in phosphorus if z > 0]
    lower = [z for z in phosphorus if z < 0]
    head_up = sum(upper) / len(upper)
    head_down = sum(lower) / len(lower)
    # The protein: centred over the lipids, its lowest atom GAP_NM above the upper phosphates.
    pos = solute.positions.value_in_unit(u.nanometer)
    mx = (min(p[0] for p in pos) + max(p[0] for p in pos)) / 2
    my = (min(p[1] for p in pos) + max(p[1] for p in pos)) / 2
    lipid_xy = [bilayer.positions[a.index].value_in_unit(u.nanometer) for a in bilayer.topology.atoms()
                if a.residue.name not in ("HOH", "NA", "CL")]
    lx = sum(p[0] for p in lipid_xy) / len(lipid_xy)
    ly = sum(p[1] for p in lipid_xy) / len(lipid_xy)
    shift = mm.Vec3(lx - mx, ly - my, head_up + GAP_NM - min(p[2] for p in pos))
    placed = [mm.Vec3(p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]) for p in pos]
    step("setting the protein on the bilayer")
    bilayer.add(solute.topology, placed * u.nanometer)
    # Clear water and ions it overlaps.
    import numpy as np

    protein_xyz = np.array(placed)
    clash = []
    for res in bilayer.topology.residues():
        if res.name in ("HOH", "NA", "CL"):
            xyz = np.array([bilayer.positions[a.index].value_in_unit(u.nanometer) for a in res.atoms()])
            d = np.min(np.linalg.norm(protein_xyz[None, :, :] - xyz[:, None, :], axis=2))
            if d < 0.25:
                clash.append(res)
    bilayer.delete(clash)
    # Extend the box upward to hold the protein plus padding, then fill the new space.
    all_z = [p[2] for p in bilayer.positions.value_in_unit(u.nanometer)]
    height = (max(p[2] for p in placed) + spec["padding_nm"]) - min(all_z)
    a, b, _ = bilayer.topology.getPeriodicBoxVectors().value_in_unit(u.nanometer)
    bilayer.topology.setPeriodicBoxVectors((a, b, mm.Vec3(0, 0, height)) * u.nanometer)
    before = {r.index for r in bilayer.topology.residues()}
    step("filling the extended box with water and ions")
    bilayer.addSolvent(forcefield, model=SOLVENT_MODEL[water], ionicStrength=spec["salt_molar"] * u.molar,
                       neutralize=True, positiveIon="Na+", negativeIon="Cl-")
    # New water may have found voids among the lipid tails: keep it out of the bilayer.
    inside = []
    for res in bilayer.topology.residues():
        if res.index not in before and res.name == "HOH":
            z = bilayer.positions[next(res.atoms()).index].value_in_unit(u.nanometer)[2]
            if head_down < z < head_up:
                inside.append(res)
    bilayer.delete(inside)
    across = bilayer.topology.getPeriodicBoxVectors().value_in_unit(u.nanometer)
    summary.note(
        f"peripheral: the protein rests {GAP_NM} nm above the {lipid} phosphates in its input orientation, over a "
        f"{across[0][0]:.1f} x {across[1][1]:.1f} nm patch (asked for {size:.1f}; OpenMM tiles whole patches); {len(clash)} overlapping waters removed, {len(inside)} new waters kept out of the bilayer. "
        "Its orientation on the membrane is a guess unless the input was placed (e.g. by PPM)"
    )
    return bilayer


# CHARMM's names for the protonation states PROPKA reports.
CHARMM_STATES = {"HID": "HSD", "HIE": "HSE", "HIP": "HSP", "ASH": "ASPP", "GLH": "GLUP", "LYN": "LSN"}
CHARMM_GMX_FF = os.environ.get("CHARMM_GMX_FF", "charmm36-jul2022")


def gmx(args, cwd, stdin=None, what=None):
    result = subprocess.run(["gmx", *args], cwd=cwd, input=stdin, capture_output=True, text=True)
    if result.returncode != 0:
        tail = [l for l in (result.stderr or "").splitlines() if l.strip()][-8:]
        raise BuildError(f"GROMACS {what or args[0]} failed: " + " | ".join(tail))
    return result


def build_charmm_gromacs(spec, summary):
    """CHARMM36m for GROMACS, the way GROMACS users build it: pdb2gmx with the
    official CHARMM36 port, then editconf, solvate and genion. OpenMM's CHARMM
    terms (force switch, NBFIX, impropers) do not survive conversion."""
    if not shutil_which("gmx"):
        raise BuildError("CHARMM36m for GROMACS needs the GROMACS tools, which this image lacks")
    if any(c["kind"] == "ligand" for c in spec["components"]):
        raise BuildError("CHARMM36m ligands for GROMACS need CGenFF, which this version does not build yet: use the OpenMM engine, or AMBER for GROMACS")
    if spec.get("membrane"):
        raise BuildError("CHARMM36m membranes are built for OpenMM here: choose the OpenMM engine, or AMBER with Lipid21 for GROMACS")
    water = spec.get("water") or "tip3p_charmm"
    if water not in ("tip3p_charmm", "tip3p"):
        raise BuildError("with GROMACS, CHARMM36m is built with CHARMM's TIP3P")
    summary.data["force_fields"] = [f"{CHARMM_GMX_FF}.ff (GROMACS port of CHARMM36m)", "CHARMM TIP3P"]
    work = OUTPUT_DIR
    chains = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    lines, next_chain = [], 0
    for c in [c for c in spec["components"] if c["kind"] == "protein"]:
        topology, positions, fixed = fix_protein(c, spec, summary)
        renames = {}
        if spec["protonation"] == "propka":
            variants = propka_variants(fixed, topology, spec["ph"], summary, c["name"])
            for res, v in zip(topology.residues(), variants):
                if v in CHARMM_STATES:
                    renames[(res.chain.id, str(res.id).strip())] = CHARMM_STATES[v]
        # One chain letter per chain across all proteins, so pdb2gmx keeps them apart.
        mapping = {}
        for line in open(fixed):
            if line.startswith(("ATOM", "HETATM")):
                key = line[21]
                if key not in mapping:
                    mapping[key] = chains[next_chain % len(chains)]
                    next_chain += 1
                state = renames.get((key.strip(), line[22:26].strip()))
                resname = f"{state:<4}"[:4] if state else line[17:21]
                lines.append(line[:17] + resname + mapping[key] + line[22:])
            elif line.startswith("TER"):
                lines.append("TER\n")
    with open(os.path.join(work, "protein.pdb"), "w") as f:
        f.writelines(lines)
        f.write("END\n")
    step("pdb2gmx with CHARMM36m")
    gmx(["pdb2gmx", "-f", "protein.pdb", "-o", "protein.gro", "-p", "topol.top", "-i", "posre.itp",
         "-ff", CHARMM_GMX_FF, "-water", "tip3p", "-ignh", "-chainsep", "id"], work, what="pdb2gmx")
    if spec["protonation"] == "standard":
        summary.note(f"protonation by pdb2gmx's defaults (histidines from hydrogen bonds); pH {spec['ph']} is not used without PROPKA")
    shape = {"cubic": "cubic", "dodecahedron": "dodecahedron", "octahedron": "octahedron"}[spec["box_shape"]]
    step(f"box and water: {shape}, {spec['padding_nm']} nm")
    gmx(["editconf", "-f", "protein.gro", "-o", "boxed.gro", "-bt", shape, "-d", str(spec["padding_nm"]), "-c"], work, what="editconf")
    gmx(["solvate", "-cp", "boxed.gro", "-cs", "spc216.gro", "-o", "solvated.gro", "-p", "topol.top"], work, what="solvate")
    with open(os.path.join(work, "ions.mdp"), "w") as f:
        f.write("integrator = steep\nnsteps = 0\ncutoff-scheme = Verlet\ncoulombtype = PME\nrcoulomb = 1.2\nrvdw = 1.2\n")
    gmx(["grompp", "-f", "ions.mdp", "-c", "solvated.gro", "-p", "topol.top", "-o", "ions.tpr", "-maxwarn", "1"], work, what="grompp (ions)")
    step(f"ions: neutralise and {spec['salt_molar']} M NaCl")
    gmx(["genion", "-s", "ions.tpr", "-o", "conf.gro", "-p", "topol.top", "-pname", "SOD", "-nname", "CLA",
         "-neutral", "-conc", str(spec["salt_molar"])], work, stdin="SOL\n", what="genion")
    with open(os.path.join(work, "em.mdp"), "w") as f:
        f.write(EM_MDP.format(steps=max(spec["check_steps"], 50), vdw_modifier="force-switch", rvdw_switch="1.0"))
    step("checking: energy minimisation in GROMACS")
    gmx(["grompp", "-f", "em.mdp", "-c", "conf.gro", "-p", "topol.top", "-o", "em.tpr", "-maxwarn", "1"], work, what="grompp")
    gmx(["mdrun", "-deffnm", "em", "-nt", "2"], work, what="mdrun (minimisation)")
    log = open(os.path.join(work, "em.log")).read()
    for line in log.splitlines():
        if line.strip().startswith("Potential Energy"):
            summary.data["energy_kj"] = float(line.split("=")[1])
        if line.strip().startswith("Maximum force"):
            summary.data["max_force"] = float(line.split("=")[1].split()[0])
    gro = open(os.path.join(work, "conf.gro")).read().splitlines()
    summary.data["atoms"] = int(gro[1])
    summary.data["box_nm"] = [float(x) for x in gro[-1].split()[:3]]
    for line in gro[2:-1]:
        name = line[5:10].strip()
        first = line[10:15].strip()
        if name == "SOL" and first == "OW":
            summary.data["waters"] += 1
        elif name in ("SOD", "CLA"):
            label = {"SOD": "Na+", "CLA": "Cl-"}[name]
            summary.data["ions"][label] = summary.data["ions"].get(label, 0) + 1
    summary.data["solute_charge"] = solute_charge_from_pdb2gmx(work)
    for name in ("topol.top", "conf.gro", "em.mdp"):
        summary.file(f"{OUTPUT_DIR}/{name}")
    summary.note("GROMACS read the files and minimised the system")
    summary.write()
    step("done")


def solute_charge_from_pdb2gmx(work):
    """pdb2gmx ends each chain's topology with `; qtot <charge>` on its last atom."""
    total = 0.0
    for name in os.listdir(work):
        if (name.startswith("topol_") and name.endswith(".itp")) or name == "topol.top":
            last = None
            section = None
            for line in open(os.path.join(work, name)):
                if line.strip().startswith("["):
                    section = line.strip().strip("[] ")
                elif section == "atoms" and "qtot" in line:
                    last = float(line.split("qtot")[1].split()[0])
            if last is not None:
                total += last
    return round(total, 3)


def main():
    spec = load_spec(sys.argv[1] if len(sys.argv) > 1 else "spec.json")
    summary = Summary()
    pff = spec["protein_ff"]
    if pff == "charmm36m" and spec["engine"] == "gromacs":
        return build_charmm_gromacs(spec, summary)
    water = spec.get("water") or NATIVE_WATER[pff]
    files = first_loadable(PROTEIN_FF[pff], pff)
    water_files = first_loadable(WATER_FF.get((pff, water), [[]]), f"{water} with {pff}")
    ff_files = files + water_files
    if spec.get("membrane") and pff != "charmm36m":
        ff_files += first_loadable(LIPID_FF[pff], "lipids")
    summary.data["force_fields"] = list(ff_files)

    proteins = [c for c in spec["components"] if c["kind"] == "protein"]
    ligands = [c for c in spec["components"] if c["kind"] == "ligand"]
    if spec["ligand_ff"] == "cgenff" and ligands:
        raise BuildError("CGenFF ligands are not built by this version yet: use OpenFF, GAFF2 or Espaloma")

    molecules = [load_ligand(c, summary) for c in ligands]
    if molecules:
        from openmmforcefields.generators import SystemGenerator

        small = SMALL_MOLECULE_FF[spec["ligand_ff"]]
        generator = SystemGenerator(
            forcefields=ff_files,
            small_molecule_forcefield=small,
            molecules=molecules,
            forcefield_kwargs={"constraints": app.HBonds, "rigidWater": True, "removeCMMotion": False},
            periodic_forcefield_kwargs={"nonbondedMethod": app.PME, "nonbondedCutoff": 1.2 * u.nanometer},
            cache=os.path.join(OUTPUT_DIR, "ligand_parameters.json"),
        )
        forcefield = generator.forcefield
        summary.data["force_fields"].append(small)
    else:
        generator = None
        forcefield = app.ForceField(*ff_files)

    modeller = None
    variants = []
    for c in proteins:
        topology, positions, fixed = fix_protein(c, spec, summary)
        if spec["protonation"] == "propka":
            variants += propka_variants(fixed, topology, spec["ph"], summary, c["name"])
        else:
            variants += [None] * topology.getNumResidues()
        if modeller is None:
            modeller = app.Modeller(topology, positions)
        else:
            modeller.add(topology, positions)
    if modeller is not None:
        step(f"adding hydrogens at pH {spec['ph']}")
        modeller.addHydrogens(forcefield, pH=spec["ph"], variants=variants if spec["protonation"] == "propka" else None)
        if spec["protonation"] == "standard":
            summary.note(f"protonation from standard pKa values at pH {spec['ph']} (histidines by hydrogen-bond geometry)")
    for i, (c, off) in enumerate(zip(ligands, molecules)):
        top = off.to_topology().to_openmm()
        resname = ligand_residue_name(i + 1, c["name"])
        for res in top.residues():
            res.name = resname
        positions = off.conformers[0].to_openmm()
        if modeller is None:
            modeller = app.Modeller(top, positions)
        else:
            modeller.add(top, positions)
        summary.note(f"{c['name']}: residue {resname}, parameters from {SMALL_MOLECULE_FF[spec['ligand_ff']]}")
    if modeller is None:
        raise BuildError("nothing to build")

    if spec.get("membrane"):
        modeller = build_membrane(modeller, forcefield, spec, summary, water)
    else:
        step(f"solvating: {water}, {spec['box_shape']} box, {spec['padding_nm']} nm padding, {spec['salt_molar']} M NaCl")
        modeller.addSolvent(forcefield, model=SOLVENT_MODEL[water], padding=spec["padding_nm"] * u.nanometer,
                            boxShape=BOX[spec["box_shape"]], ionicStrength=spec["salt_molar"] * u.molar,
                            neutralize=True, positiveIon="Na+", negativeIon="Cl-")

    step("creating the system")
    if generator is not None:
        system = generator.create_system(modeller.topology, molecules=molecules)
    else:
        system = forcefield.createSystem(modeller.topology, nonbondedMethod=app.PME, nonbondedCutoff=1.2 * u.nanometer,
                                         constraints=app.HBonds, rigidWater=True, removeCMMotion=False)
    count_topology(modeller.topology, summary, lipids={l[0].upper() for l in (spec.get("membrane") or {}).get("lipids", [])})
    summary.data["solute_charge"] = solute_charge(system, modeller.topology)
    box = modeller.topology.getPeriodicBoxVectors()
    if box is not None:
        # Each box vector's length (a dodecahedron's are equal; its x, y, z extents are not).
        summary.data["box_nm"] = [round(math.sqrt(sum(c * c for c in v.value_in_unit(u.nanometer))), 3) for v in box]
    positions = minimise(system, modeller.topology, modeller.positions, spec["check_steps"], summary)

    # Restrained while equilibrating: everything but water, ions and lipids.
    skip = {"HOH", "WAT", "SOL", "NA", "CL", "Na+", "Cl-", "K", "K+"} | {l[0].upper() for l in (spec.get("membrane") or {}).get("lipids", [])}
    write_openmm(modeller.topology, system, positions, summary)
    if spec["engine"] == "gromacs":
        write_gromacs(modeller.topology, forcefield, positions, spec, summary, skip)
    summary.write()
    step("done")


if __name__ == "__main__":
    run_main(main)
