"""Bond a fragment onto a chosen hydrogen of a ligand, keeping the pose (RDKit).

Usage: attach.py

Reads ligand.sdf (one record, explicit hydrogens, in the coordinates it is
being built in), fragment.smi (a SMILES with one [*]), atom.txt (the 0-based
index of the hydrogen to replace), optionally pocket.pdb (nearby protein atoms)
and name.txt. Writes molecule.sdf, map.txt and notes.txt, or error.txt saying
why it could not.

The ligand is usually sitting in a pocket it was docked into, so the one thing
this must not do is move it. Rather than re-embedding the whole molecule --
which is what coordMap embedding and ConstrainedEmbed do, and they only
*restrain* the existing atoms -- the fragment is given its own shape on its
own, placed rigidly along the bond direction the hydrogen already pointed in,
turned about that bond to the angle that fits best, and then relaxed with every
inherited atom held fixed. Inherited atoms therefore cannot move at all.
"""

import sys

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

RDLogger.DisableLog("rdApp.*")

# How finely the spin about the new bond is scanned, in degrees.
SPIN_STEP = 5
# Atoms closer than this fraction of the sum of their van der Waals radii are
# counted as overlapping. The same 0.75 the viewer's clash badge uses, loosened
# slightly here because the scan runs before anything is relaxed.
CLASH_FRACTION = 0.8


def fail(why):
    with open("error.txt", "w") as f:
        f.write(why + "\n")
    sys.exit(0)


def read(path, default=None):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        if default is None:
            fail(f"{path} is missing")
        return default


def pocket_atoms():
    """Element radii and coordinates from pocket.pdb, if it was sent."""
    table = Chem.GetPeriodicTable()
    radii, points = [], []
    for line in read("pocket.pdb", "").splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        try:
            points.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        except ValueError:
            continue
        symbol = line[76:78].strip() or line[12:16].strip()[:1]
        try:
            radii.append(table.GetRvdw(symbol.capitalize()))
        except RuntimeError:
            radii.append(1.7)
    return np.array(radii), np.array(points).reshape(-1, 3)


def rotation(axis, radians):
    """Rodrigues' rotation matrix about a unit axis."""
    x, y, z = axis
    c, s = np.cos(radians), np.sin(radians)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) * c + k * s + np.outer(axis, axis) * (1 - c)


def align(source, target):
    """A rotation taking the unit vector `source` onto the unit vector `target`."""
    v = np.cross(source, target)
    dot = float(np.dot(source, target))
    if np.linalg.norm(v) < 1e-8:
        # Parallel, or antiparallel: turn a half circle about any perpendicular.
        if dot > 0:
            return np.eye(3)
        perpendicular = np.array([1.0, 0.0, 0.0])
        if abs(source[0]) > 0.9:
            perpendicular = np.array([0.0, 1.0, 0.0])
        axis = np.cross(source, perpendicular)
        return rotation(axis / np.linalg.norm(axis), np.pi)
    axis = v / np.linalg.norm(v)
    return rotation(axis, np.arccos(np.clip(dot, -1.0, 1.0)))


def overlap(moving_radii, moving, fixed_radii, fixed):
    """How badly two sets of atoms interpenetrate: 0.0 when they do not."""
    if len(fixed) == 0 or len(moving) == 0:
        return 0.0
    gaps = np.linalg.norm(moving[:, None, :] - fixed[None, :, :], axis=2)
    allowed = CLASH_FRACTION * (moving_radii[:, None] + fixed_radii[None, :])
    bite = np.clip(allowed - gaps, 0.0, None)
    return float((bite**2).sum())


def main():
    notes = []
    table = Chem.GetPeriodicTable()

    ligand = next(iter(Chem.SDMolSupplier("ligand.sdf", removeHs=False)), None)
    if ligand is None:
        fail("RDKit could not read the ligand: rebuild it from its SMILES and try again")
    if ligand.GetNumConformers() == 0:
        fail("the ligand has no 3D coordinates")

    # The hydrogen being replaced, and the heavy atom it hangs from.
    try:
        chosen = int(read("atom.txt").strip())
    except ValueError:
        fail("atom.txt does not hold an atom index")
    if not 0 <= chosen < ligand.GetNumAtoms():
        fail(f"the ligand has {ligand.GetNumAtoms()} atoms, so atom {chosen} is not one of them")
    atom = ligand.GetAtomWithIdx(chosen)
    if atom.GetAtomicNum() != 1:
        fail(
            f"atom {chosen} is {atom.GetSymbol()}, not a hydrogen: a fragment goes where a "
            "hydrogen is, so click a hydrogen in the 3D view"
        )
    if atom.GetDegree() != 1:
        fail(f"atom {chosen} is a hydrogen with {atom.GetDegree()} bonds, which is not a place to grow from")
    anchor = atom.GetNeighbors()[0].GetIdx()

    # The fragment, with its attachment point.
    smiles = read("fragment.smi").strip().split()[0]
    fragment = Chem.MolFromSmiles(smiles)
    if fragment is None:
        fail(f"RDKit could not read the fragment SMILES '{smiles}'")
    dummies = [a.GetIdx() for a in fragment.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 1:
        fail(f"the fragment has {len(dummies)} attachment points: it needs exactly one [*]")
    dummy = dummies[0]
    if fragment.GetAtomWithIdx(dummy).GetDegree() != 1:
        fail("the fragment's [*] must be bonded to exactly one atom")

    # Where each ligand atom came from, set before anything moves, so the map
    # is read off the finished molecule rather than worked out by arithmetic.
    for a in ligand.GetAtoms():
        a.SetIntProp("src", a.GetIdx())

    # The fragment's own shape, built on its own. Hydrogens are added before
    # embedding so the dummy bond is counted in the valences, and the fragment
    # is tagged afterwards, because AddHs makes atoms that carry no properties.
    fragment = Chem.AddHs(fragment)
    for a in fragment.GetAtoms():
        a.SetIntProp("src", -1)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    if AllChem.EmbedMolecule(fragment, params) != 0:
        if AllChem.EmbedMolecule(fragment, useRandomCoords=True, randomSeed=42) != 0:
            fail(f"RDKit could not build a 3D shape for the fragment '{smiles}'")
        notes.append("the fragment needed random starting coordinates")
    # UFF, not MMFF: the fragment still carries its dummy atom, which MMFF has
    # no parameters for. The grown molecule gets MMFF below, once it is gone.
    AllChem.UFFOptimizeMolecule(fragment, maxIters=400)
    frag_anchor = fragment.GetAtomWithIdx(dummy).GetNeighbors()[0].GetIdx()

    ligand_xyz = ligand.GetConformer().GetPositions()
    frag_xyz = fragment.GetConformer().GetPositions()

    # Place it rigidly: the hydrogen's own direction is already a direction
    # with room in this pocket, because a hydrogen was sitting in it.
    direction = ligand_xyz[chosen] - ligand_xyz[anchor]
    direction = direction / np.linalg.norm(direction)
    length = table.GetRcovalent(ligand.GetAtomWithIdx(anchor).GetAtomicNum()) + table.GetRcovalent(
        fragment.GetAtomWithIdx(frag_anchor).GetAtomicNum()
    )
    bond = frag_xyz[frag_anchor] - frag_xyz[dummy]
    placed = (frag_xyz - frag_xyz[dummy]) @ align(bond / np.linalg.norm(bond), direction).T
    placed += ligand_xyz[anchor] + direction * length - placed[frag_anchor]

    # The one degree of freedom left is the spin about the new bond. Scan it
    # against the rest of the ligand and against the pocket wall, using the
    # same overlap criterion the viewer's badge shows, so job and screen agree.
    keep = [i for i in range(fragment.GetNumAtoms()) if i != dummy]
    moving_radii = np.array([table.GetRvdw(fragment.GetAtomWithIdx(i).GetAtomicNum()) for i in keep])
    others = [i for i in range(ligand.GetNumAtoms()) if i not in (chosen, anchor)]
    fixed_radii = np.array([table.GetRvdw(ligand.GetAtomWithIdx(i).GetAtomicNum()) for i in others])
    fixed_xyz = ligand_xyz[others]
    wall_radii, wall_xyz = pocket_atoms()
    if len(wall_xyz):
        fixed_radii = np.concatenate([fixed_radii, wall_radii])
        fixed_xyz = np.vstack([fixed_xyz, wall_xyz])
    else:
        notes.append("no protein was sent, so the fragment was turned to avoid only the ligand itself")

    pivot = ligand_xyz[anchor]
    best, best_spin = None, 0
    for degrees in range(0, 360, SPIN_STEP):
        turned = (placed - pivot) @ rotation(direction, np.radians(degrees)).T + pivot
        cost = overlap(moving_radii, turned[keep], fixed_radii, fixed_xyz)
        if best is None or cost < best:
            best, best_spin = cost, degrees
    placed = (placed - pivot) @ rotation(direction, np.radians(best_spin)).T + pivot
    notes.append(f"turned {best_spin}° about the new bond, the best of {360 // SPIN_STEP} angles tried")

    # Join them, then drop the dummy and the hydrogen -- highest index first,
    # or removing one would renumber the other.
    for i, p in enumerate(placed):
        fragment.GetConformer().SetAtomPosition(i, Point3D(*p))
    grown = Chem.RWMol(Chem.CombineMols(ligand, fragment))
    offset = ligand.GetNumAtoms()
    grown.AddBond(anchor, offset + frag_anchor, Chem.BondType.SINGLE)
    for i in sorted([chosen, offset + dummy], reverse=True):
        grown.RemoveAtom(i)
    grown = grown.GetMol()
    try:
        Chem.SanitizeMol(grown)
    except Exception as e:  # noqa: BLE001 - RDKit raises several unrelated types
        fail(
            f"bonding there would break the chemistry: {e}. Pick a hydrogen on a different atom, "
            "or a fragment that asks less of it."
        )

    # Relax, with every atom the ligand already had held still. The new atoms
    # settle their bond length and angles; nothing else can budge.
    def came_from(a):
        """The atom's index in the ligand, or -1 if the fragment brought it."""
        return a.GetIntProp("src") if a.HasProp("src") else -1

    inherited = [a.GetIdx() for a in grown.GetAtoms() if came_from(a) >= 0]
    properties = AllChem.MMFFGetMoleculeProperties(grown)
    field = AllChem.MMFFGetMoleculeForceField(grown, properties) if properties else None
    if field is None:
        field = AllChem.UFFGetMoleculeForceField(grown)
        notes.append("the grown molecule has no MMFF parameters, so UFF relaxed the new atoms")
    else:
        notes.append("MMFF relaxed the new atoms")
    if field is not None:
        for i in inherited:
            field.AddFixedPoint(i)
        field.Minimize(maxIts=500)
    notes.append("the protein is not in the force field: RDKit cannot see it, which is what scoring in the pocket is for")

    # What the fragment left behind, and how close it came to the wall.
    new = [a.GetIdx() for a in grown.GetAtoms() if came_from(a) < 0]
    final = grown.GetConformer().GetPositions()
    if len(wall_xyz) and new:
        new_radii = np.array([table.GetRvdw(grown.GetAtomWithIdx(i).GetAtomicNum()) for i in new])
        gaps = np.linalg.norm(final[new][:, None, :] - wall_xyz[None, :, :], axis=2)
        bite = CLASH_FRACTION * (new_radii[:, None] + wall_radii[None, :]) - gaps
        worst = np.unravel_index(np.argmax(bite), bite.shape)
        if bite[worst] > 0:
            notes.append(f"the new atoms still overlap the protein by {bite[worst]:.2f} Å at their worst")
        else:
            notes.append(f"the new atoms clear the protein, the closest approach being {gaps.min():.2f} Å")
    notes.append(f"added {len(new)} atoms")

    name = read("name.txt", "").strip()
    if name:
        grown.SetProp("_Name", name)
    with open("molecule.sdf", "w") as f:
        f.write(Chem.MolToMolBlock(grown, kekulize=True))
        f.write("$$$$\n")
    with open("map.txt", "w") as f:
        for a in grown.GetAtoms():
            src = a.GetIntProp("src")
            f.write(f"{src}\n" if src >= 0 else "-\n")
    with open("notes.txt", "w") as f:
        f.write("\n".join(notes) + "\n")


if __name__ == "__main__":
    main()
