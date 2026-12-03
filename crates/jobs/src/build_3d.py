"""Give a small molecule a 3D shape with hydrogens (RDKit).

Usage: build_3d.py smiles|sdf

Reads input.smi or input.sdf, the name from name.txt. Writes molecule.sdf and
notes.txt, or error.txt saying why it could not.
"""

import sys

from rdkit import Chem
from rdkit.Chem import AllChem


def fail(why):
    with open("error.txt", "w") as f:
        f.write(why + "\n")
    sys.exit(0)


def main():
    notes = []
    if sys.argv[1] == "smiles":
        text = open("input.smi").read().strip()
        mol = Chem.MolFromSmiles(text)
        if mol is None:
            fail("RDKit could not read this SMILES: check brackets, ring numbers and valences")
    else:
        mol = next(iter(Chem.SDMolSupplier("input.sdf", removeHs=False)), None)
        if mol is None:
            fail("RDKit could not read this molecule file")

    parts = Chem.GetMolFrags(mol, asMols=True)
    if len(parts) > 1:
        mol = max(parts, key=lambda m: m.GetNumHeavyAtoms())
        notes.append(f"kept the largest of {len(parts)} unconnected parts (salts and solvent removed)")

    unassigned = [c for c in Chem.FindMolChiralCenters(mol, includeUnassigned=True) if c[1] == "?"]
    if unassigned:
        notes.append(f"{len(unassigned)} stereocentre(s) not specified: one configuration was picked")

    mol = Chem.AddHs(mol, addCoords=False)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    if AllChem.EmbedMolecule(mol, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol, params) != 0:
            fail("RDKit could not find a 3D shape for this molecule")
    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
    else:
        AllChem.UFFOptimizeMolecule(mol, maxIters=2000)
        notes.append("shape relaxed with the UFF force field (MMFF lacks parameters)")

    mol.SetProp("_Name", open("name.txt").read().strip())
    with open("molecule.sdf", "w") as f:
        f.write(Chem.MolToMolBlock(mol) + "$$$$\n")
    with open("notes.txt", "w") as f:
        f.write("\n".join(notes))


main()
