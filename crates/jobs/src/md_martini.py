"""Martini 3 coarse-grained systems for openmols.

    python md_martini.py spec.json

Each protein is repaired (PDBFixer), mapped with martinize2 (secondary
structure from DSSP through mdtraj; an elastic network, a Go model or no
structure bias), then insane adds water, ions and any membrane. The topology
includes the Martini 3.0.0 release files; GROMACS checks it with grompp and a
short minimisation. The OpenMM engine runs the same files through
martini_openmm, so the build is the same for both.
"""

import os
import shutil
import subprocess
import sys

from md_common import (
    OUTPUT_DIR, BuildError, Summary, fix_protein, load_spec, run_main, safe, step,
)

MARTINI_DIR = os.environ.get("MARTINI_ITP", "/opt/martini")
FF_FILES = [
    "martini_v3.0.0.itp",
    "martini_v3.0.0_ions_v1.itp",
    "martini_v3.0.0_solvents_v1.itp",
    "martini_v3.0.0_phospholipids_v1.itp",
]
INSANE_PBC = {"cubic": "cubic", "dodecahedron": "optimal", "octahedron": "optimal"}
# insane writes ion names its own way; the Martini 3 release names them NA and CL.
ION_NAMES = {"NA+": "NA", "CL-": "CL", "NA": "NA", "CL": "CL"}


def tool(name):
    """A console script, next to this Python if not on PATH (Windows venvs)."""
    found = shutil.which(name)
    if found:
        return [found]
    here = os.path.join(os.path.dirname(sys.executable), name)
    if os.path.exists(here + ".exe"):
        return [here + ".exe"]
    if os.path.exists(here):
        return [sys.executable, here]
    raise BuildError(f"{name} is not installed in this image")


def run(cmd, what, cwd=OUTPUT_DIR, stdin=None, env=None):
    result = subprocess.run(cmd, cwd=cwd, input=stdin, capture_output=True, text=True, env=env)
    if result.returncode != 0:
        lines = [l for l in (result.stderr + "\n" + result.stdout).splitlines() if l.strip()]
        raise BuildError(f"{what} failed: " + " | ".join(lines[-8:]))
    return result


def martinize(component, spec, summary, fixed_pdb, index):
    name = safe(component["name"])
    model = spec["cg_protein"]
    cmd = tool("martinize2") + [
        "-f", os.path.abspath(fixed_pdb), "-x", f"{name}_cg.pdb", "-o", f"{name}_martinize.top",
        "-name", name[:16] or f"protein{index}", "-ff", "martini3001", "-dssp", "-ignh",
        "-p", "backbone", "-pf", "1000", "-maxwarn", "100", "-merge", "all",
    ]
    if model == "elastic_network":
        cmd += ["-elastic", "-ef", "700", "-el", "0.5", "-eu", "0.9", "-ea", "0", "-ep", "0"]
        summary.note(f"{component['name']}: elastic network (700 kJ/mol/nm^2, 0.5-0.9 nm) keeps the input fold")
    elif model == "go":
        cmd += ["-go", "-go-eps", "9.414"]
        summary.note(f"{component['name']}: GoMartini contacts from the input structure (eps 9.414 kJ/mol)")
    else:
        summary.note(f"{component['name']}: no elastic network or Go contacts: the fold is held only by Martini's secondary-structure terms")
    if component.get("plddt") and model != "none":
        summary.note(f"{component['name']}: low-pLDDT parts get the same structure bias as folded parts here; give a trimmed model or use CALVADOS for long disordered regions")
    step(f"martinize2 {component['name']}")
    out = run(cmd, f"martinize2 on {component['name']}")
    warnings = [l for l in out.stderr.splitlines() if "WARNING" in l.upper()]
    if warnings:
        summary.note(f"{component['name']}: martinize2 warned {len(warnings)} time(s), e.g. {warnings[0].strip()[:160]}")
    itps, molecules = [], []
    section = None
    for line in open(os.path.join(OUTPUT_DIR, f"{name}_martinize.top"), encoding="utf-8", errors="replace"):
        s = line.strip()
        if s.startswith("#include") and "martini" not in s.lower():
            itps.append(s.split()[1].strip('"'))
        elif s.startswith("["):
            section = s.strip("[] ")
        elif section == "molecules" and s and not s.startswith(";"):
            molecules.append((s.split()[0], int(s.split()[1])))
    return f"{name}_cg.pdb", itps, molecules


def solute_pdb(parts, path):
    """The coarse-grained parts in one PDB, one chain letter each."""
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    serial = 0
    with open(path, "w", encoding="utf-8") as out:
        for i, part in enumerate(parts):
            for line in open(os.path.join(OUTPUT_DIR, part), encoding="utf-8", errors="replace"):
                if line.startswith(("ATOM", "HETATM")):
                    serial += 1
                    out.write(f"{line[:6]}{serial % 100000:5d}{line[11:21]}{letters[i % 26]}{line[22:]}")
                elif line.startswith("CRYST1") and i == 0:
                    out.write(line)
            out.write("TER\n")
        out.write("END\n")


def extent(pdb):
    xs, ys, zs = [], [], []
    for line in open(pdb, encoding="utf-8", errors="replace"):
        if line.startswith(("ATOM", "HETATM")):
            xs.append(float(line[30:38]) / 10)
            ys.append(float(line[38:46]) / 10)
            zs.append(float(line[46:54]) / 10)
    return [(min(v), max(v)) for v in (xs, ys, zs)]


PKG_RESOURCES_SHIM = '''"""Stand-in for pkg_resources, which setuptools 81 and later no longer ship.
insane 1.2 only reads its data files through resource_stream."""
import importlib.resources


def resource_stream(package, name):
    return importlib.resources.files(package).joinpath(name).open("rb")


def resource_filename(package, name):
    return str(importlib.resources.files(package).joinpath(name))
'''


def insane_env():
    """The environment for insane: with a pkg_resources stand-in when the image lacks one."""
    try:
        import pkg_resources  # noqa: F401
        return None
    except ImportError:
        pass
    shim = os.path.abspath("pkg_shim")
    os.makedirs(shim, exist_ok=True)
    with open(os.path.join(shim, "pkg_resources.py"), "w", encoding="utf-8") as f:
        f.write(PKG_RESOURCES_SHIM)
    env = dict(os.environ)
    env["PYTHONPATH"] = shim + os.pathsep + env.get("PYTHONPATH", "")
    return env


def insane(solute, spec, summary):
    cmd = tool("insane") + ["-f", solute, "-o", "insane.gro", "-p", "insane.top",
                            "-sol", "W", "-salt", str(spec["salt_molar"]), "-charge", "auto"]
    membrane = spec.get("membrane")
    (x0, x1), (y0, y1), (z0, z1) = extent(os.path.join(OUTPUT_DIR, solute))
    pad = spec["padding_nm"]
    if membrane:
        if membrane.get("anchor"):
            raise BuildError("lipid anchors (LC3-II's Gly-PE) are built in all-atom only; in Martini, place LC3 on the membrane as peripheral")
        size = membrane.get("size_nm") or max(x1 - x0, y1 - y0) + 2 * pad + 4
        if membrane.get("placement", "transmembrane") == "peripheral":
            height = (z1 - z0) + 2.6 + 2.2 + 2 * pad
            shift = (z1 - z0) / 2 + 2.6
            cmd += ["-pbc", "square", "-x", f"{size:.2f}", "-y", f"{size:.2f}", "-z", f"{max(height * 1.6, 10):.2f}",
                    "-center", "-dm", f"{shift:.2f}"]
            summary.note(f"peripheral: the protein's centre sits {shift:.1f} nm above the bilayer centre, in its input orientation")
        else:
            cmd += ["-pbc", "square", "-x", f"{size:.2f}", "-y", f"{size:.2f}", "-z", f"{max(z1 - z0 + 2 * pad + 2, 10):.2f}", "-center"]
            summary.note("transmembrane: insane centres the protein in the bilayer in its input orientation (use OPM/PPM coordinates)")
        total = sum(r for _, r in membrane["lipids"])
        for lipid, ratio in membrane["lipids"]:
            share = f"{lipid.upper()}:{max(1, round(ratio / total * 100))}"
            cmd += ["-l", share]
        summary.data["box_nm"] = [round(size, 2), round(size, 2), 0.0]
    else:
        cmd += ["-pbc", INSANE_PBC[spec["box_shape"]], "-d", f"{pad:.2f}", "-center"]
        if spec["box_shape"] == "octahedron":
            summary.note("insane builds a rhombic dodecahedron, not a truncated octahedron: similar volume")
    step("insane: water, ions" + (" and membrane" if membrane else ""))
    run(cmd, "insane", env=insane_env())


def read_molecules(top):
    molecules, section = [], None
    for line in open(top, encoding="utf-8", errors="replace"):
        s = line.strip()
        if s.startswith("["):
            section = s.strip("[] ")
        elif section == "molecules" and s and not s.startswith(";"):
            name, count = s.split()[:2]
            molecules.append((name, int(count)))
    return molecules


def write_top(spec, protein_molecules, ligand_molecules, itps, summary):
    """topol.top: the Martini release, the parts' itps, and insane's solvent counts."""
    solvent = []
    for name, count in read_molecules(os.path.join(OUTPUT_DIR, "insane.top")):
        if name.lower() == "protein":
            continue
        solvent.append((ION_NAMES.get(name, name), count))
    # insane may call ions NA+/CL-: rename them in the coordinates to match.
    gro = open(os.path.join(OUTPUT_DIR, "insane.gro"), encoding="utf-8", errors="replace").read().splitlines()
    fixed = gro[:2]
    for line in gro[2:-1]:
        res, atom = line[5:10].strip(), line[10:15].strip()
        if res in ION_NAMES:
            new = ION_NAMES[res]
            line = line[:5] + f"{new:<5}" + f"{new:>5}" + line[15:]
        fixed.append(line)
    fixed.append(gro[-1])
    with open(os.path.join(OUTPUT_DIR, "conf.gro"), "w", encoding="utf-8") as f:
        f.write("\n".join(fixed) + "\n")
    for name in FF_FILES:
        src = os.path.join(MARTINI_DIR, name)
        if not os.path.exists(src):
            raise BuildError(f"the Martini 3 file {name} is missing from {MARTINI_DIR}")
        shutil.copy(src, os.path.join(OUTPUT_DIR, name))
    lines = ["; openmols: Martini 3.0.0 system", ""]
    lines += [f'#include "{n}"' for n in FF_FILES]
    lines += [f'#include "{i}"' for i in itps]
    lines += ["", "[ system ]", spec["name"], "", "[ molecules ]"]
    for name, count in protein_molecules + ligand_molecules + solvent:
        lines.append(f"{name:<16}{count:>8}")
    with open(os.path.join(OUTPUT_DIR, "topol.top"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    s = summary.data
    s["atoms"] = int(fixed[1])
    s["box_nm"] = [float(v) for v in fixed[-1].split()[:3]]
    lipids = {l[0].upper() for l in (spec.get("membrane") or {}).get("lipids", [])}
    for name, count in solvent:
        if name == "W":
            s["waters"] += count
        elif name in ("NA", "CL"):
            s["ions"][{"NA": "Na+", "CL": "Cl-"}[name]] = count
        elif name.upper() in lipids:
            s["lipids"][name.upper()] = s["lipids"].get(name.upper(), 0) + count
    s["force_fields"] = ["Martini 3.0.0"] + (["martinize2 (vermouth)"] if protein_molecules else []) + ["insane"]


EM_MDP = """; openmols: a short Martini minimisation to check the system
integrator      = steep
nsteps          = {steps}
emtol           = 1000
cutoff-scheme   = Verlet
nstlist         = 20
coulombtype     = reaction-field
rcoulomb        = 1.1
epsilon_r       = 15
epsilon_rf      = 0
vdw_type        = cutoff
vdw-modifier    = Potential-shift-verlet
rvdw            = 1.1
pbc             = xyz
"""


def check(spec, summary):
    with open(os.path.join(OUTPUT_DIR, "em.mdp"), "w", encoding="utf-8") as f:
        f.write(EM_MDP.format(steps=max(spec["check_steps"], 50)))
    for name in ("topol.top", "conf.gro", "em.mdp"):
        summary.file(f"{OUTPUT_DIR}/{name}")
    if not shutil.which("gmx"):
        summary.note("GROMACS is not in this environment, so the files were not checked with grompp")
        return
    step("checking with GROMACS: grompp and a short minimisation")
    run(["gmx", "grompp", "-f", "em.mdp", "-c", "conf.gro", "-p", "topol.top", "-o", "em.tpr", "-maxwarn", "2"], "GROMACS grompp")
    run(["gmx", "mdrun", "-deffnm", "em", "-nt", "2"], "GROMACS minimisation")
    for line in open(os.path.join(OUTPUT_DIR, "em.log"), encoding="utf-8", errors="replace"):
        s = line.strip()
        if s.startswith("Potential Energy"):
            summary.data["energy_kj"] = float(s.split("=")[1])
        elif s.startswith("Maximum force"):
            summary.data["max_force"] = float(s.split("=")[1].split()[0])
    if os.path.exists(os.path.join(OUTPUT_DIR, "em.gro")):
        shutil.copy(os.path.join(OUTPUT_DIR, "em.gro"), os.path.join(OUTPUT_DIR, "conf.gro"))
    summary.note("GROMACS read the topology and minimised the system")


def main():
    spec = load_spec(sys.argv[1] if len(sys.argv) > 1 else "spec.json")
    summary = Summary()
    parts, itps, proteins, ligands = [], [], [], []
    for i, c in enumerate(spec["components"]):
        if c["kind"] == "protein":
            _, _, fixed = fix_protein(c, spec, summary)
            cg, its, molecules = martinize(c, spec, summary, fixed, i + 1)
            parts.append(cg)
            itps += its
            proteins += molecules
        else:
            itp = c.get("martini_itp")
            if not itp:
                raise BuildError(f"{c['name']}: a Martini ligand needs its .itp")
            shutil.copy(itp, os.path.join(OUTPUT_DIR, os.path.basename(itp)))
            shutil.copy(c["file"], os.path.join(OUTPUT_DIR, os.path.basename(c["file"])))
            itps.append(os.path.basename(itp))
            moltype = None
            section = None
            for line in open(itp, encoding="utf-8", errors="replace"):
                s = line.strip()
                if s.startswith("["):
                    section = s.strip("[] ")
                elif section == "moleculetype" and s and not s.startswith(";") and moltype is None:
                    moltype = s.split()[0]
            if moltype is None:
                raise BuildError(f"{c['name']}: no [ moleculetype ] in {itp}")
            parts.append(os.path.basename(c["file"]))
            ligands.append((moltype, 1))
            summary.note(f"{c['name']}: Martini topology {moltype} from the given .itp; its bead coordinates as given")
    if not parts:
        raise BuildError("nothing to build")
    solute_pdb(parts, os.path.join(OUTPUT_DIR, "solute_cg.pdb"))
    insane("solute_cg.pdb", spec, summary)
    write_top(spec, proteins, ligands, itps, summary)
    summary.data["solute_charge"] = martini_charge(itps)
    check(spec, summary)
    summary.note("Martini 3 runs with a 20 fs step; its dynamics are faster than real time (roughly 4x for diffusion)")
    summary.write()
    step("done")


def martini_charge(itps):
    total = 0.0
    for itp in itps:
        section = None
        for line in open(os.path.join(OUTPUT_DIR, itp), encoding="utf-8", errors="replace"):
            s = line.split(";")[0].strip()
            if line.strip().startswith("["):
                section = line.strip().strip("[] ")
            elif section == "atoms" and s:
                parts = s.split()
                if len(parts) >= 7:
                    total += float(parts[6])
    return round(total, 3)


if __name__ == "__main__":
    run_main(main)
