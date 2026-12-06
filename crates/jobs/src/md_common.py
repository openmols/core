"""Shared by the openmols MD builders: reading the spec, reporting, failing.

Every builder reads `spec.json` (written by the app, see crates/jobs/src/md.rs),
writes the system into `system/`, and finishes with `summary.json`. On failure
it writes `error.txt` and prints `ERROR: <reason>`, which the app shows.
"""

import json
import os
import sys
import traceback

OUTPUT_DIR = "system"
SUMMARY_FILE = "summary.json"
ERROR_FILE = "error.txt"


class BuildError(Exception):
    """A reason the user can act on."""


def load_spec(path):
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    return spec


def fail(reason):
    with open(ERROR_FILE, "w", encoding="utf-8") as f:
        f.write(reason)
    print(f"ERROR: {reason}", flush=True)
    sys.exit(1)


def run_main(main):
    """Run a builder, turning any failure into `error.txt`."""
    try:
        main()
    except BuildError as e:
        fail(str(e))
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001 - every failure is reported
        traceback.print_exc()
        fail(f"{type(e).__name__}: {e}")


class Summary:
    def __init__(self):
        self.data = {
            "atoms": 0,
            "waters": 0,
            "ions": {},
            "lipids": {},
            "solute_charge": 0.0,
            "box_nm": [0.0, 0.0, 0.0],
            "force_fields": [],
            "energy_kj": None,
            "max_force": None,
            "notes": [],
            "files": [],
        }

    def note(self, text):
        print(f"note: {text}", flush=True)
        self.data["notes"].append(text)

    def file(self, path):
        self.data["files"].append(path.replace(os.sep, "/"))

    def write(self):
        with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)


def step(text):
    """A progress line for the job log."""
    print(f"== {text}", flush=True)


WATER_RESIDUES = {"HOH", "WAT", "SOL", "TIP3", "TIP4", "OPC", "SPC", "T3P", "T4P", "W", "WF"}
ION_RESIDUES = {"NA", "CL", "K", "MG", "CA", "ZN", "NA+", "CL-", "K+", "SOD", "CLA", "POT", "ION", "Na+", "Cl-"}


def count_topology(topology, summary, lipids=()):
    """Fill atom, water, ion and lipid counts from an OpenMM topology."""
    s = summary.data
    s["atoms"] = topology.getNumAtoms()
    for res in topology.residues():
        name = res.name.strip()
        if name.upper() in WATER_RESIDUES:
            s["waters"] += 1
        elif name in ION_RESIDUES or name.upper() in ION_RESIDUES:
            label = {"NA": "Na+", "SOD": "Na+", "CL": "Cl-", "CLA": "Cl-", "K": "K+", "POT": "K+"}.get(name.upper(), name)
            s["ions"][label] = s["ions"].get(label, 0) + 1
        else:
            # OpenMM's membrane names a lipid by its first three letters (POPE -> POP).
            lipid = next((l for l in lipids if l == name.upper() or (len(name) == 3 and l.startswith(name.upper()))), None)
            if lipid:
                s["lipids"][lipid] = s["lipids"].get(lipid, 0) + 1


def safe(name):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)[:40] or "part"


def fix_protein(component, spec, summary):
    """PDBFixer: missing atoms, loops as asked, standard residues, no heterogens."""
    import openmm.app as app
    from pdbfixer import PDBFixer

    name, path = component["name"], component["file"]
    step(f"repairing {name}")
    fixer = PDBFixer(filename=path)
    fixer.findMissingResidues()
    chains = list(fixer.topology.chains())
    mode = spec["fill_missing"]
    kept = {}
    for (chain_index, at), residues in fixer.missingResidues.items():
        chain_length = len(list(chains[chain_index].residues()))
        terminal = at == 0 or at == chain_length
        if mode == "everything" or (mode == "internal_loops" and not terminal):
            kept[(chain_index, at)] = residues
    skipped = len(fixer.missingResidues) - len(kept)
    fixer.missingResidues = kept
    built = sum(len(r) for r in kept.values())
    if built:
        summary.note(f"{name}: built {built} missing residues in {len(kept)} gap(s); modelled loops are a guess, not data")
    if skipped:
        summary.note(f"{name}: left {skipped} missing stretch(es) at chain ends unbuilt (fill_missing={mode})")
    fixer.findNonstandardResidues()
    if fixer.nonstandardResidues:
        summary.note(f"{name}: replaced nonstandard residues " + ", ".join(f"{r.name}{r.id}->{s}" for r, s in fixer.nonstandardResidues))
        fixer.replaceNonstandardResidues()
    fixer.removeHeterogens(keepWater=bool(spec["keep_crystal_water"]))
    fixer.findMissingAtoms()
    missing = sum(len(a) for a in fixer.missingAtoms.values()) + sum(len(a) for a in fixer.missingTerminals.values())
    if missing:
        summary.note(f"{name}: added {missing} missing heavy atoms")
    fixer.addMissingAtoms()
    fixed = os.path.join(OUTPUT_DIR, f"{safe(name)}_fixed.pdb")
    with open(fixed, "w") as f:
        app.PDBFile.writeFile(fixer.topology, fixer.positions, f, keepIds=True)
    return fixer.topology, fixer.positions, fixed
