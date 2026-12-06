"""CALVADOS systems for openmols: one bead per residue, for disordered and
multi-domain proteins.

    python md_calvados.py spec.json

Each protein becomes one CALVADOS component. Its whole chain is needed (the
model connects consecutive residues), so missing residues are built first,
termini included. Folded domains, found from pLDDT, secondary structure or
given ranges, are held by harmonic restraints (CALVADOS 3); the rest moves
freely. The system is written as CALVADOS config.yaml and components.yaml in
system/, and a short run on the CPU checks that it builds.
"""

import os
import shutil
import sys

from md_common import OUTPUT_DIR, BuildError, Summary, fix_protein, load_spec, run_main, safe, step

RESIDUES_DIR = os.environ.get("CALVADOS_RESIDUES", "/opt/calvados")
RESIDUES_FILE = "residues_CALVADOS3.csv"
THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
# Residues: shorter confident stretches (often transient helices in disordered
# regions, such as AR's polyQ) stay free, and are listed so they can be given as ranges.
MIN_DOMAIN = 25
MERGE_GAP = 3     # residues: confident stretches this close become one domain


def residues_of(pdb):
    """(number, one-letter code, CA B-factor) per residue, in order."""
    out, seen = [], set()
    for line in open(pdb, encoding="utf-8", errors="replace"):
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            key = (line[21], line[22:27])
            if key in seen:
                continue
            seen.add(key)
            name = line[17:20].strip()
            if name not in THREE_TO_ONE:
                raise BuildError(f"{pdb}: residue {name} has no CALVADOS parameters")
            out.append((int(line[22:26]), THREE_TO_ONE[name], float(line[60:66] or 0)))
    return out


def chains_of(pdb):
    return sorted({line[21] for line in open(pdb, encoding="utf-8", errors="replace") if line.startswith("ATOM")})


def runs(flags):
    """1-based inclusive [start, end] stretches where flags are true, merged:
    (domains of at least MIN_DOMAIN residues, shorter ones of at least 5)."""
    stretches, start = [], None
    for i, on in enumerate(flags + [False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            stretches.append([start + 1, i])
            start = None
    merged = []
    for s in stretches:
        if merged and s[0] - merged[-1][1] - 1 <= MERGE_GAP:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    long = [s for s in merged if s[1] - s[0] + 1 >= MIN_DOMAIN]
    short = [s for s in merged if 5 <= s[1] - s[0] + 1 < MIN_DOMAIN]
    return long, short


def domains_for(component, pdb, residues, options, summary):
    source = options["domains"]
    name = component["name"]
    if source == "none":
        summary.note(f"{name}: no folded domains: the whole chain is free (CALVADOS for disordered proteins)")
        return []
    if source == "plddt":
        if not component.get("plddt"):
            raise BuildError(f"{name}: has no pLDDT (not an AlphaFold model): choose domains from secondary structure or give ranges")
        cutoff = options["plddt_cutoff"]
        domains, short = runs([b >= cutoff for _, _, b in residues])
        how = f"pLDDT >= {cutoff:g}"
    elif source == "secondary_structure":
        import mdtraj

        ss = mdtraj.compute_dssp(mdtraj.load(pdb), simplified=True)[0]
        domains, short = runs([s in ("H", "E") for s in ss])
        how = "helix and strand (DSSP), short loops between them included"
    else:
        ranges = source["ranges"]
        n = len(residues)
        for a, b in ranges:
            if not (1 <= a <= b <= n):
                raise BuildError(f"{name}: domain {a}-{b} is outside the chain's 1-{n} (counted from the first residue)")
        domains, short = [[a, b] for a, b in ranges], []
        how = "the given ranges"
    if domains:
        text = ", ".join(f"{a}-{b}" for a, b in domains)
        summary.note(f"{name}: folded domains from {how}: {text} (positions along the chain, from 1); restrained harmonically")
    else:
        summary.note(f"{name}: no folded domain found from {how}: the whole chain is free")
    if short:
        text = ", ".join(f"{a}-{b}" for a, b in short)
        summary.note(f"{name}: shorter structured stretches left free (under {MIN_DOMAIN} residues): {text}; give them as ranges to restrain them")
    return domains


def box_edge(lengths):
    """A cubic box (nm) that a chain of the longest length will not span: about
    four times the radius of gyration of a disordered chain (0.2 N^0.59 nm), at
    least 20 nm."""
    longest = max(lengths)
    rg = 0.2 * longest ** 0.59
    return round(max(20.0, 8 * rg), 1)


def main():
    spec = load_spec(sys.argv[1] if len(sys.argv) > 1 else "spec.json")
    summary = Summary()
    options = spec["calvados"]
    if any(c["kind"] != "protein" for c in spec["components"]):
        raise BuildError("CALVADOS has no small molecules: build them in all-atom or Martini 3")
    residues_src = os.path.join(RESIDUES_DIR, RESIDUES_FILE)
    if not os.path.exists(residues_src):
        raise BuildError(f"CALVADOS 3 parameters ({RESIDUES_FILE}) are missing from {RESIDUES_DIR}")
    shutil.copy(residues_src, os.path.join(OUTPUT_DIR, "residues.csv"))

    # The whole chain: CALVADOS links consecutive residues, so a gap would become one long bond.
    full = dict(spec, fill_missing="everything", keep_crystal_water=False)
    domains_yaml, fasta, components, lengths = {}, [], [], []
    for c in spec["components"]:
        name = safe(c["name"])
        _, _, fixed = fix_protein(c, full, summary)
        chains = chains_of(fixed)
        if len(chains) != 1:
            raise BuildError(f"{c['name']} has {len(chains)} chains: CALVADOS takes one chain per input, so split it")
        pdb = os.path.join(OUTPUT_DIR, f"{name}.pdb")
        if os.path.abspath(fixed) != os.path.abspath(pdb):
            shutil.move(fixed, pdb)
        residues = residues_of(pdb)
        if c.get("plddt"):
            # PDBFixer writes B-factor 0 for residues it built: they count as disordered.
            original = {n: b for n, _, b in residues_of(c["file"])}
            residues = [(n, aa, original.get(n, 0.0)) for n, aa, _ in residues]
        lengths.append(len(residues))
        domains = domains_for(c, pdb, residues, options, summary)
        components.append((name, bool(domains)))
        if domains:
            domains_yaml[name] = domains
        fasta.append(f">{name}\n{''.join(aa for _, aa, _ in residues)}\n")
        summary.note(f"{c['name']}: {len(residues)} residues, one bead each")

    import yaml

    with open(os.path.join(OUTPUT_DIR, "domains.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(domains_yaml, f)
    with open(os.path.join(OUTPUT_DIR, "sequences.fasta"), "w", encoding="utf-8") as f:
        f.writelines(fasta)
    edge = box_edge(lengths)
    sysname = safe(spec["name"])
    config = {
        "sysname": sysname,
        "box": [edge, edge, edge],
        "temp": float(options["temperature_k"]),
        "ionic": float(options["ionic_strength_molar"]),
        "pH": float(options["ph"]),
        "topol": "center" if len(components) == 1 else "grid",
        "wfreq": 1000,
        "steps": max(int(spec["check_steps"]), 1000),
        "platform": "CPU",
        "threads": 2,
        "restart": None,
        "verbose": False,
        "random_number_seed": 1,
    }
    system = {}
    for name, restrained in components:
        entry = {"molecule_type": "protein", "nmol": 1, "restraint": restrained}
        if not restrained:
            entry["ffasta"] = "sequences.fasta"
        system[name] = entry
    comps = {
        "defaults": {
            "molecule_type": "protein", "nmol": 1, "charge_termini": "both", "fresidues": "residues.csv",
            "restraint": False, "restraint_type": "harmonic", "use_com": True, "k_harmonic": 700.0,
            "pdb_folder": ".", "fdomains": "domains.yaml", "ffasta": "sequences.fasta",
        },
        "system": system,
    }
    with open(os.path.join(OUTPUT_DIR, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    with open(os.path.join(OUTPUT_DIR, "components.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(comps, f, sort_keys=False)

    step(f"checking: {config['steps']} CALVADOS steps on the CPU")
    here = os.getcwd()
    os.chdir(OUTPUT_DIR)
    try:
        from calvados import sim

        sim.run(path=".", fconfig="config.yaml", fcomponents="components.yaml")
    except BuildError:
        raise
    except Exception as e:  # noqa: BLE001
        raise BuildError(f"CALVADOS could not build or run the system: {type(e).__name__}: {e}") from e
    finally:
        os.chdir(here)

    s = summary.data
    s["atoms"] = sum(lengths)
    s["box_nm"] = [edge, edge, edge]
    s["force_fields"] = ["CALVADOS 3 (residues_CALVADOS3.csv)", f"Debye-Hueckel screening at {options['ionic_strength_molar']} M"]
    s["solute_charge"] = round(sum(net_charge(seq.splitlines()[1]) for seq in fasta), 1)
    summary.note("implicit water and ions: salt enters as Debye-Hueckel screening; histidine charge follows the pH")
    summary.note("CALVADOS runs with a 10 fs step; its dynamics are on a faster, coarse time scale")
    for name in ("config.yaml", "components.yaml", "domains.yaml", "sequences.fasta", "residues.csv", "top.pdb"):
        if os.path.exists(os.path.join(OUTPUT_DIR, name)):
            summary.file(f"{OUTPUT_DIR}/{name}")
    for name, _ in components:
        summary.file(f"{OUTPUT_DIR}/{name}.pdb")
    # The check run's outputs: the real run starts from top.pdb, not from these.
    for leftover in (f"{sysname}.dcd", f"{sysname}.log", f"{sysname}.xml", "restart.chk", "checkpoint.pdb", "checkpoint.cif"):
        path = os.path.join(OUTPUT_DIR, leftover)
        if os.path.exists(path):
            os.remove(path)
    summary.write()
    step("done")


def net_charge(seq):
    """Charge at neutral pH with charged termini cancelling: K/R +1, D/E -1."""
    return sum(1 for a in seq if a in "KR") - sum(1 for a in seq if a in "DE")


if __name__ == "__main__":
    run_main(main)
