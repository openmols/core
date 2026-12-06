"""Runs a system openmols built: equilibration, then production, on the GPU
when there is one.

    python md_run.py run.json

run.json (crates/jobs/src/md.rs, RunSpec) names the system folder, the engine,
the resolution and the lengths. While running, progress.json says how far it
is; at the end the solute's trajectory is written as trajectory.dcd with
trajectory_top.pdb (molecules made whole; water and ions left out, lipids kept) for the app
to load, next to the engine's own full-system files.
"""

import json
import os
import shutil
import subprocess
import sys
import threading
import time

from md_common import BuildError, run_main, step

PROGRESS_FILE = "progress.json"
TRAJECTORY = "trajectory.dcd"
TRAJECTORY_TOPOLOGY = "trajectory_top.pdb"
NOT_SOLUTE = {"HOH", "WAT", "SOL", "W", "NA", "CL", "Na+", "Cl-", "SOD", "CLA", "K", "POT", "TIP3"}


class Progress:
    def __init__(self, total_ns):
        self.total_ns = total_ns
        self.started = time.time()
        self.dynamics = None  # (time, ns) when dynamics began
        self.data = {"phase": "starting", "done_ns": 0.0, "total_ns": total_ns, "ns_per_day": None,
                     "eta_s": None, "platform": None}

    def update(self, **fields):
        self.data.update(fields)
        done = self.data["done_ns"]
        # Speed counts dynamics only: minimisation (or a sleeping laptop before it) is not ns/day.
        if self.data["phase"] in ("equilibrating", "production") and self.dynamics is None:
            self.dynamics = (time.time(), done)
        elapsed = time.time() - self.dynamics[0] if self.dynamics else 0
        if self.dynamics and done > self.dynamics[1] and elapsed > 0:
            rate = (done - self.dynamics[1]) / elapsed * 86400
            self.data["ns_per_day"] = round(rate, 2)
            self.data["eta_s"] = round((self.total_ns - done) / rate * 86400)
        tmp = PROGRESS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f)
        os.replace(tmp, PROGRESS_FILE)


# --------------------------------------------------------------------------- OpenMM


def openmm_platform():
    import openmm as mm

    for name in ("CUDA", "OpenCL", "CPU"):
        try:
            platform = mm.Platform.getPlatformByName(name)
            if name != "CPU":
                # Probe: a platform can be listed without a usable device.
                system = mm.System()
                system.addParticle(1.0)
                mm.Context(system, mm.VerletIntegrator(0.001), platform)
            return platform
        except Exception:  # noqa: BLE001 - try the next one
            continue
    raise BuildError("OpenMM has no usable platform")


def repartition_hydrogens(system, topology, target=3.024):
    """Heavier hydrogens (mass taken from the atom they are bonded to) so a 4 fs step is stable."""
    import openmm.unit as u

    water = {a.index for a in topology.atoms() if a.residue.name in NOT_SOLUTE}
    for i in range(system.getNumConstraints()):
        a, b, _ = system.getConstraintParameters(i)
        ma = system.getParticleMass(a).value_in_unit(u.dalton)
        mb = system.getParticleMass(b).value_in_unit(u.dalton)
        if a in water or b in water:
            continue
        h, heavy = (a, b) if ma < mb else (b, a)
        mh = min(ma, mb)
        if 0.5 < mh < 1.5:
            shift = target - mh
            system.setParticleMass(h, target * u.dalton)
            system.setParticleMass(heavy, system.getParticleMass(heavy) - shift * u.dalton)


def solute_restraints(system, topology, positions, k=1000.0):
    """Holds solute heavy atoms near their start while water and lipids settle."""
    import openmm as mm

    force = mm.CustomExternalForce("k*periodicdistance(x, y, z, x0, y0, z0)^2")
    force.addGlobalParameter("k", k)
    for name in ("x0", "y0", "z0"):
        force.addPerParticleParameter(name)
    lipids_or_solvent = NOT_SOLUTE | LIPID_RESIDUES
    for atom in topology.atoms():
        if atom.residue.name in lipids_or_solvent or atom.element is None or atom.element.symbol == "H":
            continue
        p = positions[atom.index]
        force.addParticle(atom.index, [p[0], p[1], p[2]])
    return system.addForce(force)


def has_membrane(topology):
    return any(r.name in LIPID_RESIDUES for r in topology.residues())


def run_openmm(spec, system, topology, positions, progress, martini=False):
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u

    temperature = spec["temperature_k"] * u.kelvin
    dt = spec["timestep_fs"] / 1000.0
    if not martini and spec["timestep_fs"] > 2.5:
        repartition_hydrogens(system, topology)
    membrane = has_membrane(topology)
    if membrane:
        barostat = mm.MonteCarloMembraneBarostat(1 * u.bar, 0 * u.bar * u.nanometer, temperature,
                                                 mm.MonteCarloMembraneBarostat.XYIsotropic, mm.MonteCarloMembraneBarostat.ZFree)
    else:
        barostat = mm.MonteCarloBarostat(1 * u.bar, temperature)
    system.addForce(barostat)
    restraint_index = solute_restraints(system, topology, positions) if spec["equilibration_ns"] > 0 and not martini else None
    friction = (10 if martini else 1) / u.picosecond
    integrator = mm.LangevinMiddleIntegrator(temperature, friction, dt * u.picoseconds)
    platform = openmm_platform()
    progress.update(platform=platform.getName())
    step(f"OpenMM on {platform.getName()}")
    sim = app.Simulation(topology, system, integrator, platform)
    sim.context.setPositions(positions)
    step("minimising")
    progress.update(phase="minimising")
    sim.minimizeEnergy(maxIterations=5000)
    sim.context.setVelocitiesToTemperature(temperature)

    steps_per_ns = int(round(1000.0 / dt))
    chunk = max(1, steps_per_ns // 20)
    equil = int(spec["equilibration_ns"] * steps_per_ns)
    if equil:
        step(f"equilibrating {spec['equilibration_ns']} ns" + (" with the solute restrained" if restraint_index is not None else ""))
        progress.update(phase="equilibrating")
        done = 0
        while done < equil:
            n = min(chunk, equil - done)
            sim.step(n)
            done += n
            progress.update(phase="equilibrating", done_ns=round(done / steps_per_ns, 3))
        if restraint_index is not None:
            sim.context.setParameter("k", 0.0)

    prod = int(spec["production_ns"] * steps_per_ns)
    every = max(1, steps_per_ns // spec["frames_per_ns"])
    sim.reporters.append(app.DCDReporter("full.dcd", every))
    sim.reporters.append(app.StateDataReporter("md.log", every, step=True, time=True, potentialEnergy=True,
                                                temperature=True, volume=True, speed=True, separator="\t"))
    sim.reporters.append(app.CheckpointReporter("md.chk", every * 50))
    with open("full_top.pdb", "w") as f:
        app.PDBFile.writeFile(topology, sim.context.getState(getPositions=True).getPositions(), f, keepIds=True)
    step(f"production {spec['production_ns']} ns, {spec['frames_per_ns']} frames per ns")
    done = 0
    base = spec["equilibration_ns"]
    while done < prod:
        n = min(chunk, prod - done)
        sim.step(n)
        done += n
        progress.update(phase="production", done_ns=round(base + done / steps_per_ns, 3))
    return "full.dcd", "full_top.pdb"


def openmm_all_atom(spec, progress):
    import openmm as mm
    import openmm.app as app

    folder = spec["system_dir"]
    system = mm.XmlSerializer.deserialize(open(os.path.join(folder, "system.xml"), encoding="utf-8").read())
    pdb = app.PDBFile(os.path.join(folder, "system.pdb"))
    # Built for the check with no barostat: drop any left over, then add ours.
    for i in reversed(range(system.getNumForces())):
        if isinstance(system.getForce(i), (mm.MonteCarloBarostat, mm.MonteCarloMembraneBarostat)):
            system.removeForce(i)
    return run_openmm(spec, system, pdb.topology, pdb.positions, progress)


def openmm_martini(spec, progress):
    import openmm.app as app
    import openmm.unit as u
    from martini_openmm import martini

    folder = spec["system_dir"]
    gro = app.GromacsGroFile(os.path.join(folder, "conf.gro"))
    top = martini.MartiniTopFile(os.path.join(folder, "topol.top"), periodicBoxVectors=gro.getPeriodicBoxVectors(),
                                 includeDir=folder, epsilon_r=15.0)
    system = top.create_system(nonbonded_cutoff=1.1 * u.nanometer)
    return run_openmm(spec, system, top.topology, gro.positions, progress, martini=True)


# --------------------------------------------------------------------------- GROMACS


MDP_AA = """integrator = md
dt = {dt}
nsteps = {nsteps}
nstxout-compressed = {nstout}
compressed-x-grps = System
nstlog = {nstlog}
nstenergy = {nstlog}
cutoff-scheme = Verlet
coulombtype = PME
rcoulomb = 1.2
rvdw = 1.2
vdw-modifier = {vdw_modifier}
rvdw-switch = {rvdw_switch}
constraints = h-bonds
constraint-algorithm = LINCS
tcoupl = V-rescale
tc-grps = System
tau-t = 1.0
ref-t = {temp}
pcoupl = C-rescale
pcoupltype = {pcoupltype}
tau-p = 5.0
ref-p = 1.0 1.0
compressibility = 4.5e-5 4.5e-5
refcoord-scaling = com
gen-vel = {gen_vel}
gen-temp = {temp}
continuation = {continuation}
"""

MDP_MARTINI = """integrator = md
dt = {dt}
nsteps = {nsteps}
nstxout-compressed = {nstout}
nstlog = {nstlog}
nstenergy = {nstlog}
cutoff-scheme = Verlet
nstlist = 20
coulombtype = reaction-field
rcoulomb = 1.1
epsilon_r = 15
epsilon_rf = 0
vdw_type = cutoff
vdw-modifier = Potential-shift-verlet
rvdw = 1.1
tcoupl = V-rescale
tc-grps = System
tau-t = 1.0
ref-t = {temp}
pcoupl = C-rescale
pcoupltype = {pcoupltype}
tau-p = 4.0
ref-p = 1.0 1.0
compressibility = 3e-4 3e-4
refcoord-scaling = com
gen-vel = {gen_vel}
gen-temp = {temp}
continuation = {continuation}
"""


def gmx(args, what):
    result = subprocess.run(["gmx", *args], capture_output=True, text=True)
    if result.returncode != 0:
        tail = [l for l in (result.stderr or "").splitlines() if l.strip()][-8:]
        raise BuildError(f"GROMACS {what} failed: " + " | ".join(tail))
    return result


def watch_gromacs(log, progress, phase, base_ns, dt_ps, stop):
    """Reads mdrun's log for the latest step, until told to stop."""
    while not stop.is_set():
        try:
            lines = open(log, encoding="utf-8", errors="replace").read().splitlines()
            for i in range(len(lines) - 1, 0, -1):
                if lines[i - 1].split()[:2] == ["Step", "Time"]:
                    done_step = int(lines[i].split()[0])
                    progress.update(phase=phase, done_ns=round(base_ns + done_step * dt_ps / 1000, 3))
                    break
        except (OSError, ValueError, IndexError):
            pass
        stop.wait(10)


def mdrun(name, progress, phase, base_ns, dt_ps):
    stop = threading.Event()
    watcher = threading.Thread(target=watch_gromacs, args=(f"{name}.log", progress, phase, base_ns, dt_ps, stop), daemon=True)
    watcher.start()
    try:
        # mdrun picks the GPU itself when one is visible; -update gpu only where supported.
        gmx(["mdrun", "-deffnm", name], f"mdrun ({phase})")
    finally:
        stop.set()
        watcher.join()
    for line in open(f"{name}.log", encoding="utf-8", errors="replace"):
        if "GPU" in line and "selected" in line.lower():
            progress.update(platform="GROMACS on GPU")
            break
    else:
        progress.update(platform=progress.data.get("platform") or "GROMACS")


def run_gromacs(spec, progress):
    if not shutil.which("gmx"):
        raise BuildError("GROMACS is not in this image")
    folder = spec["system_dir"]
    for name in os.listdir(folder):
        if name.endswith((".itp", ".top", ".gro", ".mdp")):
            shutil.copy(os.path.join(folder, name), name)
    martini = spec["resolution"] == "martini3"
    dt = spec["timestep_fs"] / 1000.0
    steps_per_ns = int(round(1000.0 / dt))
    nstout = max(1, steps_per_ns // spec["frames_per_ns"])
    membrane = gro_has_lipids("conf.gro")
    charmm = "charmm" in open("topol.top", encoding="utf-8", errors="replace").read(4000).lower()
    template = MDP_MARTINI if martini else MDP_AA
    common = dict(dt=dt, temp=spec["temperature_k"], nstlog=nstout,
                  pcoupltype="semiisotropic" if membrane else "isotropic",
                  vdw_modifier="force-switch" if charmm else "potential-shift", rvdw_switch="1.0" if charmm else "0")
    if not martini and spec["timestep_fs"] > 2.5:
        raise BuildError("a 4 fs step needs heavy hydrogens, which this version adds for OpenMM only: use 2 fs with GROMACS")
    step("minimising")
    progress.update(phase="minimising")
    gmx(["grompp", "-f", "em.mdp", "-c", "conf.gro", "-p", "topol.top", "-o", "em.tpr", "-maxwarn", "2"], "grompp (minimisation)")
    gmx(["mdrun", "-deffnm", "em"], "minimisation")
    start = "em.gro"
    base = 0.0
    if spec["equilibration_ns"] > 0:
        steps = int(spec["equilibration_ns"] * steps_per_ns)
        with open("eq.mdp", "w", encoding="utf-8") as f:
            f.write("define = -DPOSRES\n" + template.format(nsteps=steps, nstout=nstout * 10, gen_vel="yes", continuation="no", **common))
        gmx(["grompp", "-f", "eq.mdp", "-c", start, "-r", start, "-p", "topol.top", "-o", "eq.tpr", "-maxwarn", "2"], "grompp (equilibration)")
        step(f"equilibrating {spec['equilibration_ns']} ns with the solute restrained")
        mdrun("eq", progress, "equilibrating", 0.0, dt)
        start, base = "eq.gro", spec["equilibration_ns"]
    steps = int(spec["production_ns"] * steps_per_ns)
    with open("md.mdp", "w", encoding="utf-8") as f:
        f.write(template.format(nsteps=steps, nstout=nstout, gen_vel="no" if base else "yes",
                                continuation="yes" if base and not martini else "no", **common))
    gmx(["grompp", "-f", "md.mdp", "-c", start, "-p", "topol.top", "-o", "md.tpr", "-maxwarn", "2"]
        + (["-t", "eq.cpt"] if base else []), "grompp (production)")
    step(f"production {spec['production_ns']} ns")
    mdrun("md", progress, "production", base, dt)
    # Molecules whole across the box edge, for viewing.
    gmx_stdin(["trjconv", "-s", "md.tpr", "-f", "md.xtc", "-o", "md_whole.xtc", "-pbc", "mol"], "0\n", "trjconv")
    gmx_stdin(["trjconv", "-s", "md.tpr", "-f", start, "-o", "md_top.pdb", "-pbc", "mol"], "0\n", "trjconv (topology)")
    return "md_whole.xtc", "md_top.pdb"


LIPID_RESIDUES = {"POPC", "POPE", "POPS", "POPG", "POPA", "DOPC", "DOPE", "DOPS", "DOPG", "DPPC", "DPPE", "DMPC", "DLPC",
                  "DLPE", "CHL1", "PA", "PC", "PE", "PS", "PGR", "OL", "CHL",
                  # OpenMM's addMembrane and PDB files keep three letters (POPE -> POP).
                  "POP", "DOP", "DPP", "DMP", "DLP"}


def gro_has_lipids(gro):
    """A membrane needs semi-isotropic pressure coupling: tell from the residue names
    (CHARMM and Martini name the lipid, AMBER Lipid21 names its head and tails)."""
    lines = open(gro, encoding="utf-8", errors="replace").read().splitlines()[2:-1]
    return any(line[5:10].strip() in LIPID_RESIDUES for line in lines)


def gmx_stdin(args, stdin, what):
    result = subprocess.run(["gmx", *args], input=stdin, capture_output=True, text=True)
    if result.returncode != 0:
        raise BuildError(f"GROMACS {what} failed: " + " | ".join(result.stderr.splitlines()[-5:]))


# --------------------------------------------------------------------------- CALVADOS


def run_calvados(spec, progress):
    import yaml

    folder = spec["system_dir"]
    config_path = os.path.join(folder, "config.yaml")
    config = yaml.safe_load(open(config_path, encoding="utf-8"))
    steps_per_ns = 100_000  # 10 fs, fixed by CALVADOS
    total = spec["production_ns"] + spec["equilibration_ns"]
    config["steps"] = int(total * steps_per_ns)
    config["wfreq"] = max(1, steps_per_ns // spec["frames_per_ns"])
    config["logfreq"] = config["wfreq"]
    config["temp"] = float(spec["temperature_k"])
    config["restart"] = None
    config["random_number_seed"] = None
    try:
        import openmm as mm

        mm.Platform.getPlatformByName("CUDA")
        system = mm.System()
        system.addParticle(1.0)
        mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"))
        config["platform"] = "CUDA"
    except Exception:  # noqa: BLE001 - no GPU: run on the CPU
        config["platform"] = "CPU"
        config["threads"] = max(1, os.cpu_count() or 1)
    progress.update(platform=f"CALVADOS on {config['platform']}")
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    sysname = config["sysname"]
    log = os.path.join(folder, f"{sysname}.log")
    stop = threading.Event()

    def watch():
        while not stop.is_set():
            try:
                lines = [l for l in open(log, encoding="utf-8").read().splitlines() if l and not l.startswith("#")]
                if lines:
                    done = int(lines[-1].split("\t")[0])
                    progress.update(phase="production", done_ns=round(done / steps_per_ns, 3))
            except (OSError, ValueError):
                pass
            stop.wait(10)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    here = os.getcwd()
    step(f"CALVADOS {total} ns on {config['platform']}")
    os.chdir(folder)
    try:
        from calvados import sim

        sim.run(path=".", fconfig="config.yaml", fcomponents="components.yaml")
    finally:
        os.chdir(here)
        stop.set()
        watcher.join()
    if spec["equilibration_ns"] > 0:
        print("note: CALVADOS has no restrained equilibration; its first "
              f"{spec['equilibration_ns']} ns are left out of the trajectory the app loads", flush=True)
    return os.path.join(folder, f"{sysname}.dcd"), os.path.join(folder, "top.pdb")


# --------------------------------------------------------------------------- trajectory for the app


def write_app_trajectory(trajectory, topology, spec, skip_ns):
    """Everything but water and ions (so a membrane stays with its protein), molecules whole, as DCD + PDB."""
    import mdtraj

    step("writing the trajectory for openmols")
    traj = mdtraj.load(trajectory, top=topology)
    if skip_ns > 0:
        per_ns = spec["frames_per_ns"]
        traj = traj[int(skip_ns * per_ns):]
    keep = [a.index for a in traj.topology.atoms if a.residue.name not in NOT_SOLUTE]
    if not keep:
        raise BuildError("the trajectory has no solute atoms to keep")
    solute = traj.atom_slice(keep)
    try:
        solute.image_molecules(inplace=True)
    except Exception:  # noqa: BLE001 - CG topologies without bonds: leave as written
        pass
    solute.save_dcd(TRAJECTORY)
    solute[0].save_pdb(TRAJECTORY_TOPOLOGY)
    return solute.n_frames, solute.n_atoms


def main():
    spec = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "run.json", encoding="utf-8"))
    total = spec["equilibration_ns"] + spec["production_ns"]
    progress = Progress(total)
    progress.update()
    started = time.time()
    resolution, engine = spec["resolution"], spec["engine"]
    skip = 0.0
    if resolution == "calvados":
        trajectory, topology = run_calvados(spec, progress)
        skip = spec["equilibration_ns"]
    elif engine == "gromacs":
        trajectory, topology = run_gromacs(spec, progress)
    elif resolution == "martini3":
        trajectory, topology = openmm_martini(spec, progress)
    else:
        trajectory, topology = openmm_all_atom(spec, progress)
    frames, atoms = write_app_trajectory(trajectory, topology, spec, skip)
    hours = (time.time() - started) / 3600
    progress.update(phase="done", done_ns=total)
    with open("run_summary.json", "w", encoding="utf-8") as f:
        json.dump({"frames": frames, "atoms": atoms, "hours": round(hours, 3), "platform": progress.data.get("platform"),
                   "ns_per_day": progress.data.get("ns_per_day"), "trajectory": TRAJECTORY,
                   "topology": TRAJECTORY_TOPOLOGY, "full_trajectory": trajectory}, f, indent=2)
    step(f"done: {frames} frames of {atoms} atoms in {hours:.2f} h")


if __name__ == "__main__":
    run_main(main)
