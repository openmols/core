"""Runs a system openmols built: equilibration, then production, on the GPU
when there is one.

    python md_run.py run.json

run.json (crates/jobs/src/md.rs, RunSpec) names the system folder, the engine,
the resolution and the lengths. While running, progress.json says how far it
is.

Runs of this length outlive the machine's uptime, so every engine checkpoints
and every run resumes: started again in a folder it has already run in, it
carries on from the last checkpoint instead of starting over. A stage that
finished is kept, and the lengths come from the files already there, so a
resumed run cannot quietly become a different one. To change a run's length,
run it in a new folder.

At the end the solute's trajectory is written as trajectory.dcd with
trajectory_top.pdb (molecules made whole; water and ions left out, lipids kept) for the app
to load, next to the engine's own full-system files.
"""

import contextlib
import json
import os
import signal
import shutil
import subprocess
import sys
import threading
import time

from md_common import BuildError, run_main, step

PROGRESS_FILE = "progress.json"
# How often the engines write a checkpoint. A run killed between checkpoints (a sleeping
# laptop, a Docker restart, a reboot) loses only the work since the last one, so this is
# the most a crash can cost. GROMACS's own default is 15 minutes.
CHECKPOINT_MINUTES = 2
# CALVADOS checkpoints ten times per call to its own runner, whatever the length asked
# for, so long runs are asked for in chunks of this many ns to keep that cost bounded.
CALVADOS_CHUNK_NS = 50.0
CALVADOS_CHECKPOINT = "restart.chk"
# Exit code for a run stopped on request, which leaves a resumable folder behind.
PAUSED_EXIT = 7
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
    steps_per_ns = int(round(1000.0 / dt))
    chunk = max(1, steps_per_ns // 20)
    equil = int(spec["equilibration_ns"] * steps_per_ns)
    # A checkpoint from a killed run in this folder: carry on from it instead of starting over.
    resumed = os.path.exists("md.chk")
    if resumed:
        sim.loadCheckpoint("md.chk")
        if restraint_index is not None and sim.currentStep >= equil:
            sim.context.setParameter("k", 0.0)  # equilibration was over: restraints were already released
        step(f"resuming from md.chk at {sim.currentStep * dt / 1000:.3f} ns")
    else:
        sim.context.setPositions(positions)
        step("minimising")
        progress.update(phase="minimising")
        sim.minimizeEnergy(maxIterations=5000)
        sim.context.setVelocitiesToTemperature(temperature)

    # Every length below counts steps from the start of the run, so a resumed run and a
    # fresh one are the same arithmetic: sim.currentStep says where we are.
    if sim.currentStep < equil:
        step(f"equilibrating {spec['equilibration_ns']} ns" + (" with the solute restrained" if restraint_index is not None else ""))
        progress.update(phase="equilibrating")
        while sim.currentStep < equil:
            sim.step(min(chunk, equil - sim.currentStep))
            progress.update(phase="equilibrating", done_ns=round(sim.currentStep * dt / 1000, 3))
            if _stopping:
                sim.saveCheckpoint("md.chk")
                raise Paused(f"equilibration stopped at {round(sim.currentStep * dt / 1000, 3)} ns")
        if restraint_index is not None:
            sim.context.setParameter("k", 0.0)

    target = equil + int(spec["production_ns"] * steps_per_ns)
    every = max(1, steps_per_ns // spec["frames_per_ns"])
    # Appending only once there is something to append to: a run killed before its first
    # frame has a checkpoint but no trajectory.
    append = resumed and os.path.exists("full.dcd")
    sim.reporters.append(app.DCDReporter("full.dcd", every, append=append))
    sim.reporters.append(app.StateDataReporter(open("md.log", "a" if append else "w"), every, step=True, time=True,
                                                potentialEnergy=True, temperature=True, volume=True, speed=True, separator="\t"))
    # A checkpoint with every frame: a kill then costs one frame, not the run.
    sim.reporters.append(app.CheckpointReporter("md.chk", every))
    if not os.path.exists("full_top.pdb"):
        with open("full_top.pdb", "w") as f:
            app.PDBFile.writeFile(topology, sim.context.getState(getPositions=True).getPositions(), f, keepIds=True)
    step(f"production {spec['production_ns']} ns, {spec['frames_per_ns']} frames per ns")
    while sim.currentStep < target:
        sim.step(min(chunk, target - sim.currentStep))
        progress.update(phase="production", done_ns=round(sim.currentStep * dt / 1000, 3))
        if _stopping:
            # A checkpoint goes out with every frame, so this loses nothing.
            sim.saveCheckpoint("md.chk")
            raise Paused(f"production stopped at {round(sim.currentStep * dt / 1000, 3)} ns")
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


# ------------------------------------------------------------------- stopping on request

class Paused(Exception):
    """The run was asked to stop and has put its checkpoint away."""


_engine = None
_stopping = False


def on_term(signum, _frame):
    """`docker stop`, passed on to the engine.

    This script is PID 1 in its container, and the kernel drops signals to PID 1 that
    have no handler: without this, a stop can only kill the run, throwing away everything
    since the last periodic checkpoint. GROMACS answers TERM by finishing the step it is
    on, writing its checkpoint and exiting, which is exactly what pausing wants.
    """
    global _stopping
    _stopping = True
    step(f"stop requested (signal {signum}): letting the engine write its checkpoint")
    if _engine is not None and _engine.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            _engine.send_signal(signal.SIGTERM)


def listen_for_stop():
    for sig in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(ValueError, OSError):  # not the main thread, or not supported
            signal.signal(sig, on_term)


def gmx(args, what):
    """Run a GROMACS command, as a child this script can pass a stop signal to."""
    global _engine
    _engine = subprocess.Popen(["gmx", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        out, err = _engine.communicate()
        code = _engine.returncode
    finally:
        _engine = None
    if _stopping:
        # mdrun answers TERM by checkpointing and exiting non-zero: a stop we asked for,
        # not a failure, and the only way to tell them apart is that we asked.
        raise Paused(f"{what} stopped on request")
    if code != 0:
        tail = [l for l in (err or "").splitlines() if l.strip()][-8:]
        raise BuildError(f"GROMACS {what} failed: " + " | ".join(tail))
    return subprocess.CompletedProcess(args, code, out, err)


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
    # mdrun picks the GPU itself when one is visible; -update gpu only where supported.
    args = ["mdrun", "-deffnm", name, "-cpt", str(CHECKPOINT_MINUTES)]
    if os.path.exists(f"{name}.cpt"):
        # A killed run (a sleeping laptop, a Docker restart, a reboot) carries on from its checkpoint.
        step(f"resuming {phase} from {name}.cpt")
        args += ["-cpi", f"{name}.cpt"]
    try:
        gmx(args, f"mdrun ({phase})")
    except Paused:
        # Said again with the ns, which only this function knows.
        raise Paused(
            f"{phase} stopped at {progress.data.get('done_ns')} ns of {progress.data.get('total_ns')} ns"
        ) from None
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
    # A stage whose final structure is already there was finished by an earlier attempt in
    # this folder: keep it, and let mdrun carry on from the checkpoint of the stage that
    # was interrupted. A .tpr is kept too, so a resumed run cannot silently change length.
    if os.path.exists("em.log"):
        step("minimisation: already done here, keeping em.gro")
    elif os.path.exists("em.gro"):
        # Copied from the build folder, where the same system was minimised as its check.
        step("minimisation: using the build's minimised em.gro")
    else:
        step("minimising")
        progress.update(phase="minimising")
        gmx(["grompp", "-f", "em.mdp", "-c", "conf.gro", "-p", "topol.top", "-o", "em.tpr", "-maxwarn", "2"], "grompp (minimisation)")
        gmx(["mdrun", "-deffnm", "em"], "minimisation")
    start = "em.gro"
    base = 0.0
    if spec["equilibration_ns"] > 0:
        if os.path.exists("eq.gro"):
            step("equilibration: already done, keeping eq.gro")
        else:
            steps = int(spec["equilibration_ns"] * steps_per_ns)
            with open("eq.mdp", "w", encoding="utf-8") as f:
                # martinize2 writes Martini restraints with a POSRES_FC macro: define its force constant.
                define = "-DPOSRES -DPOSRES_FC=1000" if martini else "-DPOSRES"
                # Equilibration is short: write at least ten times over it, or it reports nothing at all.
                eq_common = dict(common, nstlog=max(1, min(nstout * 10, steps // 10)))
                f.write(f"define = {define}\n" + template.format(nsteps=steps, nstout=nstout * 10, gen_vel="yes",
                                                                 continuation="no", **eq_common))
            if not os.path.exists("eq.tpr"):
                gmx(["grompp", "-f", "eq.mdp", "-c", start, "-r", start, "-p", "topol.top", "-o", "eq.tpr", "-maxwarn", "2"], "grompp (equilibration)")
            step(f"equilibrating {spec['equilibration_ns']} ns with the solute restrained")
            mdrun("eq", progress, "equilibrating", 0.0, dt)
        start, base = "eq.gro", spec["equilibration_ns"]
    if os.path.exists("md.gro"):
        step("production: already done, keeping md.gro")
    else:
        steps = int(spec["production_ns"] * steps_per_ns)
        with open("md.mdp", "w", encoding="utf-8") as f:
            f.write(template.format(nsteps=steps, nstout=nstout, gen_vel="no" if base else "yes",
                                    continuation="yes" if base and not martini else "no", **common))
        if not os.path.exists("md.tpr"):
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


def calvados_done_steps(log):
    """Steps already in CALVADOS's log: where a resumed run carries on from. Its step
    counter comes back with the checkpoint, so these are counted from the start."""
    try:
        lines = [l for l in open(log, encoding="utf-8").read().splitlines() if l and not l.startswith("#")]
        return int(lines[-1].split("\t")[0]) if lines else 0
    except (OSError, ValueError, IndexError):
        return 0


def run_calvados(spec, progress):
    import yaml

    folder = spec["system_dir"]
    config_path = os.path.join(folder, "config.yaml")
    config = yaml.safe_load(open(config_path, encoding="utf-8"))
    steps_per_ns = 100_000  # 10 fs, fixed by CALVADOS
    total = spec["production_ns"] + spec["equilibration_ns"]
    total_steps = int(total * steps_per_ns)
    config["wfreq"] = max(1, steps_per_ns // spec["frames_per_ns"])
    config["logfreq"] = config["wfreq"]
    config["temp"] = float(spec["temperature_k"])
    # CALVADOS restarts from a checkpoint of its own when one is there, and appends to the
    # trajectory and log; without the file it starts fresh and says so.
    config["restart"] = "checkpoint"
    config["frestart"] = CALVADOS_CHECKPOINT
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
    sysname = config["sysname"]
    log = os.path.abspath(os.path.join(folder, f"{sysname}.log"))  # read after os.chdir(folder) below
    checkpoint = os.path.join(folder, CALVADOS_CHECKPOINT)
    # CALVADOS refuses a checkpoint with no trajectory to append to; that pair can only
    # come from a run killed before its first frame, and starting over is the way out.
    if os.path.exists(checkpoint) and not os.path.exists(os.path.join(folder, f"{sysname}.dcd")):
        os.remove(checkpoint)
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
    try:
        from calvados import sim

        while True:
            done = calvados_done_steps(log)
            left = total_steps - done
            if left <= 0:
                break
            if done:
                step(f"resuming CALVADOS from {CALVADOS_CHECKPOINT} at {done / steps_per_ns:.3f} ns")
            config["steps"] = int(min(CALVADOS_CHUNK_NS * steps_per_ns, left))
            with open(config_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(config, f, sort_keys=False)
            os.chdir(folder)
            try:
                sim.run(path=".", fconfig="config.yaml", fcomponents="components.yaml")
            finally:
                os.chdir(here)
            if calvados_done_steps(log) <= done:
                raise BuildError(f"CALVADOS stopped making progress at {done / steps_per_ns:.3f} ns of {total} ns")
            if _stopping:
                # CALVADOS runs in this process, so a stop waits for the chunk it is on.
                raise Paused(f"CALVADOS stopped at {calvados_done_steps(log) / steps_per_ns:.3f} ns of {total} ns")
    finally:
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
    split_chains(solute)
    solute.save_dcd(TRAJECTORY)
    solute[0].save_pdb(TRAJECTORY_TOPOLOGY)
    return solute.n_frames, solute.n_atoms


# A Martini backbone bond is 0.35 nm; nothing within one chain comes close to this.
CHAIN_BREAK_NM = 0.8


def split_chains(traj):
    """Give each protein chain its own chain id, in place.

    GROMACS writes no chain column, so a fibril of eight stacked copies arrives as one
    chain: the app then paints it one colour and can draw the trace from the end of one
    layer into the start of the next. Consecutive residues of one chain are a bond apart,
    so a long jump between them is a chain break. Residues with no backbone bead (lipids,
    ligands) are left together after the protein, each already its own residue.
    """
    import mdtraj

    top = traj.topology
    if top.n_chains > 1:
        return  # the engine already told us the chains
    xyz = traj.xyz[0]

    def bead(residue):
        for atom in residue.atoms:
            if atom.name in ("BB", "CA"):
                return xyz[atom.index]
        return None

    fresh = mdtraj.Topology()
    chain = fresh.add_chain()
    previous = None
    for residue in top.residues:
        here = bead(residue)
        if previous is not None and (here is None or ((here - previous) ** 2).sum() ** 0.5 > CHAIN_BREAK_NM):
            chain = fresh.add_chain()
        new = fresh.add_residue(residue.name, chain, residue.resSeq)
        for atom in residue.atoms:
            fresh.add_atom(atom.name, atom.element, new)
        previous = here
    if fresh.n_chains > 1:
        step(f"chains: {fresh.n_chains} found by backbone breaks (the file carried none)")
    traj.topology = fresh


def snapshot(spec):
    """The frames written so far, for the app to load, while the run goes on.

    Nothing of the run's own is touched: the trajectory is copied before it is read (the
    engine is appending to it, and the last frame may be half written), and only
    `trajectory.dcd`, `trajectory_top.pdb` and `snapshot.json` are written.
    """
    folder = spec["system_dir"]
    if spec["resolution"] == "calvados":
        import yaml

        sysname = yaml.safe_load(open(os.path.join(folder, "config.yaml"), encoding="utf-8"))["sysname"]
        trajectory, topology = os.path.join(folder, f"{sysname}.dcd"), os.path.join(folder, "top.pdb")
    elif spec["engine"] == "gromacs":
        if not os.path.exists("md.xtc"):
            raise BuildError("no frames yet: production has not started")
        shutil.copy("md.xtc", "snapshot.xtc")  # a still copy of a file being appended to
        gmx_stdin(["trjconv", "-s", "md.tpr", "-f", "snapshot.xtc", "-o", "snapshot_whole.xtc", "-pbc", "mol"],
                  "0\n", "trjconv (snapshot)")
        if not os.path.exists("md_top.pdb"):
            start = "eq.gro" if os.path.exists("eq.gro") else "em.gro"
            gmx_stdin(["trjconv", "-s", "md.tpr", "-f", start, "-o", "md_top.pdb", "-pbc", "mol"], "0\n", "trjconv (topology)")
        trajectory, topology = "snapshot_whole.xtc", "md_top.pdb"
    else:
        if not os.path.exists("full.dcd"):
            raise BuildError("no frames yet: production has not started")
        shutil.copy("full.dcd", "snapshot.dcd")
        trajectory, topology = "snapshot.dcd", "full_top.pdb"
    frames, atoms = write_app_trajectory(trajectory, topology, spec, 0.0)
    done = json.load(open(PROGRESS_FILE, encoding="utf-8")) if os.path.exists(PROGRESS_FILE) else {}
    with open("snapshot.json", "w", encoding="utf-8") as f:
        json.dump({"frames": frames, "atoms": atoms, "done_ns": done.get("done_ns"),
                   "total_ns": done.get("total_ns"), "trajectory": TRAJECTORY,
                   "topology": TRAJECTORY_TOPOLOGY}, f, indent=2)
    step(f"{frames} frames of {atoms} atoms, to {done.get('done_ns', '?')} ns")


def main():
    spec = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "run.json", encoding="utf-8"))
    if "--snapshot" in sys.argv:
        snapshot(spec)
        return
    listen_for_stop()
    total = spec["equilibration_ns"] + spec["production_ns"]
    progress = Progress(total)
    progress.update()
    started = time.time()
    resolution, engine = spec["resolution"], spec["engine"]
    skip = 0.0
    try:
        if resolution == "calvados":
            trajectory, topology = run_calvados(spec, progress)
            skip = spec["equilibration_ns"]
        elif engine == "gromacs":
            trajectory, topology = run_gromacs(spec, progress)
        elif resolution == "martini3":
            trajectory, topology = openmm_martini(spec, progress)
        else:
            trajectory, topology = openmm_all_atom(spec, progress)
    except Paused as paused:
        # Not a failure: this folder is ready to be taken up again. A code of its own, so a
        # pause is told from a crash even when it was not the app that asked for one.
        progress.update(phase="paused")
        step(f"paused: {paused}. Resume carries on from the checkpoint in this folder")
        sys.exit(PAUSED_EXIT)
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
