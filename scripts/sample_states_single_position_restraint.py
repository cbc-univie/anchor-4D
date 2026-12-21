import os
import argparse
import socket  # For getting the hostname
from openmmml import MLPotential
from openmm.app import Simulation, StateDataReporter, PDBFile, DCDReporter
from openmm import LangevinIntegrator, unit, Platform, MonteCarloBarostat, CustomExternalForce
import torch
import warnings
warnings.filterwarnings("ignore")

# Print the hostname of the node
hostname = socket.gethostname()
print(f"Running on node: {hostname}")





# --------------------------------------------------------------
# --------------------------------------------------------------
# --------------------------------------------------------------
# Function to add position restraint
0# -------------------------------------------------------------
# --------------------------------------------------------------
# --------------------------------------------------------------
def set_position_restraint(add_restraint=True, pdb: PDBFile = None, atom_species: str = "C1" , residue_name: str = "SO1", force_constant: float = 100.0, r_0: float = 0.05):
    """
        Adds a position restraint to the system for atoms of a specified species.
        Parameters:
        - add_restraint (bool): If True, adds the restraint; if False, does nothing.
        - atom_species (str): The name of the atom species to which the restraint will be applied.
        - residue_name (str): The name of the residue to which the restraint will be applied.
        - force_constant (float): The force constant for the restraint in kcal/mol/A^2.
        - r_0 (float): The equilibrium distance for the restraint in nanometers.
    """


    if not add_restraint:
        print(">>> position restraint is not added")
        return
    print(">>> position restraint is being added")

    restraint = CustomExternalForce("0.5 * k * (periodicdistance(x, y, z, x0, y0, z0) - r0)^2")

    k_value = force_constant * unit.kilocalories_per_mole / unit.angstrom**2
    restraint.addGlobalParameter("k", k_value)

    r_value = r_0 * unit.nanometer
    restraint.addGlobalParameter("r0", r_value)
    system.addForce(restraint)


    # Parameters for anchor position
    restraint.addPerParticleParameter("x0")
    restraint.addPerParticleParameter("y0")
    restraint.addPerParticleParameter("z0")

    # Anchor position for all atoms with name C
    for atom in pdb.getTopology().atoms():
        if atom.name == atom_species and atom.residue.name == residue_name:
            pos = pdb.positions[atom.index]
            # Change units from Angstrom to Nanometer
            x0 = pos.x 
            y0 = pos.y 
            z0 = pos.z 
            restraint.addParticle(atom.index, [x0, y0, z0])
            print(f"Restraint set for atom {atom.index} ({atom.name}) on coordinates: ({x0}, {y0}, {z0}) nm")





# --------------------------------------------------------------
# --------------------------------------------------------------
# Parse command-line arguments
# --------------------------------------------------------------
# --------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Run an OpenMM simulation with MLPotential."
)
parser.add_argument(
    "--lamb", type=float, required=True, help="Lambda value for the simulation."
)
parser.add_argument(
    "--pdb", type=str, required=True, help="Path to the input PDB file."
)
parser.add_argument(
    "--sim_len", type=str, required=True, help="Simulation length in picoseconds."
)
parser.add_argument(
    "--model_size", type=str, required=True, help="Model size of mace model (small/medium/large)."
)
parser.add_argument(
    "--shifting", type=str, required=True, help="Shifting style."
)
parser.add_argument(
    "--default_dtype", type=str, required=True, help="Single or double precision for energies."
)
parser.add_argument(
    "--timestep", type=float, required=True, help="Integration timestep."
)
parser.add_argument(
    "--tag", type=str, required=True, help="version tag for the simulation."
)
parser.add_argument(
    "--anchor_sol1", type=str, required=True, help="Anchor atom for solute 1."
)
parser.add_argument(
    "--anchor_sol2", type=str, required=True, help="Anchor atom for solute 2."
)
parser.add_argument(
    "--add_restraint", type=int, required=False, default=1, help="Whether to add position restraint to the anchor atoms (1 = yes, 0 = no). Default: 1."
)

args = parser.parse_args()

# Command-line inputs
lamb = args.lamb
pdb_file = args.pdb
shifting_style = args.shifting
model_size = args.model_size
default_dtype = args.default_dtype
timestep = args.timestep * unit.picoseconds #0.0005
tag = args.tag
simulation_time = float(args.sim_len) * unit.picoseconds  # Convert to picoseconds
add_restraint = args.add_restraint
if add_restraint==1:
    add_restraint = True
else:
    add_restraint = False
force_constant = 100.0  # in kcal/mol/A^2

anchor_sol1 = args.anchor_sol1
anchor_sol2 = args.anchor_sol2  

# File names
trajectory_filename = f"trajectory_lambda_{lamb:.4f}_{tag}.dcd"
energy_filename = f"output_lambda_{lamb:.4f}_{tag}.csv"

# Check if the trajectory file already exists
if os.path.exists(trajectory_filename):
    print(
        f"Trajectory file {trajectory_filename} already exists. Skipping lambda = {lamb}."
    )
    exit()

# Load the PDB file
pdb = PDBFile(pdb_file)


# Define atom groups based on residue names
atom_groups = torch.zeros(len(pdb.positions), dtype=torch.long)

for i, atom in enumerate(pdb.topology.atoms()):
    residue_name = atom.residue.name
    if residue_name in {"SO1"}:
        atom_groups[i] = 1  # Group for lignad1
    elif residue_name in {"SO2"}:
        atom_groups[i] = 2  # Group for lignad2
    else:
        atom_groups[i] = 0  # Group for solvent

print(f"Topology atoms: {[a.residue.name for a in list(pdb.topology.atoms())]}")
print(f"Atom groups: {atom_groups}")
# Check if there are any entries with value 1
if not torch.any(atom_groups == 1):
    print("Error: No atoms were assigned to group 1 (e.g., solvent). Exiting.")
    exit()

# Simulation parameters
temperature = 300 * unit.kelvin
pressure = 1.0 * unit.atmosphere
friction = 1.0 / unit.picoseconds
save_interval = 0.25 * unit.picoseconds

# Initialize the CUDA platform
platform = Platform.getPlatformByName("CUDA")

# Create the MLPotential
print(f"Running simulation for lambda = {lamb}...")
potential = MLPotential(
    "mace-alch",
    atom_groups=atom_groups,
    lamb=lamb,
    shifting_style=shifting_style,
    size=model_size,
    default_dtype=default_dtype
)

# Create the OpenMM system
system = potential.createSystem(pdb.topology)


# ------------------------------------------------------------
# ------------------------------------------------------------
# ------------------------------------------------------------
# Positions restraint for anchor atoms in solutes
# ------------------------------------------------------------
set_position_restraint(add_restraint = add_restraint, pdb=pdb, atom_species = anchor_sol1, residue_name = "SO1", force_constant = force_constant)
set_position_restraint(add_restraint = add_restraint, pdb=pdb, atom_species = anchor_sol2, residue_name = "SO2", force_constant = force_constant)
# ------------------------------------------------------------
# ------------------------------------------------------------
# ------------------------------------------------------------
# ------------------------------------------------------------

# Ensure periodic boundary conditions are enabled
assert (
    system.usesPeriodicBoundaryConditions()
), "Periodic boundary conditions are not enabled."
# Add a barostat for constant pressure
system.addForce(MonteCarloBarostat(pressure, temperature))

# Set up the Langevin integrator
integrator = LangevinIntegrator(temperature, friction, timestep)

# Set up the simulation
simulation = Simulation(pdb.topology, system, integrator, platform)
simulation.context.setPositions(pdb.positions)
simulation.context.setVelocitiesToTemperature(temperature)

# Set up reporters for DCD and energy data
simulation.reporters.append(
    DCDReporter(trajectory_filename, int(save_interval / timestep), enforcePeriodicBox=True)
)
# Run the simulation for 1 ns
simulation_steps = int(simulation_time / timestep)
print(f"Running {simulation_steps} steps ({simulation_time}) with lambda = {lamb}...")


simulation.reporters.append(
    StateDataReporter(
        energy_filename,
        int(save_interval / timestep),
        time=True,
        potentialEnergy=True,
        volume=True,
        density=True,
        speed=True,
        remainingTime=True,
        totalSteps=simulation_steps,
        temperature=True,
        progress=True,
    )
)

simulation.step(simulation_steps)
print("Simulation complete.")

# Get the final potential energy
state = simulation.context.getState(getEnergy=True)
energy = state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)

print(f"Simulation complete for lambda = {lamb}.")
print(f"Trajectory saved to {trajectory_filename}")
print(f"Energy data saved to {energy_filename}")

final_positions = simulation.context.getState(getPositions=True).getPositions()
final_pdb_filename = f"final_state_lambda_{lamb:.4f}_{tag}.pdb"

with open(final_pdb_filename, 'w') as final_pdb_file:
    PDBFile.writeFile(pdb.topology, final_positions, final_pdb_file)

print(f"Final state saved to {final_pdb_filename}")
