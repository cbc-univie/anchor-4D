import yaml
import os
import numpy as np
import MDAnalysis as mda
import argparse
import socket  # For getting the hostname
from openmmml import MLPotential
from openmm.app import Simulation, StateDataReporter, PDBFile, DCDReporter
from openmm import LangevinIntegrator, unit, Platform, MonteCarloBarostat, CustomExternalForce, CustomBondForce, CustomAngleForce, CustomTorsionForce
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
# -------------------------------------------------------------
# --------------------------------------------------------------
# --------------------------------------------------------------
def set_position_restraint(system, add_restraint=True, pdb: PDBFile = None, atom_species: str = "H1" , residue_name: str = "DUM", force_constant: float = 1000.0, r_0: float = 0.005):
    """
        Adds a position restraint to the system for atoms of a specified species.
        Parameters:
        - system: The OpenMM system to which the restraint force is added.
        - add_restraint (bool): If True, adds the restraint; if False, does nothing.
        - pdb (PDBFile): PDB file providing topology and reference positions.
        - atom_species (str): The name of the atom species to which the restraint will be applied.
        - residue_name (str): The name of the residue to which the restraint will be applied.
        - force_constant (float): The force constant for the restraint in kcal/mol/A^2.
        - r_0 (float): The equilibrium distance for the restraint in nanometers.
    """


    if not add_restraint:
        return
    print(">>> position restraint is being added")
    # restraint = CustomExternalForce(
    #     "k * periodicdistance(x, y, z, x0, y0, z0)^2"
    # )
    restraint = CustomExternalForce("0.5 * k * (periodicdistance(x, y, z, x0, y0, z0) - r0)^2")

    k_value = force_constant * unit.kilocalories_per_mole / unit.angstrom**2
    restraint.addGlobalParameter("k", k_value)

    r_value = r_0 * unit.nanometer
    restraint.addGlobalParameter("r0", r_value)
    system.addForce(restraint)

    # Force constant (kJ/mol/nm^2)
    
    # restraint.addGlobalParameter("k", k_value)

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
            # system.addForce(restraint)
            print(f"Restraint set for atom {atom.index} ({atom.name}) on coordinates: ({x0}, {y0}, {z0}) nm")




def set_distance_restraint(
        flat_bottom: bool,
        system, pdb: PDBFile = None,
        res1_name="DUM", atom1_name="C1",
        res2_name="SO1", atom2_name="C2",
        force_constant=200.0,
        d_0=0.1):

    print(">>> Adding distance restraint")

    if flat_bottom:
        expr = "step(r-d_0)*0.5*k_dist*(r-d_0)^2"
    else:
        expr = "0.5*k_dist*(r-d_0)^2"
    restraint = CustomBondForce(expr)

    k_val = force_constant * unit.kilocalories_per_mole / unit.angstrom**2
    k_val = k_val.value_in_unit(unit.kilojoule_per_mole / unit.nanometer**2)
    d_0 = d_0 * unit.nanometer

    # restraint.addGlobalParameter("k_dist", k_val)
    # restraint.addGlobalParameter("d_0", d_0)

    restraint.addPerBondParameter("d_0")
    restraint.addPerBondParameter("k_dist")

    atom1_idx = None
    atom2_idx = None

    for atom in pdb.getTopology().atoms():

        if (atom.residue.name == res1_name and
            atom.name == atom1_name and
            atom1_idx is None):
            atom1_idx = atom.index

        if (atom.residue.name == res2_name and
            atom.name == atom2_name and
            atom2_idx is None):
            atom2_idx = atom.index

    if atom1_idx is None or atom2_idx is None:
        raise ValueError("Could not find atoms for distance restraint")

    restraint.addBond(atom1_idx, atom2_idx, [d_0, k_val])

    system.addForce(restraint)

    print(f"Distance restraint set between "
          f"{res1_name}:{atom1_name} (index {atom1_idx}) and "
          f"{res2_name}:{atom2_name} (index {atom2_idx})")


def set_angle_restraint(system, pdb: PDBFile = None,
                        res1_name="LIG", atom1_name="C1",
                        res2_name="LIG", atom2_name="C2",
                        res3_name="DUM", atom3_name="H1",
                        k_angle=100.0,
                        theta0_deg=120.0):

    print(">>> Adding angle restraint")

    atomA = atomB = atomC = None

    for atom in pdb.getTopology().atoms():

        if (atom.residue.name == res1_name and
            atom.name == atom1_name and
            atomA is None):
            atomA = atom.index
        
        if (atom.residue.name == res2_name and
            atom.name == atom2_name and
            atomB is None):
            atomB = atom.index
        
        if (atom.residue.name == res3_name and
            atom.name == atom3_name and
            atomC is None):
            atomC = atom.index

    if None in (atomA, atomB, atomC):
        raise ValueError("Could not find atoms for angle restraint")

    # harmonic angle potential
    force = CustomAngleForce("0.5*k*(theta-theta0)^2")

    force.addPerAngleParameter("k")
    force.addPerAngleParameter("theta0")

    k_val = (k_angle * unit.kilojoule_per_mole / unit.radian**2)\
            .value_in_unit(unit.kilojoule_per_mole / unit.radian**2)

    theta0 = (theta0_deg * unit.degree)\
            .value_in_unit(unit.radian)

    force.addAngle(atomA, atomB, atomC, [k_val, theta0])

    system.addForce(force)

    print(f"Angle restraint set between "
          f"{res1_name}:{atom1_name} (index {atomA}) and "
          f"{res2_name}:{atom2_name} (index {atomB}) and "
          f"{res3_name}:{atom3_name} (index {atomC})")


def set_dihedral_restraint(system, pdb: PDBFile = None,
                        res1_name="LIG", atom1_name="C1",
                        res2_name="LIG", atom2_name="C2",
                        res3_name="DUM", atom3_name="H1",
                        res4_name="DUM", atom4_name="H2",
                        k_torsion=100.0,
                        phi0_deg=180.0):

    print(">>> Adding dihedral restraint")

    atomA = atomB = atomC = atomD = None

    # find atom indices
    for atom in pdb.getTopology().atoms():

        if (atom.residue.name == res1_name and
            atom.name == atom1_name and
            atomA is None):
            atomA = atom.index
        
        if (atom.residue.name == res2_name and
            atom.name == atom2_name and
            atomB is None):
            atomB = atom.index
        
        if (atom.residue.name == res3_name and
            atom.name == atom3_name and
            atomC is None):
            atomC = atom.index

        if (atom.residue.name == res4_name and
            atom.name == atom4_name and
            atomD is None):
            atomD = atom.index

    if None in (atomA, atomB, atomC, atomD):
        raise ValueError("Could not find atoms for dihedral restraint")

    # harmonic torsion potential
    force = CustomTorsionForce("0.5*k*(1-cos(theta-theta0))")

    force.addPerTorsionParameter("k")
    force.addPerTorsionParameter("theta0")

    k_val = (k_torsion * unit.kilojoule_per_mole / unit.radian**2)\
            .value_in_unit(unit.kilojoule_per_mole / unit.radian**2)

    theta0 = (phi0_deg * unit.degree)\
             .value_in_unit(unit.radian)

    force.addTorsion(atomA, atomB, atomC, atomD, [k_val, theta0])

    system.addForce(force)

    print(f"Torsional restraint set between "
          f"{res1_name}:{atom1_name} (index {atomA}) and "
          f"{res2_name}:{atom2_name} (index {atomB}) and "
          f"{res3_name}:{atom3_name} (index {atomC}) and "
          f"{res4_name}:{atom4_name} (index {atomD})")




# --------------------------------------------------------------
# --------------------------------------------------------------
# Get initial geometry information for equilibrium constants
# --------------------------------------------------------------
# --------------------------------------------------------------

def read_pdb_lines(filename):
    with open(filename) as f:
        return f.readlines()


def extract_coords_from_pdb(lines, resname):
    """
    Extract coordinates for a single residue as dict[atom_name] -> np.array
    """
    coords = {}
    for line in lines:
        if line.startswith(("ATOM", "HETATM")):
            if line[17:20].strip() == resname:
                atom = line[12:16].strip()
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                coords[atom] = np.array([x, y, z], dtype=float)
    return coords


def get_positions(a1, a2, a3, resname, pdb_file):
    """
    Extract the positions of the anchor and helper atoms from the PDB file.

    Parameters:
    a1, a2, a3: Atom names for the local frame (e.g. "O", "C1", "C2")
    pdb_file: Path to the PDB file

    Returns:
    Tuple of np.array: (position_a1, position_a2, position_a3)
    """
    lines = read_pdb_lines(pdb_file)
    coords = extract_coords_from_pdb(lines, resname=resname)  # Assuming residue name is SO1 for the solute
    return coords[a1], coords[a2], coords[a3]

def get_distance_between_atoms(atom1_pos, atom2_pos):
    """
    Calculate the Euclidean distance between two atoms.

    Parameters:
    atom1_pos (np.ndarray): Cartesian coordinates of the first atom as a 1D array [x1, y1, z1].
    atom2_pos (np.ndarray): Cartesian coordinates of the second atom as a 1D array [x2, y2, z2].

    Returns:
    float: Euclidean distance between the two atoms.
    """
    return np.linalg.norm(atom1_pos - atom2_pos)

def get_angle_between_atoms(atom1_pos, atom2_pos, atom3_pos):
    """
    Calculate the angle formed by three atoms (atom1-atom2-atom3) in degrees.

    Parameters:
    atom1_pos (np.ndarray): Cartesian coordinates of the first atom as a 1D array [x1, y1, z1].
    atom2_pos (np.ndarray): Cartesian coordinates of the second atom as a 1D array [x2, y2, z2].
    atom3_pos (np.ndarray): Cartesian coordinates of the third atom as a 1D array [x3, y3, z3].

    Returns:
    float: Angle in degrees formed by the three atoms.
    """
    # initial_pos_1= atom.position.reshape(1,3)
    atom_1 = atom1_pos.reshape(1,3)
    atom_2 = atom2_pos.reshape(1,3)
    atom_3 = atom3_pos.reshape(1,3)
    angle_rad = mda.lib.distances.calc_angles(atom_1, atom_2, atom_3)

    return np.degrees(angle_rad)

def get_dihedral_between_atoms(atom1_pos, atom2_pos, atom3_pos, atom4_pos):
    """
    Calculate the dihedral angle formed by four atoms (atom1-atom2-atom3-atom4) in degrees.

    Parameters:
    atom1_pos (np.ndarray): Cartesian coordinates of the first atom as a 1D array [x1, y1, z1].
    atom2_pos (np.ndarray): Cartesian coordinates of the second atom as a 1D array [x2, y2, z2].
    atom3_pos (np.ndarray): Cartesian coordinates of the third atom as a 1D array [x3, y3, z3].
    atom4_pos (np.ndarray): Cartesian coordinates of the fourth atom as a 1D array [x4, y4, z4].

    Returns:
    float: Dihedral angle in degrees formed by the four atoms.
    """
    # Reshape positions to 2D arrays for MDAnalysis function
    atom_1 = atom1_pos.reshape(1,3)
    atom_2 = atom2_pos.reshape(1,3)
    atom_3 = atom3_pos.reshape(1,3)
    atom_4 = atom4_pos.reshape(1,3)

    dihedral_rad = mda.lib.distances.calc_dihedrals(atom_1, atom_2, atom_3, atom_4)

    return np.degrees(dihedral_rad)



# --------------------------------------------------------------
# --------------------------------------------------------------
# Parse command-line arguments
# --------------------------------------------------------------
# --------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Run an OpenMM simulation with MLPotential."
)
parser.add_argument(
    "--system_name", type=str, required=True, help="Name of the system (e.g., ethane_methanol)."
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
    "--specs_file", type=str, required=True, help="Path to the specs.yaml file."
)

args = parser.parse_args()


system_name = args.system_name
# Command-line inputs
lamb = args.lamb
pdb_file = args.pdb #f"../equilibrated_boxes/{solute}/input/{solute}_dummy.pdb" #args.pdb
specs_file = args.specs_file    


print(f"Using PDB file: {pdb_file}")

shifting_style = args.shifting
model_size = args.model_size
default_dtype = args.default_dtype
timestep = args.timestep * unit.picoseconds #0.0005
tag = args.tag
simulation_time = float(args.sim_len) * unit.picoseconds  # Convert to picoseconds
add_restraint = True
flat_bottom = False



with open(specs_file, "r") as f:
    specs = yaml.safe_load(f)

so1=sol1 = specs[system_name]["sol1"]
so2=sol2 = specs[system_name]["sol2"]


anchor_ref1_sol1 = specs[system_name]["a1_sol1"]  # "C1" #args.anchor_sol1
anchor_ref2_sol1 = specs[system_name]["a2_sol1"]  # "C2" #args.anchor_sol2
anchor_ref3_sol1 = specs[system_name]["a3_sol1"]  # "H5"

anchor_ref1_sol2 = specs[system_name]["a1_sol2"]  # "C" #args.anchor_sol1
anchor_ref2_sol2 = specs[system_name]["a2_sol2"]  # "OH" #args.anchor_sol2
anchor_ref3_sol2 = specs[system_name]["a3_sol2"]  # "HO"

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









# Define atom groups for the alchemical region
# Define atom groups based on residue names
atom_groups = torch.zeros(len(pdb.positions), dtype=torch.long)

for i, atom in enumerate(pdb.topology.atoms()):
    residue_name = atom.residue.name
    if residue_name in {"SO1"}:
        atom_groups[i] = 1  # Group for lignad1
    elif residue_name in {"SO2"}:
        atom_groups[i] = 2  # Group for lignad2
    elif residue_name in {"DUM"}:
        atom_groups[i] = 3  # Group for dummy particles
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
# simulation_time =  1.0 * unit.nanoseconds #1.0 * unit.nanoseconds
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
# ALL restraints
# ------------------------------------------------------------
force_constant_dummy_atoms = 2000.0
force_constant_distance_res = 400.0  # in kcal/mol/A^2#
k_angle = 200.0
k_torsion = 200.0






# position restraints for dummy atoms ------------------------
# ------------------------------------------------------------
set_position_restraint(system=system, add_restraint = add_restraint, pdb=pdb, atom_species = "H1", residue_name = "DUM", force_constant = force_constant_dummy_atoms)
set_position_restraint(system=system, add_restraint = add_restraint, pdb=pdb, atom_species = "H2", residue_name = "DUM", force_constant = force_constant_dummy_atoms)
set_position_restraint(system=system, add_restraint = add_restraint, pdb=pdb, atom_species = "H3", residue_name = "DUM", force_constant = force_constant_dummy_atoms)



# get initial geometry ---------------------------------------
# ------------------------------------------------------------
so1_a1_coor, so1_a2_coor, so1_a3_coor = get_positions(anchor_ref1_sol1, anchor_ref2_sol1, anchor_ref3_sol1, resname="SO1", pdb_file=pdb_file)
so2_a1_coor, so2_a2_coor, so2_a3_coor = get_positions(anchor_ref1_sol2, anchor_ref2_sol2, anchor_ref3_sol2, resname="SO2", pdb_file=pdb_file)
dummy_1_coor, dummy_2_coor, dummy_3_coor = get_positions("H1", "H2", "H3", resname="DUM", pdb_file=pdb_file)



dummy_1_so1_a1_distance = get_distance_between_atoms(dummy_1_coor, so1_a1_coor) / 10 # result from get_distance_between_atoms is in Angstrom, change to nm for the restraint
dummy_1_so2_a1_distance = get_distance_between_atoms(dummy_1_coor, so2_a1_coor) / 10 # result from get_distance_between_atoms is in Angstrom, change to nm for the restraint


# Distance restraints between dummy and solute atoms ---------
# ------------------------------------------------------------
set_distance_restraint(flat_bottom = flat_bottom, system=system, pdb=pdb, res1_name="DUM", atom1_name="H1", res2_name="SO1", atom2_name=anchor_ref1_sol1, force_constant=force_constant_distance_res, d_0=dummy_1_so1_a1_distance)
set_distance_restraint(flat_bottom = flat_bottom, system=system, pdb=pdb, res1_name="DUM", atom1_name="H1", res2_name="SO2", atom2_name=anchor_ref1_sol2, force_constant=force_constant_distance_res, d_0=dummy_1_so2_a1_distance)



# Angle restraints between dummy and solute atoms ------------
# ------------------------------------------------------------

dummy_1_so1_a1_so1_a2_angle = get_angle_between_atoms(dummy_1_coor, so1_a1_coor, so1_a2_coor)
dummy_2_dummy_1_so1_a1_angle = get_angle_between_atoms(dummy_2_coor, dummy_1_coor, so1_a1_coor)



# Angle restraints for first solute
print(f"Setting angle restraints for first solute with anchor atoms {anchor_ref1_sol1} and {anchor_ref2_sol1}...")
set_angle_restraint(
    system=system, 
    pdb=pdb, 
    res1_name="DUM", atom1_name="H1", 
    res2_name="SO1", atom2_name=anchor_ref1_sol1, 
    res3_name="SO1", atom3_name=anchor_ref2_sol1, 
    k_angle=k_angle, 
    theta0_deg=dummy_1_so1_a1_so1_a2_angle[0] # 88.513
    )

set_angle_restraint(
    system=system, 
    pdb=pdb, 
    res1_name="DUM", atom1_name="H2", 
    res2_name="DUM", atom2_name="H1", 
    res3_name="SO1", atom3_name=anchor_ref1_sol1, 
    k_angle=k_angle, 
    theta0_deg=dummy_2_dummy_1_so1_a1_angle[0] #95.354
    )



dummy_1_so2_a1_so2_a2_angle = get_angle_between_atoms(dummy_1_coor, so2_a1_coor, so2_a2_coor)
dummy_2_dummy_1_so2_a1_angle = get_angle_between_atoms(dummy_2_coor, dummy_1_coor, so2_a1_coor)



# Angle restraints for second solute
print(f"Setting angle restraints for second solute with anchor atoms {anchor_ref1_sol2} and {anchor_ref2_sol2}...")
set_angle_restraint(
    system=system, 
    pdb=pdb, 
    res1_name="DUM", atom1_name="H1", 
    res2_name="SO2", atom2_name=anchor_ref1_sol2, 
    res3_name="SO2", atom3_name=anchor_ref2_sol2, 
    k_angle=k_angle, 
    theta0_deg=dummy_1_so2_a1_so2_a2_angle[0] #89.997
    )

set_angle_restraint(
    system=system, 
    pdb=pdb, 
    res1_name="DUM", atom1_name="H2", 
    res2_name="DUM", atom2_name="H1", 
    res3_name="SO2", atom3_name=anchor_ref1_sol2, 
    k_angle=k_angle, 
    theta0_deg=dummy_2_dummy_1_so2_a1_angle[0] #93.884
    )



# Dihedral restraints between dummy and solute atoms ------------
# ---------------------------------------------------------------
# dihedral restraint for first solute

dummy_3_dummy_2_dummy_1_so1_a1_dihedral = get_dihedral_between_atoms(dummy_3_coor, dummy_2_coor, dummy_1_coor, so1_a1_coor)
dummy_2_dummy_1_so1_a1_so1_a2_dihedral = get_dihedral_between_atoms(dummy_2_coor, dummy_1_coor, so1_a1_coor, so1_a2_coor)
dummy_1_so1_a1_so1_a1_so1_a3_dihedral = get_dihedral_between_atoms(dummy_1_coor, so1_a1_coor, so1_a2_coor, so1_a3_coor)
if dummy_3_dummy_2_dummy_1_so1_a1_dihedral < 0:
    dummy_3_dummy_2_dummy_1_so1_a1_dihedral += 360.0
if dummy_2_dummy_1_so1_a1_so1_a2_dihedral < 0:
    dummy_2_dummy_1_so1_a1_so1_a2_dihedral += 360.0
if dummy_1_so1_a1_so1_a1_so1_a3_dihedral < 0:
    dummy_1_so1_a1_so1_a1_so1_a3_dihedral += 360.0


set_dihedral_restraint(
    system=system, 
    pdb=pdb, 
    res1_name="DUM", atom1_name="H3", 
    res2_name="DUM", atom2_name="H2", 
    res3_name="DUM", atom3_name="H1", 
    res4_name="SO1", atom4_name=anchor_ref1_sol1,
    k_torsion=k_torsion,
    phi0_deg=dummy_3_dummy_2_dummy_1_so1_a1_dihedral[0] #177.181
    )

set_dihedral_restraint(
    system=system, 
    pdb=pdb, 
    res1_name="DUM", atom1_name="H2", 
    res2_name="DUM", atom2_name="H1", 
    res3_name="SO1", atom3_name=anchor_ref1_sol1, 
    res4_name="SO1", atom4_name=anchor_ref2_sol1,
    k_torsion=k_torsion,
    phi0_deg=dummy_2_dummy_1_so1_a1_so1_a2_dihedral[0]# 179.813
    )

set_dihedral_restraint(
    system=system, 
    pdb=pdb, 
    res1_name="DUM", atom1_name="H1", 
    res2_name="SO1", atom2_name=anchor_ref1_sol1, 
    res3_name="SO1", atom3_name=anchor_ref2_sol1, 
    res4_name="SO1", atom4_name=anchor_ref3_sol1,
    k_torsion=k_torsion,
    phi0_deg=dummy_1_so1_a1_so1_a1_so1_a3_dihedral[0] #145.604
    )


# dihedral restraint for second solute

dummy_3_dummy_2_dummy_1_so2_a1_dihedral = get_dihedral_between_atoms(dummy_3_coor, dummy_2_coor, dummy_1_coor, so2_a1_coor)
dummy_2_dummy_1_so2_a1_so2_a2_dihedral = get_dihedral_between_atoms(dummy_2_coor, dummy_1_coor, so2_a1_coor, so2_a2_coor)
dummy_1_so2_a1_so2_a1_so2_a3_dihedral = get_dihedral_between_atoms(dummy_1_coor, so2_a1_coor, so2_a2_coor, so2_a3_coor)


if dummy_3_dummy_2_dummy_1_so2_a1_dihedral < 0:
    dummy_3_dummy_2_dummy_1_so2_a1_dihedral += 360.0
if dummy_2_dummy_1_so2_a1_so2_a2_dihedral < 0:
    dummy_2_dummy_1_so2_a1_so2_a2_dihedral  += 360.0
if dummy_1_so2_a1_so2_a1_so2_a3_dihedral < 0:
    dummy_1_so2_a1_so2_a1_so2_a3_dihedral += 360.0


set_dihedral_restraint(
    system=system, 
    pdb=pdb, 
    res1_name="DUM", atom1_name="H3", 
    res2_name="DUM", atom2_name="H2", 
    res3_name="DUM", atom3_name="H1", 
    res4_name="SO2", atom4_name=anchor_ref1_sol2,
    k_torsion=k_torsion,
    phi0_deg=dummy_3_dummy_2_dummy_1_so2_a1_dihedral[0] #179.969
    )

set_dihedral_restraint(
    system=system, 
    pdb=pdb, 
    res1_name="DUM", atom1_name="H2", 
    res2_name="DUM", atom2_name="H1", 
    res3_name="SO2", atom3_name=anchor_ref1_sol2, 
    res4_name="SO2", atom4_name=anchor_ref2_sol2,
    k_torsion=k_torsion,
    phi0_deg=dummy_2_dummy_1_so2_a1_so2_a2_dihedral[0] # 179.986
    )

set_dihedral_restraint(
    system=system, 
    pdb=pdb, 
    res1_name="DUM", atom1_name="H1", 
    res2_name="SO2", atom2_name=anchor_ref1_sol2, 
    res3_name="SO2", atom3_name=anchor_ref2_sol2, 
    res4_name="SO2", atom4_name=anchor_ref3_sol2,
    k_torsion=k_torsion,
    phi0_deg=dummy_1_so2_a1_so2_a1_so2_a3_dihedral[0] #179.993
    )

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







##############################
# check for restraints

for i in range(system.getNumForces()):
    f = system.getForce(i)

    if isinstance(f, CustomExternalForce):
        print(
            "CustomExternalForce",
            i,
            "particles:",
            f.getNumParticles()
        )


# Set up the simulation
simulation = Simulation(pdb.topology, system, integrator, platform)
simulation.context.setPositions(pdb.positions)


# get initial potential energy
state = simulation.context.getState(getEnergy=True)
initial_energy = state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
print(f"Initial potential energy: {initial_energy:.2f} kJ/mol")



# #######################################################################################################################
# print("Running energy minimization...")
# simulation.minimizeEnergy(maxIterations=1000)  # default tolerance is fine
# print("Minimization complete.")

# # energy after minimization (only meaningful if minimization above is enabled)
# state = simulation.context.getState(getEnergy=True)
# minimized_energy = state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
# print(f"Potential energy after minimization: {minimized_energy:.2f} kJ/mol")

# Now set velocities for MD
simulation.context.setVelocitiesToTemperature(temperature)


# Set up reporters for DCD and energy data
# simulation.reporters.append(DCDReporter(trajectory_filename, 50, enforcePeriodicBox=True))
simulation.reporters.append(DCDReporter(trajectory_filename, int(save_interval / timestep), enforcePeriodicBox=True))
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
