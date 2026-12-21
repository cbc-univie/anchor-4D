import numpy as np
import mdtraj as md
import numpy as np
import sys
import os
import yaml
import MDAnalysis as mda


WATER_RESNAMES = {"HOH", "WAT", "SOL"}

"""
Recenter the solutes in equilibrated boxes to construct overlapping boxes later.
First, the equilibrated box pdbs have to be present in the target directory.
Then, execute this script with
     python recenter_solute.py
The script uses the specs.yaml file to get the solute names, anchor/helper atoms, and output path.
"""





#########################################################################################################################
#########################################################################################################################
########################## functions to set dummy atoms #################################################################
#########################################################################################################################

def build_local_frame(a1, a2, a3):
    """
    Creates a local orthonormal basis at atom A1.
    """

    # z-axis: A2 - A1
    ez = a2 - a1
    ez = ez / np.linalg.norm(ez)

    # helper axis for cross product: A3 - A1
    v = a3 - a1

    # x-axis: orthogonal to ez and v
    ex = np.cross(v, ez)
    ex = ex / np.linalg.norm(ex)

    # y-axis: completes right-handed system
    ey = np.cross(ez, ex)

    return np.column_stack((ex, ey, ez))  # rotation matrix

def get_dummy1_position(a1, a2, a3, r, theta, phi):
    """
    Calculate the Cartesian coordinates of a dummy atom based on the anchor atom's position and polar coordinates.

    Parameters:
    x_anchor (float): X-coordinate of the anchor atom.
    y_anchor (float): Y-coordinate of the anchor atom.
    z_anchor (float): Z-coordinate of the anchor atom.
    r (float): Radial distance from the anchor atom to the dummy atom.
    theta (float): Polar angle in radians.
    phi (float): Azimuthal angle in radians.

    Returns:
    np.ndarray: Cartesian coordinates of the dummy atom as a 1D array [x_dummy, y_dummy, z_dummy].
    """
    
    # Transform to polar coordinates in the local frame defined by a1, a2, a3
    v_local = np.array([
        r * np.sin(theta) * np.cos(phi),
        r * np.sin(theta) * np.sin(phi),
        r * np.cos(theta)
    ])

    # build the rotation matrix from the local frame to the global frame
    R = build_local_frame(a1, a2, a3)
    v_global = R @ v_local

    # return rotated and translated coordinates of the dummy atom
    return a1 + v_global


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


#########################################################################################################################
#########################################################################################################################
#################### check geometry for set dummy atoms #################################################################
#########################################################################################################################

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

def to_numpy(v):
    return np.array([v.x, v.y, v.z], dtype=float)

def make_selection_whole(traj, atom_indices):
    """
    Reconstruct one molecular selection as a contiguous molecule
    using minimum-image displacements relative to the first atom.
    """
    xyz = traj.xyz[0]
    box = traj.unitcell_lengths[0]

    ref = atom_indices[0]

    for i in atom_indices[1:]:
        delta = xyz[i] - xyz[ref]

        # minimum-image convention
        delta -= np.round(delta / box) * box

        xyz[i] = xyz[ref] + delta

def wrap_water_molecules(traj):
    """
    Wrap each water molecule into the primary periodic box while
    keeping the three atoms of each water molecule together.

    MDTraj coordinates are in nm.
    """

    box = traj.unitcell_lengths[0]
    xyz = traj.xyz[0]

    for residue in traj.topology.residues:

        if residue.name not in WATER_RESNAMES:
            continue

        atom_indices = [atom.index for atom in residue.atoms]

        if len(atom_indices) != 3:
            continue

        # Oxygen as reference atom
        o_idx = atom_indices[0]
        o = xyz[o_idx].copy()

        # Put oxygen into the primary box
        o_wrapped = o % box

        # Reconstruct H atoms relative to O using minimum image
        for idx in atom_indices:
            if idx == o_idx:
                continue

            delta = xyz[idx] - o
            delta -= np.round(delta / box) * box

            xyz[idx] = o_wrapped + delta

        xyz[o_idx] = o_wrapped

def recenter_solute_mdtraj_no_bonds(
    input_pdb,
    output_pdb,
    anchor_selection,
    save_sol_as,
):
    """
    Recenter a solute in a periodic box WITHOUT bond information
    and rename the solute residue in the output PDB.

    Parameters
    ----------
    input_pdb : str
        Input PDB file
    output_pdb : str
        Output PDB file
    anchor_selection : list of str
        MDTraj atom selection for solute
        (e.g. "resname SO1")
    save_sol_as : str
        New residue name (3 characters, PDB standard)
    """
    traj = md.load(input_pdb)

    if traj.unitcell_lengths is None:
        raise ValueError("No CRYST1 box found in PDB")

    anchor_atoms = []
    for selection in anchor_selection:
        anchor_atoms.extend(traj.topology.select(selection))
    if len(anchor_atoms) == 0:
        raise ValueError("Anchor selection returned no atoms")

    make_selection_whole(traj, anchor_atoms)

    # traj = traj.make_molecules_whole()
    
    # Box center
    # box_center = traj.unitcell_lengths[0] / 2.0

    # Anchor center
    # anchor_center = traj.xyz[0, anchor_atoms].mean(axis=0)

    # Translate
    # traj.xyz += (box_center - anchor_center)

    # Box center
    box_center = traj.unitcell_lengths[0] / 2.0

    # Solute center
    anchor_center = traj.xyz[0, anchor_atoms].mean(axis=0)

    print("\n========== RECENTER DEBUG ==========")
    print("Box lengths:       ", traj.unitcell_lengths[0])
    print("Box center:        ", box_center)
    print("Solute center OLD: ", anchor_center)
    print("Shift:             ", box_center - anchor_center)

    # Translate
    # traj.xyz += box_center - anchor_center

    shift = box_center - anchor_center
    traj.xyz += shift

    print("Solute center NEW: ", traj.xyz[0, anchor_atoms].mean(axis=0))
    print("====================================\n")

    # Wrap ONLY water
    wrap_water_molecules(traj)
    # Wrap
    #traj.xyz %= traj.unitcell_lengths[0]

    print("Solute center AFTER WRAP: ",
      traj.xyz[0, anchor_atoms].mean(axis=0))

    # --- Write temporary PDB ---
    tmp_pdb = output_pdb + ".tmp"
    traj.save_pdb(tmp_pdb)

    print("\n========== RAW PDB DEBUG ==========")

    with open(tmp_pdb) as f:
        pdb_lines = f.readlines()

    for line in pdb_lines:
        if line.startswith("CRYST1"):
            print("CRYST1:", line.strip())
            break

    print("First solute atoms:")

    count = 0
    for line in pdb_lines:
        if line.startswith(("ATOM", "HETATM")):
            # atom index in MDTraj
            if count in anchor_atoms:
                print(line.rstrip())
            count += 1

            if count > max(anchor_atoms):
                break

    print("====================================\n")



    # --- Rename residue in text ---
    anchor_set = set(anchor_atoms)

    with open(tmp_pdb) as f:
        lines = f.readlines()

    with open(output_pdb, "w") as f:
        atom_index = 0
        for line in lines:
            if line.startswith(("ATOM", "HETATM")):
                if atom_index in anchor_set:
                    # Residue name: columns 17–20
                    line = line[:17] + f"{save_sol_as:>3}" + line[20:]
                atom_index += 1
            f.write(line)
    os.remove(tmp_pdb)


# ------------------------------------------------------------
# PDB utilities
# ------------------------------------------------------------

def read_pdb_lines(filename):
    with open(filename) as f:
        return f.readlines()


def write_pdb_lines(filename, lines):
    with open(filename, "w") as f:
        f.writelines(lines)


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


def remove_water(lines):
    """
    Remove water molecules from PDB lines
    """
    out = []
    for line in lines:
        if line.startswith(("ATOM", "HETATM")):
            resname = line[17:20].strip()
            if resname in WATER_RESNAMES:
                continue
        out.append(line)
    return out


def update_pdb_coords(lines, new_coords, resname):
    """
    Replace coordinates for atoms belonging to `resname`
    """
    out = []
    for line in lines:
        if line.startswith(("ATOM", "HETATM")) and line[17:20].strip() == resname:
            atom = line[12:16].strip()
            if atom in new_coords:
                x, y, z = new_coords[atom]
                coord_str = f"{x:8.3f}{y:8.3f}{z:8.3f}"
                line = line[:30] + coord_str + line[54:]
        out.append(line)
    return out



def align_solute(
    coords_sol2,
    so1_a1, so1_a2, so1_a3,
    so2_a1, so2_a2, so2_a3
):
    coords = {k: v.copy() for k, v in coords_sol2.items()}

    # translate anchors
    shift = so1_a1 - so2_a1
    for k in coords:
        coords[k] += shift

    R1 = build_local_frame(
        so1_a1,
        so1_a2,
        so1_a3
    )

    R2 = build_local_frame(
        so2_a1,
        so2_a2,
        so2_a3
    )

    R = R1 @ R2.T

    for k in coords:
        coords[k] = so1_a1 + R @ (coords[k] - so1_a1)

    return coords

def find_after_residue(lines, resname):
    """
    Return index AFTER the last atom of a given residue.
    """
    last_idx = None
    for i, line in enumerate(lines):
        if line.startswith(("ATOM", "HETATM")) and line[17:20].strip() == resname:
            last_idx = i

    if last_idx is None:
        raise ValueError(f"Residue {resname} not found in PDB")

    return last_idx + 1


def shift_coords(coords, shift_vec):
    """
    Apply a constant shift to all coordinates in a dict.
    """
    return {k: v + shift_vec for k, v in coords.items()}
# ------------------------------------------------------------
# Main driver
# ------------------------------------------------------------
def merge_aligned_solutes(
    sol1_pdb,
    sol2_pdb,
    output_pdb,
    sol1_name,
    so1_a1, so1_a2, so1_a3,
    sol2_name,
    so2_a1, so2_a2, so2_a3,
    dummy=False,
    dummy_coords=None
):
    # --- Read input ---
    sol1_lines = read_pdb_lines(sol1_pdb)
    sol2_lines = read_pdb_lines(sol2_pdb)

    # --- Remove water from sol2 ---
    sol2_lines = remove_water(sol2_lines)

    # --- Extract coordinates ---
    coords_sol1 = extract_coords_from_pdb(sol1_lines, sol1_name)
    coords_sol2 = extract_coords_from_pdb(sol2_lines, sol2_name)

    so1_a1 = coords_sol1[so1_a1]
    so1_a2 = coords_sol1[so1_a2]
    so1_a3 = coords_sol1[so1_a3]

    so2_a1 = coords_sol2[so2_a1]
    so2_a2 = coords_sol2[so2_a2]
    so2_a3 = coords_sol2[so2_a3]

    # --- Align sol2 onto sol1 ---
    aligned_sol2 = align_solute(
        coords_sol2=coords_sol2,
        so1_a1=so1_a1, so1_a2=so1_a2, so1_a3=so1_a3,
        so2_a1=so2_a1, so2_a2=so2_a2, so2_a3=so2_a3,
    )


    # --- Apply tiny shift to avoid exact overlap (0.05 Å) ---
    tiny_shift = np.array([0.05, 0.0, 0.0])
    aligned_sol2 = shift_coords(aligned_sol2, tiny_shift)

    # --- Update sol2 coordinates ---
    sol2_lines_aligned = update_pdb_coords(sol2_lines, aligned_sol2, sol2_name)

    # --- Extract only sol2 atom records ---
    sol2_atoms = [
        line for line in sol2_lines_aligned
        if line.startswith(("ATOM", "HETATM"))
    ]

    # --- Find insertion point (right after SO1) ---
    insert_idx = find_after_residue(sol1_lines, sol1_name)


    

    # --- Merge properly ---
    merged = []
    merged.extend(sol1_lines[:insert_idx])
    merged.extend(sol2_atoms)

    #write dummy lines
    if dummy:
        dummy_lines = add_dummy_atoms_to_pdb(
            idx=insert_idx,
            dummy_coords=dummy_coords
        )
        merged.extend(dummy_lines)
    
    merged.extend(sol1_lines[insert_idx:])


    for i,line in enumerate(merged):
        if line.startswith(("ATOM", "HETATM")):
            merged[i] = line[:6] + f"{i+1:5d}" + line[11:]
            

    write_pdb_lines(output_pdb, merged)


def add_dummy_atoms_to_pdb(idx, dummy_coords):
    """
    Add dummy atoms to a PDB file at specified coordinates.

    Parameters
    ----------
    pdb_file : str
        Input PDB file
    dummy_coords : list of np.array
        List of coordinates for dummy atoms
    output_file : str
        Output PDB file with dummy atoms added
    """
    lines = []
    last_atom_index = idx

    
    # Create new HETATM lines for dummy atoms
    for i, coord in enumerate(dummy_coords):
        last_atom_index += 1
        x, y, z = coord
        new_line = f"ATOM{last_atom_index:7d}  H{i+1:1d}  DUM     1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           D\n"
        lines.append(new_line)

    return lines


def check_geometry_for_dummy_atoms(
        pdb_file,
        so1_a1, so1_a2, so1_a3,
        so2_a1, so2_a2, so2_a3
    ):

    so1_a1_coor, so1_a2_coor, so1_a3_coor = get_positions(so1_a1, so1_a2, so1_a3, resname="SO1", pdb_file=pdb_file)
    so2_a1_coor, so2_a2_coor, so2_a3_coor = get_positions(so2_a1, so2_a2, so2_a3, resname="SO2", pdb_file=pdb_file)
    
    sols = ["SO1", "SO2"]
    sol_coords = {
        "SO1": (so1_a1_coor, so1_a2_coor, so1_a3_coor),
        "SO2": (so2_a1_coor, so2_a2_coor, so2_a3_coor)
    }
    
    dummy_1_coor, dummy_2_coor, dummy_3_coor = get_positions("H1", "H2", "H3", resname="DUM", pdb_file=pdb_file)

    def print_metric(label, value):
        print(f"{label:<100} : {value}")
    
    for sol in sols:
        print(f"Checking geometry for {sol}...")
        print("#"*100)
        a1, a2, a3 = sol_coords[sol]
        print(f"Check geometry for dummy atom 1:", "-" * 30)
        dummy_1_a_1_distance = get_distance_between_atoms(a1, dummy_1_coor)
        dummy_1_a_1_a_2_angle = get_angle_between_atoms(dummy_1_coor, a1, a2)
        dummy_1_a_1_a_2_a_3_dihedral = get_dihedral_between_atoms(dummy_1_coor, a1, a2, a3)

        print_metric(
            f"Distance between anchor1 and dummy_1",
            f"{dummy_1_a_1_distance:.3f} Å"
        )
        print_metric(
            f"Angle between dummy_1-anchor1-anchor2",
            f"{dummy_1_a_1_a_2_angle[0]:.2f} degrees"
        )

        print_metric(
            f"Dihedral between dummy_1-anchor1-anchor2-anchor3",
            f"{dummy_1_a_1_a_2_a_3_dihedral[0]:.2f} degrees"
        )

        print(f"Check geometry for dummy atom 2:", "-" * 30)
        dummy_2_dummy_1_distance = get_distance_between_atoms(dummy_1_coor, dummy_2_coor)
        dummy_2_dummy_1_a_1_angle = get_angle_between_atoms(dummy_2_coor, dummy_1_coor, a1)
        dummy_2_dummy_1a_1_a_2_dihedral = get_dihedral_between_atoms(dummy_2_coor, dummy_1_coor, a1, a2)

        print_metric(
            f"Distance between dummy_1 and dummy_2",
            f"{dummy_2_dummy_1_distance:.3f} Å"
        )
        print_metric(
            f"Angle between dummy_2-dummy_1-anchor1",
            f"{dummy_2_dummy_1_a_1_angle[0]:.2f} degrees"
        )

        print_metric(
            f"Dihedral between dummy_1-anchor1-anchor2-anchor3",
            f"{dummy_2_dummy_1a_1_a_2_dihedral[0]:.2f} degrees"
        )


        print(f"Check geometry for dummy atom 3:", "-" * 30)
        dummy_3_dummy_2_distance = get_distance_between_atoms(dummy_2_coor, dummy_3_coor)
        dummy_3_dummy_2_dummy_1_angle = get_angle_between_atoms(dummy_3_coor, dummy_2_coor, dummy_1_coor)
        dummy_3_dummy_2_dummy_1_a_1_dihedral = get_dihedral_between_atoms(dummy_3_coor, dummy_2_coor, dummy_1_coor, a1)
        print_metric(
            f"Distance between dummy_2 and dummy_3",
            f"{dummy_3_dummy_2_distance:.3f} Å"
        )
        print_metric(
            f"Angle between dummy_3-dummy_2-dummy_1",
            f"{dummy_3_dummy_2_dummy_1_angle[0]:.2f} degrees"
        )

        print_metric(
            f"Dihedral between dummy_3-dummy_2-dummy_1-anchor1",
            f"{dummy_3_dummy_2_dummy_1_a_1_dihedral[0]:.2f} degrees"
        )
# ------------------------------------------------------------
# Example usage
# ------------------------------------------------------------

if __name__ == "__main__":

    # --- Load specs from YAML ---
    with open("specs.yaml", "r") as f:
        specs = yaml.safe_load(f)

    sol1 = specs["sol1"]["sol1"]


    sol2 = specs["sol2"]["sol2"]


    so1_a1 = specs["sol1"]["a1"]
    so1_a2 = specs["sol1"]["a2"]
    so1_a3 = specs["sol1"]["a3"]

    so2_a1 = specs["sol2"]["a1"]
    so2_a2 = specs["sol2"]["a2"]
    so2_a3 = specs["sol2"]["a3"]

    path = "../../" + sol1 + "_" + sol2 + "/input_helper/"
    
    if not os.path.exists(path):
        os.makedirs(path)
    else:
        print(f"Directory {path} already exists. Exit.")
        sys.exit(1)

    print(f"Changing directory to {path}")
    os.chdir(path)


    anchor_selection_list = [f"resname UNL", f"resname UNK"]

    recenter_solute_mdtraj_no_bonds(
            input_pdb=f"../../equilibrated_boxes/{sol1}/input/{sol1}_waterbox_equil.pdb",
            output_pdb=f"{sol1}_waterbox_equil_recentered.pdb",
            anchor_selection=anchor_selection_list,
            save_sol_as = "SO1"
        )
    print(f"Recentered {sol1} and saved to {sol1}_waterbox_equil_recentered.pdb")
    recenter_solute_mdtraj_no_bonds(
            input_pdb=f"../../equilibrated_boxes/{sol2}/input/{sol2}_waterbox_equil.pdb",
            output_pdb=f"{sol2}_waterbox_equil_recentered.pdb",
            anchor_selection=anchor_selection_list,
            save_sol_as = "SO2"
        )
    print(f"Recentered {sol2} and saved to {sol2}_waterbox_equil_recentered.pdb")
    

    merge_aligned_solutes(
        sol1_pdb=f"{sol1}_waterbox_equil_recentered.pdb",
        sol2_pdb=f"{sol2}_waterbox_equil_recentered.pdb",
        output_pdb=f"{sol1}_{sol2}_overlapping_box.pdb",
        sol1_name="SO1",      # toluene
        so1_a1=so1_a1, so1_a2=so1_a2, so1_a3=so1_a3,
        sol2_name="SO2",
        so2_a1=so2_a1, so2_a2=so2_a2, so2_a3=so2_a3,
        dummy=False,
        dummy_coords=None
    )

    print(f"Merged {sol1} and {sol2} into {sol1}_{sol2}_overlapping_box.pdb")

    an1, an2, an3 = get_positions(so1_a1, so1_a2, so1_a3, resname="SO1", pdb_file=f"{sol1}_{sol2}_overlapping_box.pdb")

    dummy_1_coor = get_dummy1_position(an1, an2, an3, 1.0, np.radians(90), np.radians(270))
    dummy_2_coor = get_dummy1_position(dummy_1_coor, an1, an2, 1.0, np.radians(90), np.radians(270))
    dummy_3_coor = get_dummy1_position(dummy_2_coor, dummy_1_coor, an1, 1.0, np.radians(90), np.radians(270))

    dummy_coords = [dummy_1_coor, dummy_2_coor, dummy_3_coor]  # Example coordinates for dummy atoms


    merge_aligned_solutes(
        sol1_pdb=f"{sol1}_waterbox_equil_recentered.pdb",
        sol2_pdb=f"{sol2}_waterbox_equil_recentered.pdb",
        output_pdb=f"{sol1}_{sol2}_overlapping_box_with_helper.pdb",
        sol1_name="SO1",      # toluene
        so1_a1=so1_a1, so1_a2=so1_a2, so1_a3=so1_a3,
        sol2_name="SO2",
        so2_a1=so2_a1, so2_a2=so2_a2, so2_a3=so2_a3,
        dummy=True,
        dummy_coords=dummy_coords
    )
    print(f"Merged {sol1} and {sol2} into {sol1}_{sol2}_overlapping_box_with_helper.pdb")


    check_geometry_for_dummy_atoms(
        pdb_file=f"{sol1}_{sol2}_overlapping_box_with_helper.pdb",
        so1_a1=so1_a1, so1_a2=so1_a2, so1_a3=so1_a3,
        so2_a1=so2_a1, so2_a2=so2_a2, so2_a3=so2_a3)