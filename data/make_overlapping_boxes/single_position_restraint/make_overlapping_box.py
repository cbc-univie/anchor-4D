import numpy as np
import mdtraj as md
import numpy as np
import sys
import os
import yaml


WATER_RESNAMES = {"HOH", "WAT", "SOL"}

"""
Recenter the solutes in equilibrated boxes to construct overlapping boxes later.
First, the equilibrated box pdbs have to be present in the target directory.
Then, execute this script with
     python recenter_solute.py
The script uses the specs.yaml file to get the solute names, anchor/helper atoms, and output path.
"""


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
    anchor_selection : str
        MDTraj atom selection for solute
        (e.g. "resname SO1")
    save_sol_as : str
        New residue name (3 characters, PDB standard)
    """
    traj = md.load(input_pdb)

    if traj.unitcell_lengths is None:
        raise ValueError("No CRYST1 box found in PDB")

    anchor_atoms = traj.topology.select(anchor_selection)
    if len(anchor_atoms) == 0:
        raise ValueError("Anchor selection returned no atoms")

    # Box center
    box_center = traj.unitcell_lengths[0] / 2.0

    # Anchor center
    anchor_center = traj.xyz[0, anchor_atoms].mean(axis=0)

    # Translate
    traj.xyz += (box_center - anchor_center)

    # Wrap
    traj.xyz %= traj.unitcell_lengths[0]

    # --- Write temporary PDB ---
    tmp_pdb = output_pdb + ".tmp"
    traj.save_pdb(tmp_pdb)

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


# ------------------------------------------------------------
# Alignment 
# ------------------------------------------------------------

def align_solute(coords_sol2, anchor2, helper2, anchor1, helper1):
    coords = {k: v.copy() for k, v in coords_sol2.items()}

    shift = anchor1 - coords[anchor2]
    for k in coords:
        coords[k] += shift

    v1 = helper1 - anchor1
    v2 = coords[helper2] - anchor1

    v1 /= np.linalg.norm(v1)
    v2 /= np.linalg.norm(v2)

    axis = np.cross(v2, v1)
    norm_axis = np.linalg.norm(axis)

    if norm_axis < 1e-8:
        if np.dot(v2, v1) > 0:
            return coords
        axis = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(axis, v2)) > 0.9:
            axis = np.array([0.0, 1.0, 0.0])
        axis -= np.dot(axis, v2) * v2
        axis /= np.linalg.norm(axis)
        angle = np.pi
    else:
        axis /= norm_axis
        angle = np.arccos(np.clip(np.dot(v2, v1), -1.0, 1.0))

    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0],
    ])

    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)

    for k in coords:
        coords[k] = anchor1 + R @ (coords[k] - anchor1)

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
    anchor_sol1,
    helper_sol1,
    sol2_name,
    anchor_sol2,
    helper_sol2,
):
    # --- Read input ---
    sol1_lines = read_pdb_lines(sol1_pdb)
    sol2_lines = read_pdb_lines(sol2_pdb)

    # --- Remove water from sol2 ---
    sol2_lines = remove_water(sol2_lines)

    # --- Extract coordinates ---
    coords_sol1 = extract_coords_from_pdb(sol1_lines, sol1_name)
    coords_sol2 = extract_coords_from_pdb(sol2_lines, sol2_name)

    anchor1 = coords_sol1[anchor_sol1]
    helper1 = coords_sol1[helper_sol1]

    # --- Align sol2 onto sol1 ---
    aligned_sol2 = align_solute(
        coords_sol2=coords_sol2,
        anchor2=anchor_sol2,
        helper2=helper_sol2,
        anchor1=anchor1,
        helper1=helper1,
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
    merged.extend(sol1_lines[insert_idx:])

    write_pdb_lines(output_pdb, merged)



# ------------------------------------------------------------
# Example usage
# ------------------------------------------------------------

if __name__ == "__main__":

    # --- Load specs from YAML ---
    with open("specs.yaml", "r") as f:
        specs = yaml.safe_load(f)

    sol1 = specs["sol1"]["sol1"]
    anchor1 = specs["sol1"]["anchor1"]
    helper1 = specs["sol1"]["helper1"]

    sol2 = specs["sol2"]["sol2"]
    anchor2 = specs["sol2"]["anchor2"]
    helper2 = specs["sol2"]["helper2"]
    path = "../../" + sol1 + "_" + sol2 + "/input/"
    
    if not os.path.exists(path):
        os.makedirs(path)

    print(f"Changing directory to {path}")
    os.chdir(path)



    recenter_solute_mdtraj_no_bonds(
            input_pdb=f"../../equilibrated_boxes/{sol1}/input/{sol1}_waterbox_equil.pdb",
            output_pdb=f"{sol1}_waterbox_equil_recentered.pdb",
            anchor_selection="resname UNK or resname UNL",
            save_sol_as = "SO1"
        )
    recenter_solute_mdtraj_no_bonds(
            input_pdb=f"../../equilibrated_boxes/{sol2}/input/{sol2}_waterbox_equil.pdb",
            output_pdb=f"{sol2}_waterbox_equil_recentered.pdb",
            anchor_selection="resname UNK or resname UNL",
            save_sol_as = "SO2"
        )

    

    merge_aligned_solutes(
        sol1_pdb=f"{sol1}_waterbox_equil_recentered.pdb",
        sol2_pdb=f"{sol2}_waterbox_equil_recentered.pdb",
        output_pdb=f"{sol1}_{sol2}_overlapping_box.pdb",
        sol1_name="SO1",      # toluene
        anchor_sol1=anchor1,
        helper_sol1=helper1,
        sol2_name="SO2",
        anchor_sol2=anchor2,
        helper_sol2=helper2,
    )
