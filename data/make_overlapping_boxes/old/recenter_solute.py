import mdtraj as md
import numpy as np
import sys
import os

"""
Recenter the solutes in equilibrated boxes to construct overlapping boxes later.
First, the equilibrated box pdbs have to be present in the target directory.
Then, execute this script with
     python recenter_solute.py toluene phenol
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


if __name__ == "__main__":
    sol1 = sys.argv[1]
    sol2 = sys.argv[2]
    solutes = [sol1, sol2]
    path = "../" + sol1 + "_" + sol2 + "/input/"
    
    if not os.path.exists(path):
        os.makedirs(path)

    print(f"Changing directory to {path}")
    os.chdir(path)

    recenter_solute_mdtraj_no_bonds(
            input_pdb=f"../../equilibrated_boxes/{sol1}/input/{sol1}_waterbox_equil.pdb",
            output_pdb=f"{sol1}_waterbox_equil_recentered.pdb",
            anchor_selection="resname UNK",
            save_sol_as = "SO1"
        )
    recenter_solute_mdtraj_no_bonds(
            input_pdb=f"../../equilibrated_boxes/{sol2}/input/{sol2}_waterbox_equil.pdb",
            output_pdb=f"{sol2}_waterbox_equil_recentered.pdb",
            anchor_selection="resname UNK",
            save_sol_as = "SO2"
        )
    

