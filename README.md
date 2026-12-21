## Anchor-4D

This repository contains information and instructions on how to install and run relative alchemical transformations for MLIPs with the MACE-OFF23 potential. The two solutes are held on top of each other either by a single position restraint per solute or by a full restraint set using three helper atoms.
We need a combination of several packages.
This repository only contains required information, input data, sample and analysis scripts. The actual code and used packages are stored in two other (forked) repositories:

We forked the openmm-ml and the mace github repositories and made some adjustments. You need both packages to get the entire set-up running.
You will need:

https://github.com/cbc-univie/openmm-ml-anchor-4D and
https://github.com/cbc-univie/mace

## How to install this:

```
git clone git@github.com:cbc-univie/anchor-4D.git
git clone git@github.com:cbc-univie/openmm-ml-anchor-4D.git
git clone git@github.com:cbc-univie/mace.git

mamba create -n anchor-4D python=3.12
mamba activate anchor-4D
mamba install pytorch=2.5.1 pytorch-gpu openmm-torch cudatoolkit nnpops -c conda-forge
mamba install mdtraj mdanalysis pyyaml -c conda-forge

cd openmm-ml-anchor-4D/
pip install .
cd ../mace/
pip install .
```

## Data and initial coordinates

The data folder contains pdb files for all equilibrated small solute boxes (`data/equilibrated_boxes/`). `data/make_overlapping_boxes/` contains two subfolders with scripts that construct initial coordinates for RSFE calculations from these boxes:

- `single_position_restraint/`: set-up as described in the first [dual-coordinate paper](https://pubs.acs.org/jctcce/article/22/15/7558/5228539/Dual-Coordinate-Relative-Free-Energy-Simulations). Output: `data/<sol1>_<sol2>/input/<sol1>_<sol2>_overlapping_box.pdb`
- `full_restraint_set/`: set-up as described in the full restraint set paper (link coming soon). Three helper atoms (residue `DUM`) are added; they are fully decoupled from the system and held in place by position restraints. Each solute is connected to the helper atoms by six restraints (1 distance, 2 angles, 3 dihedrals) using three anchor atoms. Output: `data/<sol1>_<sol2>/input_helper/<sol1>_<sol2>_overlapping_box_with_helper.pdb`

Details are given in the `docu.txt` file of each subfolder.

## Sampling

The scripts folder contains the sampling and analysis scripts (slurm submit and python scripts) for both variants:

| | single position restraint | full restraint set |
|---|---|---|
| sampling | `generate_samples_single_position_restraint.sh`, `sample_states_single_position_restraint.py` | `generate_samples_full_restraint_set.sh`, `sample_states_full_restraint_set.py` |
| analysis | `run_analysis_single_position_restraint.sh`, `calculate_rsfe_single_position_restraint.py` | `run_analysis_full_restraint_set.sh`, `calculate_rsfe_full_restraint_set.py` |

The submit script writes and runs submit scripts for all lambda states. In the submit script you can define the system, lambda schedule, model size, precision, time step and simulation length. Currently, only the `linear_to_cutoff` shifting scheme is implemented, so you should not change this option. To run it, go to the `scripts/` folder and execute e.g.:

```
bash generate_samples_full_restraint_set.sh
```

**Single position restraint:** the anchor atoms of both solutes are set in the submit script (use the anchor atoms from `data/make_overlapping_boxes/single_position_restraint/specs.yaml`). A single job for one lambda state (e.g. ethane to water):

```
python sample_states_single_position_restraint.py --lamb 0.0 --pdb ../data/ethane_water/input/ethane_water_overlapping_box.pdb --sim_len 1000 --anchor_sol1 C1 --anchor_sol2 O --add_restraint 1 --shifting linear_to_cutoff --model_size small --default_dtype float32 --timestep 0.001 --tag v1
```

**Full restraint set:** the anchor atoms are read from `data/specs.yaml` via the system name. They must be the same as the ones used to construct the initial coordinates (`data/make_overlapping_boxes/full_restraint_set/specs.yaml`). A single job for one lambda state:

```
python sample_states_full_restraint_set.py --system_name ethane_water --lamb 0.0 --pdb ../data/ethane_water/input_helper/ethane_water_overlapping_box_with_helper.pdb --specs_file ../data/specs.yaml --sim_len 1000 --shifting linear_to_cutoff --model_size small --default_dtype float32 --timestep 0.001 --tag v1
```

Note that this only works if you have first constructed initial coordinates in `data/make_overlapping_boxes/`.

## Analysis

Before running the analysis, make sure the required dependencies are installed:
```
mamba install -c conda-forge pymbar mdtraj seaborn tqdm pandas
```

The free energy calculation can be performed using either the pairwise BAR or MBAR method (in this application, MBAR can sometimes produce incorrect results and/or fail to converge; in such cases you can apply the mbar_filtered method, see `calculate_rsfe_*.py` for more details).
Free energy calculations can be performed using the provided `run_analysis_*.sh` scripts from the `scripts/` folder.

Example usage:

```
sbatch run_analysis_full_restraint_set.sh --system_name methane_ethane --version v1 --method bar --run 1
sbatch run_analysis_full_restraint_set.sh --system_name methane_ethane --version v1 --method mbar --run 1
sbatch run_analysis_full_restraint_set.sh --system_name methane_ethane --version v1 --method mbar_filtered --run 1 --start_index 6000 --lambda_range 0 4
```

The MBAR analysis produces an overlap matrix and a weight matrix, as well as a .pkl file containing the u_kn matrix and N_k array, which were used for the free energy estimation. The free energy result is printed to a .txt file.
The BAR analysis saves .pkl files for all lambda pairs containing the u_kn matrix and N_k array (existing .pkl files are reused), as well as pairwise overlap and weight matrices. The pairwise free energy differences are printed to a .txt file and need to be summed up to get the final free energy estimate.
