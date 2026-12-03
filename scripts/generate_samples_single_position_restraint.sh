#!/bin/bash

# Base directory
base_dir="../data"


########### System specs
system_name="acetone_acetamide" #"ethane_water"
anchor_sol1="C1"
anchor_sol2="C1"
run=4
sim_len=1000  # in ps
add_restraint=1
#########################


model_size='small' #medium
default_dtype='float32' #float64
shifting_style="linear_to_cutoff"
timestep=0.001
tag="v1"

# Script path
script_path="../../../../scripts/sample_states_single_position_restraint.py"

# Input PDB file
############ for production runs
# pdb_file="../../input/${system_name}_waterbox_equil.pdb"
pdb_file="../../input/${system_name}_overlapping_box.pdb"
output_dir="${base_dir}/${system_name}/${shifting_style}_${default_dtype}_run${run}/trajs/"
# lamb_values=( 0.0 0.05 0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.45 0.50 0.55 0.60 0.65 0.70 0.75 0.80 0.85 0.90 0.95 1.0 )



lamb_values=( 0.0 0.05263158 0.10526316 0.15789474 0.21052632
       0.26315789 0.31578947 0.36842105 0.42105263 0.47368421 
       0.52631579 0.57894737 0.63157895 0.68421053 0.73684211
       0.78947368 0.84210526 0.89473684 0.94736842 1.0 )





mkdir -p "$output_dir"
# save settings
save_settings_path="${output_dir}/../"
cat <<EOF > $save_settings_path/save_settings.txt
# Settings file
system_name=$system_name
model_size=$model_size
default_dtype=$default_dtype
shifting_style=$shifting_style
run=$run
pdb=$pdb_file
timestep=$timestep ps
add_restraint=$add_restraint
EOF

cd "$output_dir" || exit

# SLURM submission script generation
for lamb in "${lamb_values[@]}"; do
    # Change to the output directory

    # SLURM job script name
    job_script="job_r${lamb}_${shifting_style}_${tag}.slurm"

    # Create SLURM job script
    cat <<EOF > $job_script
#!/bin/bash
#SBATCH --job-name=r${lamb}_${system_name}_${shifting_style}_${tag}   # Job name
#SBATCH --output=r${lamb}_${tag}.log                # Output log file
#SBATCH --error=r${lamb}_${tag}.err                 # Error log file
#SBATCH -p 4090,ADA

# Load any required modules
source ~/miniconda3/etc/profile.d/conda.sh
conda activate anchor-4D

# Execute the script
python $script_path --lamb $lamb --pdb $pdb_file --sim_len $sim_len --anchor_sol1 $anchor_sol1 --anchor_sol2 $anchor_sol2 --shifting $shifting_style --model_size $model_size --default_dtype $default_dtype --timestep $timestep --tag $tag --add_restraint $add_restraint
EOF

    # Submit the job to SLURM
    echo $job_script
    sbatch $job_script
done

echo "All jobs have been submitted to SLURM."
