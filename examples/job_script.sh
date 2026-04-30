#!/bin/bash
#SBATCH --job-name=esm_watermasses-IDENTIFIER
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --constraint=cpu
#SBATCH --exclusive
#SBATCH --output=esm_watermasses-IDENTIFIER.o%j
#SBATCH --time=1:00:00
#SBATCH --account=ACCOUNT

source $HOME/.bashrc
module load parallel
conda activate esm_watermasses

# Config file
configfile=parameters.yaml
shortname=$(yq read $configfile 'run.short_name')
savepath=$(yq read $configfile 'run.save_path')

# Build coords file
esm_watermasses coords $configfile

# Postprocess results files in parallel
logfile="parallel-process-${SLURM_JOBID}.log"
srun --cpu-bind=none \
    parallel -j $SLURM_CPUS_PER_TASK --delay 0.1 --joblog "${logfile}" \
    esm_watermasses results -f {} $configfile ::: {0..719}

# Concatenate
logfile="parallel-concat-${SLURM_JOBID}.log"
srun --cpu-bind=none \
    parallel -j 5 --delay 0.1 --joblog "${logfile}" \
    ncrcat -h ${savepath}/monthly/${shortname}_{}* \
    ${savepath}/${shortname}_{}_001_060.nc ::: cell HF binned budget transect

# Deflate
logfile="parallel-deflate-${SLURM_JOBID}.log"
srun --cpu-bind=none \
    parallel -j 5 --delay 0.1 --joblog "${logfile}" \
    ncks -4 -L 4 ${savepath}/${shortname}_{}_001_060.nc \
    ${savepath}/${shortname}_{}_001_060_compressed.nc ::: cell HF binned budget transect

