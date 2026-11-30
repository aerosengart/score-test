#!/bin/bash
#SBATCH --job-name=dump-bin-files ## create a short name for your job
#SBATCH --time=04:00:00           ## total run time limit (HH:MM:SS)
#SBATCH --nodes=1               # node count
#SBATCH --ntasks=1              # total number of tasks across all nodes
#SBATCH --mem-per-cpu=10G       # memory per cores
#SBATCH --partition=cpu

module load Miniconda3
conda activate score-test


bash shell_scripts/dump_bin.sh -s splash -b analyses/amman/2026_10_05/result_satc -o analyses/amman/2026_10_05/temp
