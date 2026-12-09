#!/bin/bash
#SBATCH --job-name=json-summary-dump ## create a short name for your job
#SBATCH --time=00:10:00           ## total run time limit (HH:MM:SS)
#SBATCH --nodes=1               # node count
#SBATCH --ntasks=1              # total number of tasks across all nodes
#SBATCH --mem-per-cpu=200G       # memory per cores
#SBATCH --partition=cpu

module load GCCcore/13.3.0
module load Miniconda3

conda run -n score-test python python_scripts/json_summary.py --json_dir analyses/amman/2026_10_05/x_lab_z_date/success --splash_out_dir analyses/amman/2026_10_05 --out_dir analyses/amman/2026_10_05/x_lab_z_date

