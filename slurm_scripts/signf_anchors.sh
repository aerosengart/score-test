#!/bin/bash
#SBATCH --job-name=anchor-filteringp ## create a short name for your job
#SBATCH --time=04:00:00           ## total run time limit (HH:MM:SS)
#SBATCH --nodes=1               # node count
#SBATCH --ntasks=1              # total number of tasks across all nodes
#SBATCH --mem-per-cpu=150G       # memory per cores
#SBATCH --partition=cpu

module load GCCcore/13.3.0
module load Miniconda3

conda run -n score-test python python_scripts/signf_anchors.py --cfg analyses/amman/2026_10_05/x_lab_z_date/signf_anch.yaml
