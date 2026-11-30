#!/bin/bash
#SBATCH --job-name=score-test   # create a short name for your job
#SBATCH --nodes=1               # node count
#SBATCH --ntasks=1              # total number of tasks across all nodes
#SBATCH --mem-per-cpu=150G       # memory per core
#SBATCH --time=48:00:00
#SBATCH --partition=cpu

#source /home/arosenga/miniconda/bin/activate /home/arosenga/miniconda/envs/score-test


module load GCCcore/13.3.0
module load Miniconda3
source activate score-test


## command that runs this file
#     sbatch --depend=afterok:$last_job_sub --array=1-$n_job_arr slurm_scripts/run_score_test.sh $d_config $m_config $anchor_list $out_dir $final_dir $i $n_anch_job $num_anchors 

## $1 - data configuration file
## $2 - model configuration file
## $3 - anchor_list.txt path
## $4 - scratch output directory
## $5 - starting index
## $6 - number of anchors per job
## $7 - number of anchors in anchor_list.txt

## starting index in anchor_list
start_idx=$(( (($SLURM_ARRAY_TASK_ID - 1) * $6) + $5 - 1 ))
## ending index in anchor_list
end_idx=$(( ($SLURM_ARRAY_TASK_ID * $6) + $5 - 1 )) 
## make sure we don't exceed total number of anchors in anchor_list
end_idx=$(( $end_idx < $7 ? $end_idx : $7 ))


## write job output to scratch
SCRATCH_DIR="$4/slurm-$SLURM_ARRAY_JOB_ID-$SLURM_ARRAY_TASK_ID"
mkdir -p "$SCRATCH_DIR"

if [ $start_idx -lt $end_idx ]; then
    ## run score test
    which python
    conda info --envs
    conda run -n score-test python routines/score_test_job.py --d_config $1 --m_config $2 --anchor_list $3 --output $SCRATCH_DIR --start_idx $start_idx --end_idx $end_idx
fi


## get final output directory
export m_config=$2
FINAL_DIR=$(conda run -n score-test python -c "import sys, os, json, yaml; print(yaml.safe_load(open(os.environ.get('m_config')))['out_dir'])")
echo "$FINAL_DIR"

## copy output back to disk
mkdir -p "$FINAL_DIR/failure"
mkdir -p "$FINAL_DIR/success"
mkdir -p "$FINAL_DIR/unstable"

JOB_DIR="$SCRATCH_DIR/score_test"
echo "$JOB_DIR"
cp -r -a "$SCRATCH_DIR/failure/." "$FINAL_DIR/failure/"
cp -r -a "$SCRATCH_DIR/success/." "$FINAL_DIR/success/"
cp -r -a "$SCRATCH_DIR/unstable/." "$FINAL_DIR/unstable/"

