#!/bin/bash
# Submit the evaluation of a submission as SLURM batch job (non-interactive version of eval-slurm.sh).
# The evaluation log goes to <submission>/logs/ (via eval-submission.sh), SLURM's own output to
# <submission>/logs/slurm-<jobid>.out.
# usage: ./eval-sbatch.sh submissions/<dir> [evaluate.py command, default: process-location] [extra args]

# GPU batch jobs on 2080-galvani fail at start (signal 53) when submitted from a compute node (works from
# the login node galvani-lustre; tested 2026-11-02). Partition bethge works from compute nodes too.
PARTITION=${PARTITION:-bethge}

location=${1%/}
if [[ ! -f "$location/config.yaml" ]]; then
        echo "$location/config.yaml does not exist" >&2
        exit 1
fi
mkdir -p "$location/logs"

sbatch \
        --job-name="eval-$(basename "$location")" \
        --partition="$PARTITION" \
        --time=3-00:00:00 \
        --mem=80G \
        --gres=gpu:1 \
        --chdir="$(pwd)" \
        --output="$location/logs/slurm-%j.out" \
        ./eval-submission.sh "$@"
