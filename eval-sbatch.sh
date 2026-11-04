#!/bin/bash
# Submit the evaluation of a submission as SLURM batch job (non-interactive version of eval-slurm.sh).
# The evaluation log goes to <submission>/logs/ (via eval-submission.sh), SLURM's own output to
# <submission>/logs/slurm-<jobid>.out.
# usage: ./eval-sbatch.sh submissions/<dir> [evaluate.py command, default: process-location] [extra args]

# GPU batch jobs can fail at start (exit code 0:53) when submitted from a compute node, on 2080-galvani and
# (sometimes) bethge; submitting from the login node galvani-lustre works (2026-11-02).
PARTITION=${PARTITION:-bethge}
# DEPENDENCY=afterany:<jobid> to start only after an earlier job ended (e.g. continue a run that hit the time limit;
# the results npz is resumed as cache). SBATCH_DEPENDENCY in the environment is ignored by sbatch.

location=${1%/}
if [[ ! -f "$location/config.yaml" ]]; then
        echo "$location/config.yaml does not exist" >&2
        exit 1
fi
mkdir -p "$location/logs"

sbatch \
        --job-name="eval-$(basename "$location")" \
        --partition="$PARTITION" \
        ${DEPENDENCY:+--dependency="$DEPENDENCY"} \
        --time=3-00:00:00 \
        --mem=80G \
        --gres=gpu:1 \
        --chdir="$(pwd)" \
        --output="$location/logs/slurm-%j.out" \
        ./eval-submission.sh "$@"
