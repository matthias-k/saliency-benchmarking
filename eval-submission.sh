#!/bin/bash
# Evaluate a submission locally and keep the full log in <submission>/logs/<UTC timestamp>_<command>.log
# usage: ./eval-submission.sh submissions/<dir> [evaluate.py command, default: process-location] [extra args]

set -o pipefail

location=${1%/}
command=${2:-process-location}
shift 2 2>/dev/null || shift

if [[ ! -f "$location/config.yaml" ]]; then
        echo "$location/config.yaml does not exist" >&2
        exit 1
fi

mkdir -p "$location/logs"
logfile="$location/logs/$(date -u +%Y-%m-%d_%H-%M-%S)_${command}.log"
echo "logging to $logfile"

{
        echo "# $(date -u +%FT%TZ) $(hostname) git:$(git rev-parse --short HEAD)$(git diff --quiet || echo -dirty)"
        echo "# evaluate.py $command $location $*"
        ./eval-singularity.sh "$command" "$location" "$@"
        status=$?
        echo "# exit status: $status"
        exit $status
} 2>&1 | tee "$logfile"
