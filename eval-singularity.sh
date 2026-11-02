#!/bin/bash

hostname
nvidia-smi
./run_singularity_server.sh python evaluate.py "$@"
