#!/bin/bash

#IMAGE=docker/singularity/saliency-benchmark-2022.sif
IMAGE=container/container.sif

tmp_dir=$(mktemp -d -t singularity-home-XXXXXXXX)
echo $tmp_dir

#echo "copy image"
#LOCAL_IMAGE=$tmp_dir/image.sif
#rsync -av --progress $IMAGE $LOCAL_IMAGE
LOCAL_IMAGE=$IMAGE


#echo "copy vim"
#cp -r /home/bethge/mkuemmerer31/.vim $tmp_dir/.vim

mkdir -p $tmp_dir/.vscode-server
mkdir -p $tmp_dir/.conda
mkdir -p $tmp_dir/.ipython
mkdir -p $tmp_dir/.jupyter
mkdir -p $tmp_dir/.local
mkdir -p $tmp_dir/.pylint.d
mkdir -p $tmp_dir/.cache
mkdir -p $tmp_dir/.vim

singularity exec -p --nv \
        --bind $tmp_dir/.vscode-server:/home/bethge/mkuemmerer31/.vscode-server \
        --bind $tmp_dir/.conda:/home/bethge/mkuemmerer31/.conda \
        --bind $tmp_dir/.ipython:/home/bethge/mkuemmerer31/.ipython \
        --bind $tmp_dir/.jupyter:/home/bethge/mkuemmerer31/.jupyter \
        --bind $tmp_dir/.local:/home/bethge/mkuemmerer31/.local \
        --bind $tmp_dir/.pylint.d:/home/bethge/mkuemmerer31/.pylint.d \
        --bind $tmp_dir/.cache:/home/bethge/mkuemmerer31/.cache \
        --bind $tmp_dir/.vim:/home/bethge/mkuemmerer31/.vim \
        --bind /scratch_local \
        --bind /mnt/lustre/work/bethge \
        $LOCAL_IMAGE "$@"
status=$?

rm -rf $tmp_dir
exit $status
