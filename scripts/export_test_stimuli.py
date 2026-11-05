#!/usr/bin/env python
"""Pack the test images of a benchmark dataset into a zip archive, for submitters to download.

Only the stimuli are exported (the original image files, unchanged, named by their basename),
never fixations. Run in the container, e.g.:

    ./run_singularity_server.sh python scripts/export_test_stimuli.py COCO-Freeview COCO-Freeview_test_images.zip

DAEMONS is not part of saliency_benchmarking yet; its test stimuli are read from the r3 dataset job
(see --daemons-location).
"""
import argparse
import os
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pysaliency  # noqa: E402

from saliency_benchmarking import datasets  # noqa: E402

# r3 job deepgaze-vs-scenewalk/datasets/DAEMONS v1.0.1, the one the r3 DAEMONS test centerbias depends on
DAEMONS_LOCATION = '/mnt/lustre/work/bethge/mkuemmerer31/r3_repo/jobs/1ce25e32-4076-46be-8bca-bac1d029e6ac/output/DAEMONS'


def get_daemons_test_filenames(location):
    stimuli = pysaliency.read_hdf5(os.path.join(location, 'stimuli_test.hdf5'))
    filenames = []
    for filename in stimuli.filenames:
        if not os.path.isfile(filename):
            # paths stored relative to where the dataset was created; the images all live in stimuli/
            filename = os.path.join(location, 'stimuli', os.path.basename(filename))
        filenames.append(filename)
    return filenames


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset', choices=['COCO-Freeview', 'DAEMONS'])
    parser.add_argument('output', help='zip file to write')
    parser.add_argument('--daemons-location', default=DAEMONS_LOCATION)
    args = parser.parse_args()

    if args.dataset == 'COCO-Freeview':
        filenames = list(datasets.get_coco_freeview_test().filenames)
    else:
        filenames = get_daemons_test_filenames(args.daemons_location)

    names = [os.path.basename(f) for f in filenames]
    if len(set(names)) != len(names):
        sys.exit("image basenames are not unique, refusing to flatten them into one directory")

    # images are already compressed, so store them as they are
    with zipfile.ZipFile(args.output, 'x', compression=zipfile.ZIP_STORED) as archive:
        for filename, name in zip(filenames, names):
            archive.write(filename, arcname=os.path.join(args.dataset, name))

    print("wrote {} images to {} ({:.0f} MB)".format(len(names), args.output, os.path.getsize(args.output) / 1e6))


if __name__ == '__main__':
    main()
