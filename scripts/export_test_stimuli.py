#!/usr/bin/env python
"""Pack the test images of a benchmark dataset into a zip archive, for submitters to download.

Only the stimuli are exported (the original image files, unchanged, named by their basename),
never fixations. Run in the container, e.g.:

    ./run_singularity_server.sh python scripts/export_test_stimuli.py COCO-Freeview COCO-Freeview_test_images.zip
"""
import argparse
import os
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from saliency_benchmarking import datasets  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset', choices=['COCO-Freeview'])
    parser.add_argument('output', help='zip file to write')
    args = parser.parse_args()

    stimuli = datasets.get_coco_freeview_test()
    filenames = list(stimuli.filenames)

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
