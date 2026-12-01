"""Rebuilds the five Waterloo train/test partitions used in the paper as folders of symbolic links.

The partitions are generated exactly as in U-Net_segmentation/skin_lesion_segmentation.py:
the original images (files ending in '_orig.jpg') are collected recursively, sorted by path, and
split with train_test_split(test_size=0.2, random_state=k) for k = 0..4. Partition k therefore
contains the same test images used for segmentation in partition k.

Output:
    <out_dir>/split_k/train/*.jpg   (80%, used to train MacroE-Net)
    <out_dir>/split_k/test/*.jpg    (20%, enhanced and evaluated)

Example:
    python MacroENet_code/make_waterloo_splits.py \
        --waterloo_dir "/path/to/waterloo_dataset/waterloo_original_zerodce_baseline/Skin Image Data Set-1/skin_data" \
        --out_dir /path/to/waterloo_splits
"""
import argparse
import os
from pathlib import Path

from sklearn.model_selection import train_test_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--waterloo_dir', type=str, required=True)
    parser.add_argument('--out_dir', type=str, required=True)
    parser.add_argument('--n_splits', type=int, default=5)
    parser.add_argument('--suffix', type=str, default='_orig.jpg')
    args = parser.parse_args()

    paths = []
    for root, _, files in os.walk(args.waterloo_dir):
        for f in files:
            if f.lower().endswith(args.suffix.lower()):
                paths.append(os.path.join(root, f))
    paths = sorted(paths)
    print(f'{len(paths)} original images found (expected 206)')

    stems = [Path(p).stem for p in paths]
    if len(set(stems)) != len(stems):
        raise ValueError('Duplicated file names: the split folders would overwrite images')

    for k in range(args.n_splits):
        train, test = train_test_split(paths, test_size=0.2, random_state=k)
        for name, subset in (('train', train), ('test', test)):
            d = Path(args.out_dir) / f'split_{k}' / name
            d.mkdir(parents=True, exist_ok=True)
            for p in subset:
                link = d / Path(p).name
                if not link.exists():
                    link.symlink_to(os.path.abspath(p))
        print(f'split_{k}: {len(train)} train, {len(test)} test')


if __name__ == '__main__':
    main()
