"""Stitch image regions onto a base image, and a command-line demo.

Usage:
    python stitching.py base.png region_2.png region_3.png ... --out stitched.png

Each region is matched to the base image with SIFT, its homography is
estimated with RANSAC, and it is warped into the base plane. The base image
itself is never changed; warped pixels only fill in where they land.
"""

import argparse

import imageio.v2 as imageio
import numpy as np

from homography import estimate_homography
from warping import warp_perspective


def stitch(base_img, other_imgs, homographies):
    """Warp each image in ``other_imgs`` into ``base_img``'s plane and paste it on."""
    h, w = base_img.shape[:2]
    stitched = base_img.copy()
    for img, H in zip(other_imgs, homographies):
        if H is None:
            continue
        warped = warp_perspective(img, H, (h, w))
        mask = np.any(warped > 0, axis=-1)
        stitched[mask] = warped[mask]
    return stitched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("regions", nargs="+")
    parser.add_argument("--out", default="stitched.png")
    args = parser.parse_args()

    base = imageio.imread(args.base)[..., :3]
    regions = [imageio.imread(p)[..., :3] for p in args.regions]
    homographies = []
    for path, region in zip(args.regions, regions):
        H = estimate_homography(region, base)
        print(f"{path}: {'homography found' if H is not None else 'not enough matches, skipped'}")
        homographies.append(H)

    imageio.imwrite(args.out, stitch(base, regions, homographies))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
