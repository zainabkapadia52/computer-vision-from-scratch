"""Optical flow on a folder of video frames.

Usage:
    python demo.py path/to/frames/ --gap 8 --out results/

Writes a GIF of flow arrows over the whole clip, and warps frame 1 onto
frame 1 + gap using the estimated flow, printing the PSNR.
"""

import argparse
import os
from glob import glob

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np

from flow_warping import psnr, to_gray, warp_with_flow
from lucas_kanade import draw_flow, lucas_kanade


def load_frames(folder):
    paths = sorted(glob(os.path.join(folder, "*.png")) + glob(os.path.join(folder, "*.jpg")))
    if not paths:
        raise SystemExit(f"No .png or .jpg frames found in {folder}")
    return np.array([imageio.imread(p)[..., :3] for p in paths])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames")
    parser.add_argument("--gap", type=int, default=8)
    parser.add_argument("--window", type=int, default=15)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    frames = load_frames(args.frames)

    arrows = []
    prev = to_gray(frames[0])
    for frame in frames[1:]:
        nxt = to_gray(frame)
        u, v = lucas_kanade(prev, nxt, args.window)
        arrows.append(draw_flow(prev, u, v))
        prev = nxt
    imageio.mimsave(os.path.join(args.out, "optical_flow.gif"), arrows, duration=40)

    if len(frames) > args.gap + 1:
        source, target = frames[1], frames[1 + args.gap]
        warped = warp_with_flow(source, target)
        print(f"PSNR between warped frame and target: {psnr(warped, target):.2f} dB")
        fig, axs = plt.subplots(1, 2, figsize=(14, 5))
        for ax, img, title in zip(axs, [target, warped], ["Target frame", "Warped from earlier frame"]):
            ax.imshow(img)
            ax.set_title(title)
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out, "flow_warp_comparison.png"))
        plt.close()

    print(f"Saved results to {args.out}/")


if __name__ == "__main__":
    main()
