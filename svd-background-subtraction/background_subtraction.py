"""Separate a static background from moving objects in a video with SVD.

Each grayscale frame is flattened into one column of a (pixels x frames)
matrix. The static background is the same in every column, so it is captured
by the top one or two singular values; moving objects are what is left over.

Usage:
    python background_subtraction.py path/to/video.mp4 --rank 2 --out results/
"""

import argparse
import os

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
from skimage.color import rgb2gray

from svd import low_rank_approximation


def frames_to_matrix(frames):
    """(num_frames, h, w) -> (h * w, num_frames), keeping frame order."""
    num_frames, h, w = frames.shape
    return frames.reshape(num_frames, h * w).T


def matrix_to_frames(matrix, h, w):
    """(h * w, num_frames) -> (num_frames, h, w)."""
    return matrix.T.reshape(-1, h, w)


def separate_background(frames, rank=2):
    """Return ``(background, foreground)`` frame stacks for grayscale ``frames``."""
    _, h, w = frames.shape
    background = matrix_to_frames(low_rank_approximation(frames_to_matrix(frames), rank), h, w)
    return background, frames - background


def read_gray_video(path):
    return np.array([rgb2gray(frame[..., :3]) for frame in imageio.mimread(path, memtest=False)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    frames = read_gray_video(args.video)
    background, foreground = separate_background(frames, args.rank)

    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    for ax, img, title, limits in zip(axs, [frames[0], background[0], foreground[0]],
                                      ["Original", "Background (low rank)", "Moving objects"],
                                      [(0, 1), (0, 1), (None, None)]):
        ax.imshow(img, cmap="gray", vmin=limits[0], vmax=limits[1])
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "background_separation.png"))
    plt.close()

    moving = np.clip(np.abs(foreground) / max(np.abs(foreground).max(), 1e-8), 0, 1)
    imageio.mimsave(os.path.join(args.out, "moving_objects.gif"), (moving * 255).astype(np.uint8), duration=40)
    print(f"Saved results to {args.out}/")


if __name__ == "__main__":
    main()
