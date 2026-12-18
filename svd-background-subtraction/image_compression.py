"""Compress a grayscale image with its top-k singular values.

Usage:
    python image_compression.py path/to/image.jpg --out results/
"""

import argparse
import os

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
from skimage.color import rgb2gray

from svd import low_rank_approximation, reconstruction_error


def load_gray(path):
    image = imageio.imread(path)
    return rgb2gray(image[..., :3]) if image.ndim == 3 else image / 255.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    gray = load_gray(args.image)
    m, n = gray.shape

    # A grid of reconstructions at increasing k
    k_values = np.linspace(1, min(m, n), 15, dtype=int)
    plt.figure(figsize=(12, 8))
    for i, k in enumerate(k_values):
        approx = low_rank_approximation(gray, k)
        plt.subplot(3, 5, i + 1)
        plt.imshow(approx, cmap="gray")
        plt.title(f"k = {k}, MSE = {reconstruction_error(gray, approx):.4f}")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "compression_grid.png"))
    plt.close()

    # Reconstruction error as k grows
    k_values = np.linspace(1, min(m, n), 50, dtype=int)
    errors = [reconstruction_error(gray, low_rank_approximation(gray, k)) for k in k_values]
    plt.figure(figsize=(8, 5))
    plt.plot(k_values, errors, marker="o")
    plt.xlabel("k")
    plt.ylabel("Reconstruction error (MSE)")
    plt.grid(True)
    plt.savefig(os.path.join(args.out, "reconstruction_error.png"))
    plt.close()
    print(f"Saved results to {args.out}/")


if __name__ == "__main__":
    main()
