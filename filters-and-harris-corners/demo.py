"""Denoise an image four ways, detect its Harris corners, and find a template in it.

Usage:
    python demo.py scene.jpg --template template.jpg --out results/

The filters are plain Python loops, so large images are slow; the scene is
resized to at most --max-size pixels on its longer side for the filter step.
"""

import argparse
import os

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import peak_signal_noise_ratio
from skimage.transform import resize

from filters import bilateral_filter, gaussian_filter, mean_filter, median_filter
from harris import detect_harris_corners, draw_corners
from matching import extract_descriptors, match_features
from noise import add_gaussian_noise, add_salt_pepper_noise

FILTERS = {
    "Mean": mean_filter,
    "Median": median_filter,
    "Gaussian": gaussian_filter,
    "Bilateral": bilateral_filter,
}


def load_rgb(path):
    image = imageio.imread(path)
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    return image[..., :3]


def shrink(image, max_size):
    h, w = image.shape[:2]
    scale = min(1.0, max_size / max(h, w))
    return resize(image, (int(h * scale), int(w * scale)), anti_aliasing=True).astype(np.float32)


def denoise_comparison(clean, out_dir):
    for name, noisy in [("gaussian", add_gaussian_noise(clean, var=0.01)),
                        ("salt_pepper", add_salt_pepper_noise(clean, amount=0.05))]:
        results = {n: f(noisy) for n, f in FILTERS.items()}
        fig, axs = plt.subplots(1, len(results) + 1, figsize=(4 * (len(results) + 1), 4))
        axs[0].imshow(noisy)
        axs[0].set_title("Noisy")
        for ax, (n, img) in zip(axs[1:], results.items()):
            psnr = peak_signal_noise_ratio(clean, np.clip(img, 0, 1), data_range=1.0)
            ax.imshow(np.clip(img, 0, 1))
            ax.set_title(f"{n} ({psnr:.1f} dB)")
            print(f"{name:11s} noise | {n:9s} | PSNR {psnr:.2f} dB")
        for ax in axs:
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"denoise_{name}.png"))
        plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene")
    parser.add_argument("--template", help="smaller image to locate in the scene")
    parser.add_argument("--max-size", type=int, default=300)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    scene = load_rgb(args.scene)
    denoise_comparison(shrink(scene, args.max_size), args.out)

    scene_corners = detect_harris_corners(scene)
    print(f"Found {len(scene_corners)} corners in the scene")
    imageio.imwrite(os.path.join(args.out, "harris_scene.png"), draw_corners(scene, scene_corners))

    if args.template:
        template = load_rgb(args.template)
        template_corners = detect_harris_corners(template)
        pts_t, desc_t = extract_descriptors(template, template_corners)
        pts_s, desc_s = extract_descriptors(scene, scene_corners)
        matches = match_features(desc_t, desc_s, pts_t, pts_s)
        matched = draw_corners(scene, [m[1] for m in matches], size=7, color=(0, 255, 0))
        imageio.imwrite(os.path.join(args.out, "template_matches.png"), matched)
        print(f"Matched {len(matches)} template corners into the scene")

    print(f"Saved results to {args.out}/")


if __name__ == "__main__":
    main()
