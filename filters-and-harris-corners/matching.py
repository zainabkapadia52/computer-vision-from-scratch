"""Normalised patch descriptors and sum-of-squared-differences matching."""

import numpy as np


def extract_descriptors(image, corners, patch_size=15):
    """Describe each corner by the normalised grayscale patch around it.

    Corners too close to the border for a full patch are dropped.
    Returns ``(points, descriptors)``.
    """
    half = patch_size // 2
    gray = image.mean(axis=-1) if image.ndim == 3 else image
    h, w = gray.shape

    points, descriptors = [], []
    for y, x in corners:
        if half <= y < h - half and half <= x < w - half:
            patch = gray[y - half:y + half + 1, x - half:x + half + 1].astype(np.float64)
            patch = patch - patch.mean()
            std = patch.std()
            if std > 1e-5:
                patch = patch / std
            points.append((y, x))
            descriptors.append(patch.ravel())
    return np.array(points), np.array(descriptors)


def match_features(desc1, desc2, pts1, pts2):
    """Pair every descriptor in ``desc1`` with its lowest-SSD descriptor in ``desc2``."""
    matches = []
    for i in range(len(desc1)):
        ssd = np.sum((desc2 - desc1[i]) ** 2, axis=1)
        matches.append((tuple(pts1[i]), tuple(pts2[np.argmin(ssd)])))
    return matches
