"""Add synthetic noise to float images in [0, 1]."""

import numpy as np


def add_gaussian_noise(img, mean=0.0, var=0.01):
    noise = np.random.normal(mean, var ** 0.5, img.shape)
    return np.clip(img + noise, 0.0, 1.0).astype(np.float32)


def add_salt_pepper_noise(img, amount=0.05):
    """Set ``amount`` of the pixels to white (half) or black (half)."""
    noisy = img.copy()
    h, w = noisy.shape[:2]
    n = int(amount * h * w)
    rows = np.random.randint(0, h, n)
    cols = np.random.randint(0, w, n)
    noisy[rows[: n // 2], cols[: n // 2]] = 1.0
    noisy[rows[n // 2:], cols[n // 2:]] = 0.0
    return noisy
