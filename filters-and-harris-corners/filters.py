"""Mean, median, Gaussian and bilateral filters written with plain loops.

Every filter works on grayscale (H, W) and colour (H, W, C) float images and
uses reflective padding so the borders are not darkened.
"""

import numpy as np


def _pad(img, k):
    pad = ((k, k), (k, k)) + ((0, 0),) * (img.ndim - 2)
    return np.pad(img, pad, mode="reflect")


def _channels(img):
    """Yield (channel index or None, 2-D view) so 2-D and 3-D images share code."""
    if img.ndim == 2:
        yield None, img
    else:
        for c in range(img.shape[2]):
            yield c, img[:, :, c]


def _apply(img, size, fn):
    """Slide a size x size window over every pixel and set it to fn(window, center)."""
    k = size // 2
    out = np.zeros_like(img, dtype=np.float64)
    for c, channel in _channels(img):
        padded = _pad(channel, k)
        target = out if c is None else out[:, :, c]
        h, w = channel.shape
        for i in range(h):
            for j in range(w):
                target[i, j] = fn(padded[i:i + size, j:j + size], padded[i + k, j + k])
    return out.astype(img.dtype)


def gaussian_kernel(size, sigma):
    k = size // 2
    xx, yy = np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1))
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return kernel / kernel.sum()


def mean_filter(img, kernel_size=3):
    """Replace each pixel with the average of its neighbourhood."""
    return _apply(img, kernel_size, lambda area, _: area.mean())


def median_filter(img, kernel_size=3):
    """Replace each pixel with the median of its neighbourhood (good for salt and pepper)."""
    return _apply(img, kernel_size, lambda area, _: np.median(area))


def gaussian_filter(img, kernel_size=5, sigma=1.0):
    """Weighted average with a Gaussian kernel: near pixels count more."""
    kernel = gaussian_kernel(kernel_size, sigma)
    return _apply(img, kernel_size, lambda area, _: np.sum(area * kernel))


def bilateral_filter(img, diameter=5, sigma_color=0.2, sigma_space=2.0):
    """Edge-preserving smoothing.

    Each neighbour is weighted by its distance from the centre (spatial
    Gaussian) and by how close its intensity is to the centre's (range
    Gaussian), so pixels across an edge barely contribute.
    """
    k = diameter // 2
    xx, yy = np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1))
    spatial = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma_space ** 2))

    def weigh(area, center):
        weights = spatial * np.exp(-((area - center) ** 2) / (2 * sigma_color ** 2))
        total = weights.sum()
        return np.sum(area * weights) / total if total > 0 else center

    return _apply(img, diameter, weigh)
