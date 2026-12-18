"""Harris corner detector with two stages of non-maximum suppression."""

import numpy as np

from filters import gaussian_filter

SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
SOBEL_Y = SOBEL_X.T


def to_gray(image):
    if image.ndim == 2:
        return image.astype(np.float32)
    return (image[:, :, 0] * 0.299 + image[:, :, 1] * 0.587 + image[:, :, 2] * 0.114).astype(np.float32)


def sobel_gradients(gray):
    """Ix and Iy by correlating 3x3 Sobel kernels over the image."""
    h, w = gray.shape
    padded = np.pad(gray, 1, mode="reflect")
    ix = np.zeros_like(gray)
    iy = np.zeros_like(gray)
    for i in range(h):
        for j in range(w):
            region = padded[i:i + 3, j:j + 3]
            ix[i, j] = np.sum(region * SOBEL_X)
            iy[i, j] = np.sum(region * SOBEL_Y)
    return ix, iy


def harris_response(gray, k=0.05, window=3, sigma=1.2):
    """R = det(M) - k * trace(M)^2 for the smoothed structure tensor M."""
    smoothed = gaussian_filter(gray, kernel_size=3, sigma=sigma)
    ix, iy = sobel_gradients(smoothed)

    sxx = gaussian_filter(ix ** 2, kernel_size=window, sigma=sigma)
    syy = gaussian_filter(iy ** 2, kernel_size=window, sigma=sigma)
    sxy = gaussian_filter(ix * iy, kernel_size=window, sigma=sigma)

    det = sxx * syy - sxy ** 2
    trace = sxx + syy
    return det - k * trace ** 2, ix, iy


def nms_directional(R, ix, iy, threshold):
    """Keep pixels above ``threshold`` that are a local maximum along their gradient direction."""
    h, w = R.shape
    keep = np.zeros_like(R, dtype=bool)
    angle = np.degrees(np.arctan2(iy, ix)) % 180

    for y in range(1, h - 1):
        for x in range(1, w - 1):
            r = R[y, x]
            if r <= threshold:
                continue
            a = angle[y, x]
            if a < 22.5 or a >= 157.5:
                neighbours = (R[y, x - 1], R[y, x + 1])
            elif a < 67.5:
                neighbours = (R[y - 1, x + 1], R[y + 1, x - 1])
            elif a < 112.5:
                neighbours = (R[y - 1, x], R[y + 1, x])
            else:
                neighbours = (R[y - 1, x - 1], R[y + 1, x + 1])
            if r > neighbours[0] and r > neighbours[1]:
                keep[y, x] = True
    return keep


def nms_radius(points, R, radius=6):
    """Greedy suppression: strongest corners first, no two within ``radius`` pixels."""
    kept = []
    occupied = np.zeros(R.shape, dtype=bool)
    for y, x in sorted(points, key=lambda p: -R[p[0], p[1]]):
        if not occupied[y, x]:
            kept.append((y, x))
            occupied[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1] = True
    return kept


def detect_harris_corners(image, threshold_ratio=0.02, radius=6):
    """Return a list of (row, col) corner positions."""
    R, ix, iy = harris_response(to_gray(image))
    mask = nms_directional(R, ix, iy, threshold_ratio * R.max())
    return nms_radius([tuple(p) for p in np.argwhere(mask)], R, radius)


def draw_corners(image, corners, size=5, color=(255, 0, 0)):
    """Draw a small cross on each corner (no OpenCV needed)."""
    out = image.copy()
    h, w = out.shape[:2]
    for y, x in corners:
        out[y, max(0, x - size):min(w, x + size + 1)] = color
        out[max(0, y - size):min(h, y + size + 1), x] = color
    return out
