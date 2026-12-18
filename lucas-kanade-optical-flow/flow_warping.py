"""Backward warping of a frame along its optical flow, scored with PSNR."""

import numpy as np
from scipy.ndimage import map_coordinates

from lucas_kanade import lucas_kanade


def to_gray(frame):
    return (frame[..., :3] @ np.array([0.299, 0.587, 0.114]) / 255.0) if frame.ndim == 3 else frame / 255.0


def warp_channel(channel, u, v):
    """For every target pixel (x, y), sample the source at (x - u, y - v) bilinearly."""
    h, w = channel.shape
    ys, xs = np.indices((h, w))
    coords = np.array([(ys - v).ravel(), (xs - u).ravel()])
    warped = map_coordinates(channel.astype(np.float64), coords, order=1, mode="constant", cval=0)
    return warped.reshape(h, w).astype(channel.dtype)


def warp_with_flow(frame_a, frame_b, window_size=25):
    """Estimate flow from ``frame_a`` to ``frame_b`` and warp ``frame_a`` onto ``frame_b``."""
    u, v = lucas_kanade(to_gray(frame_a), to_gray(frame_b), window_size)
    if frame_a.ndim == 2:
        return warp_channel(frame_a, u, v)
    return np.stack([warp_channel(frame_a[..., c], u, v) for c in range(frame_a.shape[2])], axis=-1)


def psnr(img1, img2, max_value=255.0):
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 20 * np.log10(max_value / np.sqrt(mse))
