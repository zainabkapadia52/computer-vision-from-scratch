"""Perspective warping with a homography, by inverse mapping."""

import numpy as np


def warp_perspective(img, H, output_shape):
    """Warp ``img`` into a new plane, like ``cv2.warpPerspective``.

    ``H`` maps source coordinates to target coordinates. For every pixel of
    the (height, width) output we apply H^-1 to find where it came from in
    the source and copy the nearest source pixel, so the output has no holes.
    """
    h, w = output_shape
    h_in, w_in = img.shape[:2]
    out = np.zeros((h, w) + img.shape[2:], dtype=img.dtype)

    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        raise ValueError("Homography is singular") from None

    for y in range(h):
        for x in range(w):
            sx, sy, sw = H_inv @ np.array([x, y, 1.0])
            sw += 1e-9
            sx = int(round(sx / sw))
            sy = int(round(sy / sw))
            if 0 <= sx < w_in and 0 <= sy < h_in:
                out[y, x] = img[sy, sx]
    return out


def restore_to_reference_plane(img, H, output_shape):
    """Undo a warp: ``H`` maps the reference plane to the warped image."""
    return warp_perspective(img, np.linalg.inv(H), output_shape)
