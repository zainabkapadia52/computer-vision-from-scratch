"""Dense Lucas-Kanade optical flow from image gradients."""

import numpy as np
from scipy.signal import convolve2d, correlate2d

# Sobel derivative kernels, scaled so a unit ramp gives a gradient of 1.
# They are applied with correlation (not convolution, which would flip them
# and reverse the sign of the gradient).
KX = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float) / 8.0
KY = KX.T


def lucas_kanade(frame1, frame2, window_size=15):
    """Per-pixel flow (u, v) from ``frame1`` to ``frame2`` (grayscale floats).

    Assumes brightness constancy, Ix u + Iy v + It = 0, and that the flow is
    constant inside each window. Summing over the window gives a 2x2 system
    per pixel, solved in closed form:

        [Sxx Sxy] [u]   [-Sxt]
        [Sxy Syy] [v] = [-Syt]
    """
    ix = correlate2d(frame1, KX, mode="same", boundary="symm")
    iy = correlate2d(frame1, KY, mode="same", boundary="symm")
    it = frame2 - frame1

    window = np.ones((window_size, window_size))

    def window_sum(x):
        return convolve2d(x, window, mode="same", boundary="symm")

    sxx, syy, sxy = window_sum(ix * ix), window_sum(iy * iy), window_sum(ix * iy)
    sxt, syt = window_sum(ix * it), window_sum(iy * it)

    det = sxx * syy - sxy * sxy + 1e-6
    u = (-sxt * syy + syt * sxy) / det
    v = (-syt * sxx + sxt * sxy) / det
    return u, v


def draw_flow(gray, u, v, step=12, min_magnitude=0.3):
    """Draw flow arrows on a grayscale frame (values in [0, 1]); returns an RGB uint8 image."""
    import cv2  # only needed for drawing

    frame = cv2.cvtColor((gray * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    h, w = gray.shape
    for y in range(0, h, step):
        for x in range(0, w, step):
            if np.hypot(u[y, x], v[y, x]) > min_magnitude:
                end = (int(round(x + u[y, x])), int(round(y + v[y, x])))
                cv2.arrowedLine(frame, (x, y), end, (255, 0, 0), 1, tipLength=0.5)
    return frame
