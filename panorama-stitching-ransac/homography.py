"""Homography estimation: DLT on four points inside a hand-written RANSAC loop.

SIFT keypoints and the brute-force matcher come from OpenCV; the homography
itself does not use ``cv2.findHomography``.
"""

import cv2
import numpy as np


def detect_keypoints_sift(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return cv2.SIFT_create().detectAndCompute(gray, None)


def match_keypoints(des1, des2, ratio=0.75):
    """Nearest-neighbour matches that pass Lowe's ratio test."""
    good = []
    for pair in cv2.BFMatcher().knnMatch(des1, des2, k=2):
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            good.append(pair[0])
    return good


def homography_dlt(src, dst):
    """Solve A h = 0 for the homography mapping ``src`` -> ``dst`` (4+ points)."""
    rows = []
    for (x, y), (xp, yp) in zip(src, dst):
        rows.append([-x, -y, -1, 0, 0, 0, x * xp, y * xp, xp])
        rows.append([0, 0, 0, -x, -y, -1, x * yp, y * yp, yp])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    h = vt[-1] / vt[-1, -1]
    return h.reshape(3, 3)


def project(H, pts):
    """Apply ``H`` to (N, 2) points, returning (N, 2) points."""
    homogeneous = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    return homogeneous[:, :2] / homogeneous[:, 2:3]


def ransac_homography(src, dst, iterations=1000, threshold=5.0, seed=None):
    """Fit H on random 4-point samples and keep the one with the most inliers,
    then refit it on all of that model's inliers.

    Returns ``(H, inlier_mask)``, or ``(None, None)`` with fewer than 4 matches.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if len(src) < 4:
        return None, None

    rng = np.random.default_rng(seed)
    best_H, best_inliers = None, np.zeros(len(src), dtype=bool)
    for _ in range(iterations):
        sample = rng.choice(len(src), 4, replace=False)
        try:
            H = homography_dlt(src[sample], dst[sample])
        except (np.linalg.LinAlgError, ZeroDivisionError, FloatingPointError):
            continue
        if not np.all(np.isfinite(H)):
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            errors = np.linalg.norm(project(H, src) - dst, axis=1)
        inliers = errors < threshold
        if inliers.sum() > best_inliers.sum():
            best_H, best_inliers = H, inliers

    # Refit on every inlier of the best model for a more precise estimate
    if best_H is not None and best_inliers.sum() > 4:
        best_H = homography_dlt(src[best_inliers], dst[best_inliers])
    return best_H, best_inliers


def estimate_homography(img, ref_img, **ransac_args):
    """Homography mapping ``img`` onto ``ref_img`` from SIFT matches."""
    kp1, des1 = detect_keypoints_sift(img)
    kp2, des2 = detect_keypoints_sift(ref_img)
    matches = match_keypoints(des1, des2)
    src = [kp1[m.queryIdx].pt for m in matches]
    dst = [kp2[m.trainIdx].pt for m in matches]
    H, _ = ransac_homography(src, dst, **ransac_args)
    return H
