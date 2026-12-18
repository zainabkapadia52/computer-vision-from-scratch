# Panorama stitching with homographies and RANSAC

Aligning image regions to a reference image and stitching them together, with the warping and the homography estimation written by hand.

## How it works

| File | Contents |
|---|---|
| `warping.py` | `warp_perspective`: inverse mapping. Each output pixel is sent back through H⁻¹ to find its source pixel, so the result has no holes. |
| `homography.py` | Direct linear transform: two equations per point pair, solved for H with SVD. A RANSAC loop fits H on random 4-point samples, keeps the model with the most inliers within 5 px, then refits on all of them. |
| `stitching.py` | Warps every region into the base image's plane and pastes it in, leaving the base image's own pixels untouched. |

SIFT keypoints and the brute-force matcher with Lowe's ratio test come from OpenCV; `cv2.findHomography` and `cv2.warpPerspective` aren't used.

## Run it

```bash
python stitching.py base.png region_2.png region_3.png region_4.png --out stitched.png
```
