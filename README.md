# computer-vision-from-scratch

Classic computer vision algorithms implemented by hand in NumPy. OpenCV is used only for reading images, drawing, and SIFT keypoints with brute-force matching in the stitching project.

| Project | What's implemented |
|---|---|
| [svd-background-subtraction](svd-background-subtraction) | SVD from an eigendecomposition; image compression with the top *k* singular values; separating a static background from moving cars with a low-rank approximation |
| [filters-and-harris-corners](filters-and-harris-corners) | Mean, median, Gaussian and bilateral filters; Harris corners with directional and radius-based non-maximum suppression; normalised patch descriptors matched by SSD |
| [panorama-stitching-ransac](panorama-stitching-ransac) | Inverse perspective warping; homography by DLT inside a hand-written RANSAC loop with an inlier refit; stitching regions onto a base image |
| [lucas-kanade-optical-flow](lucas-kanade-optical-flow) | Dense Lucas–Kanade flow from image gradients; flow arrows; backward warping along the flow, scored with PSNR |

Each folder has its own README and a command-line script. The result images come from the original runs on the course's images and video, which aren't included.

```bash
pip install -r requirements.txt
```
