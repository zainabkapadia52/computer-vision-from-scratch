# computer-vision-from-scratch

Classic computer vision algorithms implemented by hand in NumPy, each in its own notebook. OpenCV is used only to read images and draw results, and for SIFT keypoints and brute-force matching in the stitching project.

| Project | What's implemented |
|---|---|
| [svd-background-subtraction](svd-background-subtraction) | SVD built from an eigendecomposition; image compression with the top *k* singular values and its reconstruction error; separating a static background from moving cars in a video with a low-rank approximation |
| [filters-and-harris-corners](filters-and-harris-corners) | Mean, median, Gaussian and bilateral filters compared on Gaussian and salt-and-pepper noise; a Harris corner detector with directional and radius-based non-maximum suppression; patch descriptors matched between images with SSD |
| [panorama-stitching-ransac](panorama-stitching-ransac) | Inverse warping with a homography (`warpPerspective` from scratch); SIFT keypoints with homography estimation by DLT and a hand-written RANSAC; stitching several images onto a base image |
| [lucas-kanade-optical-flow](lucas-kanade-optical-flow) | Lucas–Kanade optical flow from image gradients over a local window, drawn as flow arrows on video frames; backward warping one frame onto the next with the estimated flow, measured with PSNR |

## Running the notebooks

The notebooks were written for Google Colab, and their input images and videos were loaded from Google Drive, so the data isn't included. To run one, point its loading cell at your own images or video. The SVD notebook also uses OpenCV's public `lena.jpg` sample.

The filters, SVD and optical-flow notebooks are saved with their outputs, so the results show on GitHub without running them. The panorama notebook was saved without outputs.

```bash
pip install numpy scipy matplotlib opencv-python scikit-image imageio
```
