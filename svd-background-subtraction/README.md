# SVD: image compression and background subtraction

Singular value decomposition built from an eigendecomposition, then used to compress an image and to pull a static background out of a video.

## How it works

- **SVD from scratch** (`svd.py`): the eigenvectors of AᵀA are the right singular vectors, the square roots of its eigenvalues are the singular values, and each left singular vector is uᵢ = A vᵢ / σᵢ.
- **Compression** (`image_compression.py`): keep only the top *k* singular values and measure the reconstruction error as *k* grows. Most of the image is captured by the first few dozen values.
- **Background subtraction** (`background_subtraction.py`): flatten every frame into a column of a (pixels × frames) matrix. The static background is the same in every column, so a rank-2 approximation keeps it. Moving cars change from frame to frame, so they're left in the residual.

## Results

| Compression at increasing *k* | Reconstruction error vs *k* |
|---|---|
| ![](results/compression_grid.png) | ![](results/reconstruction_error.png) |

Original frame, low-rank background, and the moving cars left over:

![](results/background_separation.png)

## Run it

```bash
python image_compression.py photo.jpg --out results/
python background_subtraction.py traffic.mp4 --rank 2 --out results/
```
