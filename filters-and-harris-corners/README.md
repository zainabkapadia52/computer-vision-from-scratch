# Image filters, Harris corners and template matching

Four denoising filters, a Harris corner detector and patch matching, all written with NumPy loops.

## What's here

| File | Contents |
|---|---|
| `filters.py` | Mean, median, Gaussian and bilateral filters with reflective padding, for grayscale or colour images |
| `noise.py` | Gaussian and salt-and-pepper noise generators |
| `harris.py` | Sobel gradients, the smoothed structure tensor, the Harris response R = det(M) − k·trace(M)², non-maximum suppression along the gradient direction, then radius-based suppression so corners don't cluster |
| `matching.py` | Mean- and variance-normalised patch descriptors around each corner, matched by sum of squared differences |
| `demo.py` | Runs all of it on an image and saves the figures |

## Results

On Gaussian noise the bilateral filter gives the best PSNR, because it smooths within regions but not across edges. On salt-and-pepper noise the median filter is best, because each noisy pixel is an outlier that the median ignores.

| Gaussian noise (σ² = 0.01) | Salt and pepper (5%) |
|---|---|
| ![](results/denoise_gaussian_0.01.png) | ![](results/denoise_saltpepper_0.05.png) |

Harris corners on the template and the scene, and the template's corners matched into the scene:

| Template | Scene | Matches |
|---|---|---|
| ![](results/harris_key.png) | ![](results/harris_mosaic.png) | ![](results/ssd_matches.png) |

## Run it

```bash
python demo.py scene.jpg --template template.jpg --out results/
```

The filters are plain Python loops, so the demo shrinks the scene to 300 px for the filter comparison (`--max-size`).
