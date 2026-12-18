# Lucas–Kanade optical flow

Dense optical flow from image gradients, and backward warping of one frame onto another along that flow.

## How it works

- **Flow** (`lucas_kanade.py`): brightness constancy gives Iₓu + Iᵧv + Iₜ = 0 at each pixel. Assuming the flow is constant in a window, summing over the window gives a 2×2 system for (u, v) per pixel, solved in closed form. The window sums are computed with a box-filter convolution over the whole image.
- **Arrows**: flow vectors above a minimum length are drawn on a grid over each frame.
- **Warping** (`flow_warping.py`): for every pixel of the later frame, step back along the flow and sample the earlier frame with bilinear interpolation. Pulling pixels instead of pushing them avoids holes. The result is compared with the real later frame using PSNR.

## Run it

```bash
python demo.py path/to/frames/ --gap 8 --out results/
```

`path/to/frames/` is a folder of numbered `.png` or `.jpg` frames. Lucas–Kanade assumes small motion, so large jumps between the two frames reduce the warp quality.
