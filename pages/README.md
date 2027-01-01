# Oak Track / LuminaRT Pages

Serve this directory over HTTP for a local preview. Modules and WebGPU do not run by opening the HTML file directly.

```powershell
.\RT\Scripts\python.exe -B -m http.server 8875 --bind 127.0.0.1 --directory pages
```

## Render and downloads

- `dog/`: 36 WebP comparison pairs (Blender frames 45-80), their report and the full five-second H.264 comparison. Preview images are 384 x 384; the full run was 512 x 512.
- `samples/`: original compressed `.blend`, its procedural generator, and the six-frame EXR pack (58-63). The pack retains all required passes, including both motion-vector pairs. To fit the site budget it stores depth at FLOAT and other channels at HALF and omits the unused alpha and Environment pass. The original six-frame FLOAT archive was also tested by drag and drop.
- `models/luminart_512_fp16.onnx`: the 1,571,688-byte graph, copied byte for byte. Neither protected checkpoints nor the v3.1.0 engine were changed. The browser does not need the GitHub Release to load this graph.

Generate the scene with Blender 5.3.1 in background mode using [the generator](../scripts_examples/make_dog_tree_scene.py), then run the existing bridge with `--frames 1:120 --res 512 --spp 1 --sky-history reset --ref-spp 32 --ref-frames 15,45,75,105 --keep-passes --save-compare --save-noisy-png`. Use `--work-dir <run>/work_passes` and `--output <run>/outputs_512_reset`, then use [the asset builder](../scripts_examples/build_dog_pages_assets.py) to package the result.

On the RTX 3060, the render and denoise bridge finished in 94.2 s. The engine averaged 14.43 ms/frame with a maximum written radiance of 10.4997 and zero nonfinite output values. Against four independent 32-SPP references at frames 15, 45, 75 and 105, the display-space PSNR improved from 16.85 to 24.62 dB and SSIM from 0.367 to 0.602. These are outdoor stress-test measurements, not a general quality guarantee. Grass and foliage still mottle; moving paws, ears and the tail can soften. The bridge reset history at the frame-61 camera change. On a same-pass 50-73 replay with an explicit cut, reset versus keep differed by 6.87/255 on average in sky RGB and were identical on frame 61. That difference alone does not measure which mode is more accurate.

## Browser compute

The 512 x 512 Linear Rec.709 reader accepts ZIP archives with bridge `meta.json` and consecutively numbered scanline EXRs. It supports FLOAT and HALF with ZIP, ZIPS or NONE compression. It does not handle deep or tiled EXRs, color conversion or `.blend` rendering. A module worker runs the 14-channel pipeline and cancels by terminating the worker. The display locks exposure on the first lit frame; any earlier, dark frames use neutral exposure. Files selected or dropped in the browser stay local. Read-only GETs load the static model, runtime and optional sample.

`vendor/` contains [ONNX Runtime Web 1.26.0](https://www.npmjs.com/package/onnxruntime-web/v/1.26.0) with its upstream license and notices. The matching Asyncify WebGPU/WASM binary is gzip-compressed for delivery and decompressed in memory. It does not depend on cross-origin isolation; WASM uses one thread. Interface icons use [Lucide](https://lucide.dev/), licensed under the ISC license.

With the same six-frame HALF/FLOAT pack and fixed exposure, minimum display PSNR versus Python CUDA ORT was 56.28 dB on WebGPU (worst linear absolute error 0.10686) and 64.54 dB on WASM (0.02244). Full UI runs in headless Edge / Chrome took 511 / 483 ms per frame for the WebGPU sample and 1839 / 1799 ms per frame for the original FLOAT pack using one WASM thread. No console, CSP or HTTP errors were observed. These times include browser decode and processing, not just ONNX execution. WebGPU availability varies by browser and driver.

## GitHub Pages and Colab

1. Set **Settings > Pages > Build and deployment > Source > GitHub Actions**. Under **Settings > Environments > github-pages**, allow `v3.2-pages` if deployment branches are restricted. Re-run the Pages action after changing settings if the initial push ran before enablement. A push to `v3.2-pages` deploys only `pages/`; no merge is needed. GitHub only exposes `workflow_dispatch` when the workflow also exists on the default branch.
2. Publish the existing `v3.1.0` tag as a GitHub Release with the three FP16 graphs if it is not already published. The [Colab notebook](https://colab.research.google.com/github/BaliyanDhananjay/Lumina-RT/blob/v3.2-pages/notebooks/LuminaRT_Colab.ipynb) checks all three hashes before rendering. Colab needs a Google account and a GPU session; free GPU availability is not guaranteed. The notebook has been syntax-checked, not run on hosted Colab.