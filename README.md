# LuminaRT

**Real-time neural denoising of 1-sample-per-pixel path-traced video, trained without a single clean image.** A recurrent U-Net learns Noise2Noise-style from pairs of independent 1-SPP Blender Cycles renders and reuses its previous output through motion-vector reprojection; on 20 held-out scenes it lifts 1-SPP frames from 10.67 dB to 26.96 dB PSNR (against 512-SPP references) and cuts temporal flicker 16.5x, running as a static FP16 ONNX graph in ONNX Runtime.

<!--
  DEMO GIF: record the viewer (RT\Scripts\python.exe runtime\viewer.py, Split Compare on seq_0019), save it as docs/demo.gif,
  then replace the screenshot below with:   ![LuminaRT viewer demo](docs/demo.gif)
-->

![LuminaRT viewer: 1-SPP input (left) against the denoised frame (right) on validation scene seq_0019](docs/viewer.png)

*The split-screen viewer (ModernGL + Dear ImGui on the ONNX Runtime FP16 engine), validation scene `seq_0019` frame 7: 1-SPP input left of the draggable wipe, LuminaRT right, live PSNR / SSIM against the 512-SPP reference in the telemetry panel (10.71 dB -> 24.00 dB). The timing readouts in this capture come from a short scripted run; the sustained figures are in [Runtime performance](#runtime-performance).*

## Results

All numbers are measured on the 20 validation scenes, which are never used for training: 20 sequences x 8 frames x 2 independent 1-SPP seeds = 320 frames at 512x512, compared with 512-SPP references. Frames go through the display transform used for training-time validation (exposure from the reference's geometric-mean luminance, ACES filmic, sRGB); PSNR uses peak 1.0, SSIM an 11x11 Gaussian window (sigma 1.5).

| Model | PSNR (dB) | SSIM | Bias | Flicker |
|---|---:|---:|---:|---:|
| 1-SPP input | 10.67 | 0.093 | -0.1332 | 0.4994 |
| 60-epoch Log-L1 base model (`last.pt`) | 15.39 | 0.542 | -0.1435 | 0.0197 |
| v1 unbiased fine-tune (`best_unbiased.pt`, epoch 14) | 26.73 | 0.637 | -0.0036 | 0.0309 |
| **LuminaRT v2 locked (`best_v2.pt`, epoch 17), ONNX Runtime FP16** | **26.96** | **0.644** | **-0.0004** | **0.0303** |

*Bias* is the signed mean display-space error against the reference (0 = unbiased, negative = too dark). *Flicker* is the mean of |mask * (O_t - warp(O_t-1))| in the log-irradiance domain, so the shipped model's 0.0303 against the input's 0.4994 is a 16.5x reduction. Rows 1-3 are PyTorch validation passes; row 4 runs the exported 512x512 FP16 graph through ONNX Runtime, and its PSNR / SSIM equal the PyTorch checkpoint's.

The base model's flicker is the lowest in the table, but it is not a win: its output is as dark as the noisy input (-0.1435 against -0.1332). See [Engineering findings](#engineering-findings).

**The temporal path earns its keep.** Frame 0 has no history, so it equals the spatial-only result; by frame 7 the recurrence pulls ahead (ONNX Runtime FP16, same 320 frames):

| | all frames | frame 0 | frame 7 |
|---|---:|---:|---:|
| 1-SPP input | 10.67 dB / 0.093 | 10.62 / 0.079 | 10.74 / 0.109 |
| Spatial-only (history = own noisy frame, mask 0) | 25.50 / 0.482 | 25.59 / 0.474 | 25.60 / 0.489 |
| Full temporal | **26.96 / 0.644** | 25.59 / 0.474 | **26.99 / 0.685** |

(The PyTorch checkpoint scores spatial-only at 25.50 dB / 0.483 over all frames; the FP16 graph gives 0.482.)

![Validation grid: 1-SPP input, LuminaRT output, 512-SPP reference and absolute-error heatmap](docs/val_grid.png)

*Validation scenes `seq_0000`, `seq_0010` and `seq_0019` at frames 0 and 7 (epoch-17 validation grid, downscaled copy). Columns: 1-SPP input, LuminaRT, 512-SPP reference, absolute error (0 to 0.25); per-tile PSNR / SSIM is printed on the tiles. The last row is the hardest case, a curved mirror pillar: 10.71 dB in, 24.00 dB out at frame 7 (the v1 model reached 23.36 dB there).*

## How it works

```
 1-SPP frame t ---> demodulate: log1p(C / (albedo + eps)) --------------------+
                                                                              |
 G-buffer: normal, depth, albedo, motion vectors                              |
          |                                                                   v
          +--> history = warp(previous denoised output)   ---> pack 14 channels  [noisy 3 | history 3 | mask 1 |
          +--> mask    = disocclusion test (depth, normal)                        normal 3 | depth 1 | albedo 3]
                                                                              |
                  U-Net (ONNX Runtime, FP16): out = mask*history + (1-mask)*noisy + delta
                                                                              |
                         remodulate: (exp(out) - 1) * (albedo + eps)  --->  denoised radiance
                         (the log-domain output is next frame's history)
```

**Model.** `src/model.py`: a 775,523-parameter U-Net, 14 input channels to 3 output channels. Four encoder blocks (32, 48, 64, 80 channels, 3x3 convolutions, LeakyReLU 0.1, no normalisation layers, average-pool downsampling), a 96-channel bottleneck at 1/16 resolution, four decoder blocks (bilinear upsampling plus skip connections), and a 3x3 head. The head is zero-initialised, so an untrained network already returns the mask-weighted blend of history and noisy input and learns only a residual.

**Data.** 200 procedurally generated indoor scenes (180 train / 20 validation; rooms with a window, glossy spheres, metallic pillars, rough crates, an area light and coloured spots, a camera fly-through and one moving object or light), rendered with Blender 5.3.1 Cycles on OptiX. Each sequence is 8 frames at 512x512; every frame is rendered twice at 1 SPP with independent seeds (A = 2t, B = 2t + 1) together with albedo (DiffCol + GlossCol), world-space normals, depth and motion vectors. Validation frames also carry a 512-SPP reference. The dataset is 3,200 noisy EXRs plus 160 references (20 scenes x 8 frames): 3,360 32-bit multilayer EXRs, 31.10 GB. (The first render, with only the 20 frame-0 references, was 3,220 files / 29.66 GB; references for frames 1-7 were back-filled so the temporal path can be scored.)

**Training.** Each step runs the recurrent model over a sequence once on the seed-A frames and once on the seed-B frames, and supervises each prediction with the *other* seed's noisy frame, whose noise is independent of the input. 256-pixel random crops, flips and rotations that transform normals and motion vectors consistently, truncated BPTT over 4 frames, AdamW, cosine schedule, FP16 autocast, gradient clipping at 1.0. Three stages:

| Stage | Command | Recipe |
|---|---|---|
| base | `train.py` | 60 epochs, lr 3e-4, batch 4, Log-L1 + edge gradient + temporal loss |
| v1 unbiased | `train.py --finetune-from checkpoints\last.pt --tag unbiased` | 15 epochs, lr 1e-4, relative-L2 1.0 (eps 0.01, target clamp 100) + L1 0.25 + edge gradient 0.25 + temporal 0.5 |
| **v2 locked (shipped)** | `train.py --tag v2_locked` | 20 epochs, lr 5e-5, effective batch 16 (4 x 4 accumulation), relative-L2 (eps 0.25, clamp 100) 1.0 + L1 0.05 + edge-aware smoothness 0.05 + temporal 0.5 |

The v2 run took 27.7 minutes for 20 epochs on the laptop GPU (about 83 s per epoch) at 2.97 GB peak allocated memory after the first epoch (3.78 GB in epoch 1).

## Engineering findings

1. **Log-L1 on 1-SPP data is a median estimator, so the image comes out dark.** The 60-epoch model scored -0.1435 display bias, as dark as the raw input (-0.1332), although the noisy frames' mean matches the 512-SPP reference (linear mean ratio 0.9997), which rules out the data as the cause. Replacing the radiance loss with relative L2 (the Noise2Noise HDR loss, stop-gradient denominator; mean-seeking) took the model from 15.39 dB to 26.73 dB with bias -0.0036, and the v2 refinement reached -0.0004.
2. **The target clamp was measured, not guessed.** Clamping the noisy target at 100 keeps 99.8% of the validation energy; a clamp of 10 keeps 83% (66% on the worst frame) and leaves the render dark.
3. **`rel_l2_eps` tames fireflies.** Raising the denominator floor from 0.01 to 0.25 cuts the cost of a 100-valued firefly on a 0.1-valued pixel from about 499k to 38k (13x) while the loss stays mean-seeking.
4. **Gradient accumulation instead of a bigger GPU.** 4 micro-batches of 4 give an effective batch of 16 at the memory of batch 4 (2.97 GB steady) on a 6 GB laptop GPU that also drives the desktop.
5. **An audit found that `edge_gradient` was not a smoothness term.** It *matches* the prediction's gradients to the noisy target's, which rewards reproducing noise where the signal is flat. The shipped recipe sets it to 0 and adds an edge-aware, range-preserving total-variation prior (`edge_smooth`, guided by normals and depth) instead.
6. **Motion-vector conventions were verified on real data, not assumed.** Blender's Vector pass is y-up; the sampling rule was locked on the real dataset with `data_gen/mvcheck.py` and a 1,400-pair audit, and tests check normals and flow under every flip and rotation.
7. **The disocclusion mask needed the camera's depth shift removed.** Forward camera motion changes every static surface's depth by about the same amount; without subtracting the per-image median shift, the median mask on static geometry sat at about 0.58 instead of about 1.
8. **ONNX export needed two fixes.** The legacy TorchScript exporter (`dynamo=False`, opset 17) emitted dynamic shape arithmetic for the 1080p pad and an undeclared output shape, so a `StaticExport` wrapper (constant pad and crop, declared static shapes) produces fully static graphs; and ONNX Runtime's FP16 converter output was not topologically sorted, so the graph is sorted before `onnx.checker` runs with `full_check`. Demodulation, warping, the mask and remodulation stay outside the graph (the engine runs them in PyTorch).
9. **ONNX Runtime pitfalls on Windows.** `onnxruntime-gpu` is pinned to 1.26.0, the last CUDA 12 build (1.27+ needs CUDA 13 and silently falls back to the CPU provider next to a cu124 PyTorch); `import torch` must come before `import onnxruntime` so torch's bundled CUDA / cuDNN DLLs are the ones loaded; `prefer_nhwc=1` took the 720p graph from 36 ms to 26.6 ms; CUDA graphs, workspace caps, fp32 I/O and channel padding did not help (padding to multiples of 8 was 1.9x slower); and the WDDM driver spills VRAM into system memory when PyTorch's cache and ORT's arenas coexist, so the export script releases PyTorch's cache between stages.
10. **Launch overhead, not bandwidth, dominated the code around the network.** On this laptop each small PyTorch op costs about 15-20 µs to launch, and the warp + disocclusion stage built the same sampling grid four times per frame. Building it once and sampling history, depth and normals in one `grid_sample` (bit-identical, checked with `torch.equal`) took that stage from 4.0 ms to 1.2 ms. Uploading only the five network inputs from pinned memory, instead of all seven frame fields from pageable memory, took the upload from 3.6 ms to 1.1 ms. Together the whole engine went from 17.7 ms to 10.9 ms per frame (same GPU, same day, unchanged output; see the timing caveat under Runtime performance). Reading only the Combined part of the second-seed and reference EXRs (bit-identical) cut sequence decoding from 0.70 s to 0.48 s for training sequences and from 1.05 s to 0.57 s for validation sequences.

## Runtime performance

RTX 3060 Laptop GPU (6 GB), FP16 ONNX graphs (opset 17, static shapes, 1.6 MB each), ONNX Runtime CUDA provider, NHWC, IOBinding with persistent device buffers, 50 warm-up + 500 timed runs, GPU otherwise idle.

| Graph | ORT kernels (mean, p99) | End to end, incl. host copies | Full engine pipeline | VRAM |
|---|---:|---:|---:|---:|
| 512x512 (viewer size) | **8.09 ms** (9.86), 123.6 FPS | 9.46 ms, 105.7 FPS | **10.9 ms**, about 92 FPS | 0.81 GB engine process (ORT session +0.55 GB) |
| 1280x720 | 26.50 ms (27.9), 37.7 FPS | 29.33 ms, 34.1 FPS | 32.2 ms (512 frame mirror-tiled up) | about 1.1 GB for ORT |
| 1920x1080 | 61.00 ms (63.4), 16.4 FPS | 67.01 ms, 14.9 FPS | not measured | about 4.4 GB for ORT |

"Full engine pipeline" is `runtime/denoiser_engine.py --smoke --sequences all` end to end: upload, log-demodulation, warp, disocclusion mask, channel packing, the ONNX Runtime call, and remodulation, averaged over all validation frames. About 3.1 ms of the 10.9 ms is PyTorch work outside the graph plus synchronisation; before the optimisations in finding 10 it was 8.8 ms of 17.7 ms. **Timing caveat:** the 10.9 ms and 32.2 ms figures were captured on an idle GPU just before two last edits that change no GPU work (the ONNX Runtime session now forbids silent CPU fallback, and asynchronous copies are restricted to CUDA targets). The final code reproduces the same PSNR / SSIM, but its own timing run was disturbed by another application using the GPU, so one more idle-GPU timing pass is still to be run before this branch is merged to `main`.

**The blueprint's latency targets were missed.** The targets were 4.5 ms at 720p and 8.0 ms at 1080p; the measured 26.5 ms and 61.0 ms are 5.9x and 7.6x over. The network costs 164 GFLOP per 720p frame (371 GFLOP at 1080p) and ONNX Runtime sustains about 6 TFLOP/s on this GPU, so the targets would need about 36 and 46 TFLOP/s. The full-resolution convolutions are 52% of the multiply-accumulates. Closing the gap takes a network with roughly 5-8x fewer FLOPs or TensorRT; this release keeps the ONNX Runtime baseline. All timings here were taken with the GPU otherwise idle; they rise when other applications share it, and the viewer's telemetry panel shows the live per-stage breakdown.

**Parity.** The ONNX Runtime FP16 engine reproduces `best_v2.pt` on the whole validation set (26.96 dB / 0.644 full, 25.50 / 0.482 spatial-only, no NaN or Inf values). At 720p and 1080p the FP16 graphs stay within about 1e-2 log units of PyTorch (display PSNR against PyTorch 74.8 dB); the FP32 graphs match to 4e-6.

## Verification

**98 automated tests, all passing** (`unittest`, one file per phase):

| Suite | Tests | Covers |
|---|---:|---|
| `tests/test_phase2.py` | 25 | model (exact parameter count, zero-init blend, odd sizes, FP16), warping and disocclusion mask, dataset conventions (normals, flow), flip / rotation augmentation and its randomness, the fast EXR reader, losses, an 8-frame FP16 recurrent pass |
| `tests/test_phase3.py` | 42 | display transform and metrics (exact bias / flicker values, NaN handling), TBPTT unroll, relative L2, Noise2Noise pairing of every loss term, edge-aware terms, gradient accumulation and the fp16 unscale-then-clip order, fine-tune profiles and argument checks, validation, checkpoints, resume and the guards that keep a run from overwriting another run's files |
| `tests/test_phase4.py` | 15 | export contract and static shapes, FP16 graph, ORT CUDA parity, the locked checkpoint and every setting it was trained with, the 512 viewer graph |
| `tests/test_phase5.py` | 16 | engine pipeline against the training pipeline, pinned inputs-only upload, mirror tiling, viewer pixel logic, seek replay equal to sequential playback, a headless self-test that drives the real GUI |

Tests that compare against the shipped model (`checkpoints/best_v2.pt` and its ONNX graphs) report themselves as skipped when those files are absent.

**12-bug mutation testing.** `tests/mutation_check.py` copies the code and checkpoints to a temporary directory and points the copy's config at the real dataset (read only, nothing is linked), so the working tree is never touched. It then injects one realistic one-line bug at a time and requires the test named for that bug to fail. It first confirms that every target test passes, unskipped, on the unmutated copy; a timeout, crash or skip is reported as a harness problem, never as a catch.

| | Injected bug | Caught by |
|---|---|---|
| M1 | motion-vector y sign not flipped (y-up against y-down) | `test_phase2` `test_augmented_warp_still_matches_the_augmented_frame` |
| M2 | view-space normals keep Blender's +Y up | `test_phase2` `test_normal_rules_agree_with_the_geometry_for_every_flip_and_rotation` |
| M3 | Noise2Noise L1 target is the *same* seed's frame | `test_phase3` `test_loss_pairs_each_prediction_with_the_other_seed` |
| M4 | disocclusion mask without the camera depth shift | `test_phase2` `test_mask_is_high_on_static_geometry_and_low_on_a_disocclusion` |
| M5 | recurrent history not detached at the TBPTT boundary | `test_phase3` `test_chunked_backward_equals_one_graph_with_the_same_truncation` |
| M6 | ONNX export pads 1080p with replicate instead of reflect | `test_phase4` `test_ort_cuda_matches_pytorch_in_fp32_and_fp16` |
| M7 | engine feeds history and noisy channels swapped | `test_phase5` `test_network_input_matches_the_training_pipeline` |
| M8 | relative-L2, the shipped recipe's main term, scores a run against its own seed | `test_phase3` `test_the_shipped_recipe_pairs_relative_l2_across_the_seeds_and_temporal_within_each_run` |
| M9 | fp16 gradients clipped before the GradScaler unscales them | `test_phase3` `test_optimizer_step_unscales_before_it_clips` |
| M10 | flicker averaged over T instead of the T - 1 frames with a predecessor | `test_phase3` `test_bias_and_flicker_on_a_known_clip` |
| M11 | training augmentation never rotates | `test_phase2` `test_training_items_draw_every_flip_rotation_and_varied_crops` |
| M12 | a fresh run overwrites an existing `best_<tag>.pt` | `test_phase3` `test_a_fresh_run_never_overwrites_an_existing_best_checkpoint` |

All 12 are caught. The first version of the harness had M1–M7 and caught only 6: M3 passed every test until `TestNoise2NoisePairing` was added. M8–M12 were added after a review of the test suite found no test that checked those behaviours; each has its own new test.

## Quickstart

Tested on Windows 11, Python 3.11, PyTorch 2.6.0+cu124, onnxruntime-gpu 1.26.0, Blender 5.3.1 and an RTX 3060 Laptop GPU. Commands are PowerShell, run from the repository root with the project's virtual environment `RT`.

The trained weights (`checkpoints/`), the dataset (`dataset/`, 31 GB) and the training logs (`runs/`) are git-ignored and not in the repository; generate or train them with the commands below.

```powershell
# environment (install the CUDA 12.4 build of PyTorch first; constraints.txt pins onnxruntime-gpu to 1.26.0)
python -m venv RT
RT\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
RT\Scripts\python.exe -m pip install -c constraints.txt -r requirements.txt

# dataset (Blender is found on PATH or in C:\Program Files\Blender Foundation; or pass --blender / set LUMINART_BLENDER)
RT\Scripts\python.exe data_gen\generate_dataset.py
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --factory-startup --python-exit-code 1 --python data_gen\add_val_references.py -- --dataset dataset   # 512-SPP references for frames 1-7
RT\Scripts\python.exe data_gen\check_dataset.py
RT\Scripts\python.exe data_gen\mvcheck.py dataset\train\seq_0000   # motion-vector convention check on real frames

# training: base model, unbiased fine-tune, shipped v2 recipe (writes checkpoints\best_v2_locked.pt)
RT\Scripts\python.exe src\train.py
RT\Scripts\python.exe src\train.py --finetune-from checkpoints\last.pt --tag unbiased
RT\Scripts\python.exe src\train.py --tag v2_locked

# static FP16 ONNX export + parity, validation, latency and VRAM benchmarks (of checkpoints\best_v2.pt, into checkpoints\)
RT\Scripts\python.exe src\export_onnx.py [--only 512]
RT\Scripts\python.exe src\export_onnx.py --checkpoint checkpoints\best_v2_locked.pt --out-dir exports\v2_locked   # a retrained model, kept apart

# engine smoke test on all validation sequences, then the viewer
RT\Scripts\python.exe runtime\denoiser_engine.py --smoke --sequences all
RT\Scripts\python.exe runtime\viewer.py [--sequence seq_0010] [--fps 10] [--paused] [--onnx checkpoints\luminart_720p_fp16.onnx]

# tests
RT\Scripts\python.exe tests\test_phase2.py
RT\Scripts\python.exe tests\test_phase3.py
RT\Scripts\python.exe tests\test_phase4.py
RT\Scripts\python.exe tests\test_phase5.py
RT\Scripts\python.exe tests\mutation_check.py
```

`export_onnx.py` exports `best_v2.pt` by default; the tests and the viewer expect the shipped graphs in `checkpoints\`, so export a retrained model with `--out-dir` (and pass `--onnx` to the viewer). Re-training with `--tag v2_locked` uses the same recipe as the shipped checkpoint (a test checks every stored setting against the profile) but is not guaranteed to be bit-exact. A run never writes over another run's files: a fresh run refuses to start while its `best_<tag>.pt` or `last_<tag>.pt` exists, and `--resume` refuses a checkpoint whose tag or recipe differs from the command line. `data_gen\add_camera_meta.py` only back-fills camera rotations into datasets rendered before they were recorded; a fresh render already contains them.

**Viewer controls.** Pick the sequence, play / pause / step / scrub (Space, Left / Right), toggle *Full temporal* against *Spatial-Only* (the history resets), choose Split Compare (drag on the image to move the wipe) or one of nine single views (1-SPP input, denoised, 512-SPP reference, absolute-error heatmap, albedo, normals, depth, disocclusion mask, motion vectors), and adjust exposure. The telemetry panel shows the provider and precision, ORT kernel time and the per-stage pipeline breakdown, process VRAM, and live PSNR / SSIM against the 512-SPP reference.

## Repository layout

```
configs/default.yaml     data, model, training settings and the fine-tune profiles (unbiased, v2, v2_locked)
data_gen/                Blender scene generator, EXR renderer, dataset driver, back-fill scripts, dataset and motion-vector checks,
                         and verify_exr.py, the EXR loader that src/ and runtime/ import
src/model.py             recurrent U-Net
src/dataset.py           EXR loading, demodulation, view-space normals, synchronised augmentation
src/warping.py           motion-vector warp and disocclusion mask
src/losses.py            Noise2Noise losses (relative L2, L1, edge-aware terms, temporal)
src/train.py             TBPTT training, accumulation, ACES + sRGB validation, checkpoints, TensorBoard
src/export_onnx.py       static FP16 ONNX export, parity, latency and VRAM benchmarks
runtime/                 ONNX Runtime engine (history, IOBinding, telemetry) and the ModernGL + ImGui viewer
tests/                   98 tests (phases 2-5) and the mutation harness
docs/                    images used by this README
```

## Limitations and future work

**Limitations**

- **Narrow domain.** Training and validation use one procedural generator (200 indoor rooms, diffuse and glossy materials, Cycles passes as inputs). The validation scenes are unseen, but they come from the same generator; nothing here shows generalisation to other scene families, other renderers, or real footage. The 512-SPP references are not noise-free either, which caps the attainable PSNR.
- **A denoiser, not an upscaler.** Input and output have the same resolution. The exported graphs are static: 512x512, 1280x720 and 1920x1080.
- **Latency targets missed** (see [Runtime performance](#runtime-performance)); the viewer needs an NVIDIA GPU with the CUDA 12 stack and moves only the final 8-bit frame to OpenGL (no CUDA-OpenGL interop).
- **Visible artifacts.** Mild low-frequency mottling on flat walls; faint vertical banding inside the window rectangle in later frames (cause not investigated); and a smear on curved mirror reflections: `seq_0019` frame 7 reaches 24.00 dB against 26.99 dB averaged over all scenes at frame 7, most likely because motion vectors follow the pillar's surface, not the reflected virtual images (not tested).
- **One training run per stage.** No seed-to-seed variance was measured.

**Future work (v3)**

- Fuse the remaining pre- and post-processing outside the graph (demodulation, warp, mask, packing, remodulation) into custom CUDA / Triton kernels; it is now about 3 ms of the engine's 10.9 ms, mostly kernel-launch overhead.
- Try the TensorRT execution provider.
- A lighter U-Net with fewer full-resolution channels, which account for 52% of the multiply-accumulates.
- Virtual-image motion vectors for mirror reflections.
- Evaluate on an independently generated scene family and with several training seeds.

## License

MIT License — Copyright (c) 2026 BaliyanDhananjay. See [LICENSE](LICENSE).
