# LuminaRT

**Real-time neural denoising of 1-sample-per-pixel path-traced video, trained without a single clean image.** A recurrent U-Net learns Noise2Noise-style from pairs of independent 1-SPP Blender Cycles renders and reuses its previous output through motion-vector reprojection; on 20 held-out scenes it lifts 1-SPP frames from 10.67 dB to 26.96 dB PSNR (against 512-SPP references) and cuts temporal flicker 16.5x, running as a static FP16 ONNX graph in ONNX Runtime. A single command also denoises your own Blender scene or exported EXR passes ([Use Your Own Blender Scene / EXRs](#use-your-own-blender-scene--exrs)), and a local web page does the same by drag and drop, with a 1-SPP / LuminaRT split-wipe to scrub and play ([Web UI](#web-ui-v31)).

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

*Bias* is the signed mean display-space error against the reference (0 = unbiased, negative = too dark). *Flicker* is the mean of |mask * (O_t - warp(O_t-1))| in the log-irradiance domain, so the shipped model's 0.0303 against the input's 0.4994 is a 16.5x reduction. Rows 1-3 are PyTorch validation passes; row 4 runs the exported 512x512 FP16 graph through ONNX Runtime with the plain engine history (`runtime/denoiser_engine.py --smoke`, the pipeline the viewer runs, the v2.0.0 behaviour), and its PSNR / SSIM equal the PyTorch checkpoint's (v3.0.1 adds a [stability guard](#stability-guard-v301) to this path: +0.0005 dB). `runtime/denoise_seq.py`, and so the Blender bridge, also resets the history of background pixels by default; see [Supported inputs and limitations](#supported-inputs-and-limitations).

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
10. **Launch overhead, not bandwidth, dominated the code around the network.** On this laptop each small PyTorch op costs about 15-20 µs to launch, and the warp + disocclusion stage built the same sampling grid four times per frame. Building it once and sampling history, depth and normals in one `grid_sample` (bit-identical, checked with `torch.equal`) took that stage from 4.0 ms to 1.2 ms. Uploading only the five network inputs from pinned memory, instead of all seven frame fields from pageable memory, took the upload from 3.6 ms to 1.1 ms. Together the whole engine went from 17.7 ms to 11.1 ms per frame (same GPU, unchanged output; the 11.1 ms is the final idle-GPU re-time under Runtime performance). Reading only the Combined part of the second-seed and reference EXRs (bit-identical) cut sequence decoding from 0.70 s to 0.48 s for training sequences and from 1.05 s to 0.57 s for validation sequences.

## Runtime performance

RTX 3060 Laptop GPU (6 GB), FP16 ONNX graphs (opset 17, static shapes, 1.6 MB each), ONNX Runtime CUDA provider, NHWC, IOBinding with persistent device buffers, 50 warm-up + 500 timed runs, GPU otherwise idle.

| Graph | ORT kernels (mean, p99) | End to end, incl. host copies | Full engine pipeline | VRAM |
|---|---:|---:|---:|---:|
| 512x512 (viewer size) | **8.09 ms** (9.86), 123.6 FPS | 9.46 ms, 105.7 FPS | **11.1 ms** (p99 14.0), about 90 FPS | 0.81 GB engine process (ORT session +0.55 GB) |
| 1280x720 | 26.50 ms (27.9), 37.7 FPS | 29.33 ms, 34.1 FPS | **32.2 ms** (median 32.1, p95 34.0), about 31 FPS, with the desktop at 0.84% of the 3D engine (512 frame mirror-tiled up); 35.4-36.4 ms in three earlier runs with the desktop using the GPU (see below) | 1.72 GB engine process (about 1.1 GB for ORT) |
| 1920x1080 | 61.00 ms (63.4), 16.4 FPS | 67.01 ms, 14.9 FPS | not measured | about 4.4 GB for ORT |

"Full engine pipeline" is `runtime/denoiser_engine.py --smoke --sequences all` end to end: upload, log-demodulation, warp, disocclusion mask, channel packing, the ONNX Runtime call, and remodulation, over all 320 validation frames (20 sequences x 8 frames x 2 seeds). Per stage at 512x512 (mean ms): upload 1.06, demodulation 0.32, warp + mask 1.21, packing 0.23, ONNX Runtime 7.91, remodulation 0.37; about 3.2 ms of the 11.1 ms is PyTorch work outside the graph plus synchronisation (before the optimisations in finding 10: 8.8 ms of 17.7 ms). v3.0.1 adds a `guard` stage (the [stability guard](#stability-guard-v301)) between the network and the remodulation; the table above and the 11.1 ms of this paragraph are the v3.0.0 figures. Measured on the final code with the same protocol, on a quiet GPU (the other processes used 0.9% of the 3D engine on average during the run and 1.4% at most, sampled once a second): the 512x512 graph took 11.36 ms mean (median 11.21, p95 12.84, p99 13.96, 88.1 FPS; ONNX Runtime 7.85 ms, guard 0.66 ms, remodulation 0.09 ms against 0.37 ms before; 0.82 GB), that is +0.26 ms over v3.0.0, with the same 26.96 dB / 0.644. Switching the guard off and on in alternating blocks of 48 frames in one session (450 frames per setting, the other processes at 1.0%) gave 11.49 -> 11.64 ms mean (+0.15; median 11.46 -> 11.52): the two stages the guard touches cost a net +0.39 ms (guard stage +0.57 ms, remodulation -0.18 ms because it now shares the guard's albedo term) and the rest is noise; an earlier session measured +0.32 ms (11.66 -> 11.98). At 720p (the 512 validation frames mirror-tiled up to 1280x720) the run with the quietest GPU (the others at 0.42% on average, 1.18% at most) took 31.60 ms mean (median 31.31, p95 34.16, p99 37.31), 1.74 GB, 27.00 dB / 0.642, with the guard stage at 0.85 ms and the remodulation at 0.11 ms; an A/B of the two settings put the guard at a net +0.46 ms. The ONNX Runtime kernels were 1.7 ms faster in that window than in the 32.16 ms run of v3.0.0, so 720p totals of different days agree only to about 2 ms; three runs earlier the same day, while a browser used the 3D engine in bursts of 6-10% (1.0% on average), took 35.2-35.8 ms, which is what the earlier busy-desktop runs showed too.

**Idle-GPU re-time of the final code.** `nvidia-smi` cannot initialise NVML on this machine, so GPU load was read from the Windows per-engine counters (`\GPU Engine(*)\Utilization Percentage`). For the 512x512 graph the other processes used 0.9% of the 3D engine before and after the run: mean 11.10 ms, median 10.97, p95 12.43, p99 13.97 (min 8.94, max 16.40), 90.1 FPS, ONNX Runtime kernels alone 7.91 ms (p99 9.56), 0.81 GB of VRAM for the process, and the same 26.96 dB / 0.644 with no NaN or Inf values. A second run with the desktop compositor and a chat application active (4.8% of the 3D engine, sampled during the run) took 13.98 ms mean (p99 27.65): the many small PyTorch kernels of the pre- and post-processing time-slice badly against other GPU work, so the idle figure is only valid for an idle GPU. The 720p graph was re-timed idle with the same command (`runtime\denoiser_engine.py --smoke --sequences all --onnx checkpoints\luminart_720p_fp16.onnx`, the 512x512 validation frames mirror-tiled up to 1280x720), this time with the load of the other processes sampled once a second during the run itself: 0.84% of the 3D engine on average (maximum 1.09%, 38 samples; the editor 0.5% and the desktop compositor 0.3%), against 0.74% before and 0.79% after. Mean 32.16 ms, median 32.07, p95 33.96 (ONNX Runtime kernels alone 26.23 ms), about 31 FPS, 1.72 GB of VRAM for the process, and 26.99 dB / 0.642 with no NaN or Inf values. That confirms the 32.2 ms measured earlier and kept in the table. Three earlier runs (2026-12-27) with the desktop busy took 36.4, 35.4 and 36.0 ms mean (median 34.6-35.3, p95 41-44, p99 48-53), but the load of the other processes was sampled differently in each. Run 1 (36.4 ms): sampled only before and after the run, at 1.0% (peak 1.7%) and 3.8% (peak 12.6%) of the 3D engine, so the load during the run is unknown. Run 2 (35.4 ms): sampled during the run, 6.5% on average (peak 9.9%), with 4.3% before and 5.9% after. Run 3 (36.0 ms): sampled during the run, 4.7% (peak 7.1%), with 4.4% after. The load was mostly the desktop compositor and a chat application. So the 36 ms figures are what 720p costs with a normal desktop running, and 32.2 ms what it costs on an idle GPU.

**The blueprint's latency targets were missed.** The targets were 4.5 ms at 720p and 8.0 ms at 1080p; the measured 26.5 ms and 61.0 ms are 5.9x and 7.6x over. The network costs 164 GFLOP per 720p frame (371 GFLOP at 1080p) and ONNX Runtime sustains about 6 TFLOP/s on this GPU, so the targets would need about 36 and 46 TFLOP/s. The full-resolution convolutions are 52% of the multiply-accumulates. Closing the gap takes a network with roughly 5-8x fewer FLOPs or TensorRT; this release keeps the ONNX Runtime baseline. Timings rise when other applications share the GPU, and the viewer's telemetry panel shows the live per-stage breakdown.

**Parity.** The ONNX Runtime FP16 engine reproduces `best_v2.pt` on the whole validation set (26.96 dB / 0.644 full, 25.50 / 0.482 spatial-only, no NaN or Inf values). At 720p and 1080p the FP16 graphs stay within about 1e-2 log units of PyTorch (display PSNR against PyTorch 74.8 dB); the FP32 graphs match to 4e-6.

## Stability guard (v3.0.1)

**What went wrong in v3.0.0.** The network's output is the next frame's history. That loop has a gain of about 1 (power iteration on the history -> output map of a 15x15 window: 0.99 to 1.06 along an unseen test shot) and the network adds a small positive correction (+0.2 to +0.7 in log-irradiance per frame at the glint pixels, until they run away) at bright pixels, with nothing pulling the result back towards the 1-SPP input, so a bright feature that persists keeps growing, exponentially in radiance. On a 240-frame unseen test shot (512x512, 1 SPP, orbiting camera, a chrome sphere under a strip light, `denoise_seq.py` with a cut at frame 161) the written EXRs passed 1e4 radiance at frame 155 and reached 3.0e38, the network output was non-finite from frame 219, the old output guard replaced it with 1e30, `report.json` said `NaN/Inf written: 0` and the run summary printed `nan dB`. With a locked-off camera (no motion, so nothing blurs the history) it is worse, on synthetic static shots with fresh noise every frame: a noise-free emitter of radiance 100 diverged within about 30 frames, one of radiance 10 within about 200, and a plain grey wall within about 300.

**What v3.0.1 does.** Every network output now goes through two limits inside `DenoiserEngine` (so the viewer, `--smoke` and `denoise_seq.py` all have them) before it is remodulated, written or stored as the next history. (1) On every frame that uses the history, a pixel's output may not exceed the brightest sample of the frame's own 1-SPP input (demodulated, per channel) within the 9x9 window around it, unless it is at or below 100 in radiance, the level the loss clamps its targets at; those pixels are never touched. A frame without history (the first of a shot, the one after a cut, every frame of spatial-only mode) has no recurrence behind it and is bit-identical to v3.0.0, so "frame 0 equals the spatial-only result" still holds. (2) A non-finite network output is replaced by the frame's own noisy value (finite, and not above the ceiling), the history is dropped after that frame, and no placeholder such as 1e30 is ever written. A frame with more than 5% of its pixels more than 16x above their ceiling drops the history as well. `report.json` gains a `status` (`ok` or `warning`), its `warnings`, and a `stability` section with the counters (non-finite input and network values replaced, pixels limited by the ceiling and run away, largest radiance written, raw minimum, history resets by reason `cut`, `camera_change`, `gap`, `nonfinite_reset`, `runaway_reset`); the PSNR / SSIM and the PNGs show at most 1e6 radiance, so one extreme pixel can no longer make a whole-run score `nan`, and such a frame is flagged in the summary line instead of hidden.

**How the ceiling was chosen** (all measured; scratch scripts are not part of the repository). Candidates were a cap on the stored history (10 to 10,000 radiance), a neighbourhood clamp of the warped history, a global ceiling on the output, and a local mean + 3 sigma ceiling, each replayed on the 240-frame shot against 8 sparse 256-SPP references, on the 20 validation scenes (both seeds) and on static synthetic shots. A history cap stops the runaway but crushes legitimate bright emitters (at a cap of 100 an emitter of radiance 1e5 comes out at 6 to 7% of its value) and leaves the loop drifting up to the cap; a cap of 10 also dims the emissive strip of the test shot by 6 to 11 percentage points. The window-maximum ceiling keeps noise-free emitters of radiance 100 to 1e5 within 7% of their value for 100 frames (the mean of a 64x64 patch, its edges included; the unguarded loop runs away), bounds an HDR glint, and costs the fewest operations. It is not a calibrated denoiser: for a sparse glint (30% of the pixels hit, radiance 2,700, true mean 810) the guarded output settles at about 1,590, twice the mean, but bounded.

**What it costs and changes.** On the 20 validation scenes, both seeds, 320 frames per setting: plain engine 26.9610 dB / 0.64409 -> 26.9615 / 0.64410, with the sky reset 26.9768 / 0.64921 -> 26.9774 / 0.64922; no frame gets worse by more than 0.002 dB (best +0.018); the guard limits 6,943 pixels in 218 of the 320 frames (at most 328 in one frame); 256 frames differ at all from the unguarded run (a limited frame changes the history of the frames after it) and the other 64, every first frame of a sequence among them, are bit-identical; nothing runs away and nothing is non-finite. On the 240-frame shot (same kept passes, same command, a new output folder): largest radiance written 3.0e38 -> 2,480, no frame above 1e4 (80 before), the run's metrics line went from `PSNR 8.38 -> nan dB` to `8.38 -> 21.71 dB` (SSIM 0.041 -> 0.533; the v3.0.0 mean was 21.57 / 0.531 once frame 240 was limited by hand: it scored 19.39 dB, now 20.41), and the biases of walls, dark pedestal and emissive strip are unchanged on the frames that were healthy. The cost is +0.15 to +0.39 ms per 512x512 frame, depending on how it is measured (see [Runtime performance](#runtime-performance)).

**What it does not fix.** The guard bounds the loop, it does not cure it. In a perfectly locked-off shot the recurrence still drifts up slowly at radiance below the 100 floor, where the ceiling does not act: on the synthetic grey wall (true mean 0.80) the guarded output averages 0.88 at 300 frames, 1.04 at 600, 1.37 at 1000 and 12 at 2000 (capped near 100). Cut the history (`--cut-frames`) at least every ~600 frames of a locked-off shot; the real remedy is a model trained with longer unrolls or a leak towards the input. The guard also leaves the model's own artifacts, and the chrome sphere of the test shot shows three of them in frame 240: a dark cap and a green fringe around its highlight, and a dotted seam where it meets its pedestal. They were traced for v3.1 by replaying the shot through the real engine with every stage kept (scratch scripts, not part of the repository), and the guard is not their cause. It changed 103 pixels of that frame (x 375-396, y 248-260), and in the 622 pixels that sit more than 0.20 below the reference in display luminance (the cap) the output is the same before and after it: 0.161, against 0.518 in the 256-SPP reference and 0.502 in the spatial-only output. The pattern is already in the warped history that enters frame 240: inside the highlight's box (x 360-420, y 228-275) 13.0% of the pixels are below half of the reference luminance, against 2.0% in the spatial-only output, and the history's blue channel is negative in the cap (-0.08 on average). It builds up steadily after the cut at frame 161 (share of the box that collapsed to under half of the spatial-only luminance: 1.3% at frame 165, 3.4% at 175, 5.1% at 200, 13.6% at 240) and faster with the guard off (10.1% at frame 200, until the unguarded loop overflows), so the guard slows it. A ratio-preserving ceiling, which scales the three channels by one factor so that the hue survives, was tried and changes nothing (mean absolute error of the box 0.1660 against 0.1654 and 0.1661 for the two variants, 13.0% and 12.9% too dark), so the ceiling stays the per-channel window maximum. The seam is 1-SPP aliasing of the geometry passes, not recurrence: along the depth edge its dottedness (mean absolute second difference of the display luminance along x) is 0.126 in the spatial-only output against 0.046 in the reference and 0.631 in the 1-SPP input, and the history only moves it to 0.144. All three are training targets for the next model (longer unrolls or a leak of the history towards the input, persistent HDR highlights in the training data, a non-negative output), not something the runtime can repair. Thin geometry also smears, and illumination changes lag by about 2-3 frames. A lower floor (10 or 30) holds low-level drift tighter but changes more of the validation frames (every one of them) and darkens sparse bright highlights more, so the floor stays at the training clamp.

## Verification

**282 automated tests, all passing** (`unittest`, one file per phase, and one for the web UI):

| Suite | Tests | Covers |
|---|---:|---|
| `tests/test_phase2.py` | 25 | model (exact parameter count, zero-init blend, odd sizes, FP16), warping and disocclusion mask, dataset conventions (normals, flow), flip / rotation augmentation and its randomness, the fast EXR reader, losses, an 8-frame FP16 recurrent pass |
| `tests/test_phase3.py` | 42 | display transform and metrics (exact bias / flicker values, NaN handling), TBPTT unroll, relative L2, Noise2Noise pairing of every loss term, edge-aware terms, gradient accumulation and the fp16 unscale-then-clip order, fine-tune profiles and argument checks, validation, checkpoints, resume and the guards that keep a run from overwriting another run's files |
| `tests/test_phase4.py` | 15 | export contract and static shapes, FP16 graph, ORT CUDA parity, the locked checkpoint and every setting it was trained with, the 512 viewer graph |
| `tests/test_phase5.py` | 16 | engine pipeline against the training pipeline, pinned inputs-only upload, mirror tiling, viewer pixel logic, seek replay equal to sequential playback, a headless self-test that drives the real GUI |
| `tests/test_phase6.py` | 95 | the EXR sequence denoiser and the Blender bridge, and the v3.0.1 stability guard (a 240-frame static HDR glint through the real engine, noise-free emitters that keep their radiance, injected NaN / Inf network output, runaway frames, the ceiling's window and floor, the `report.json` counters and status, metrics that stay finite when one frame is extreme, an exporter that leaves no bytecode in `data_gen/__pycache__`): input validation, static-size rejection and output guards that see through path aliases (`\\?\` and `\\localhost\C$` spellings, junctions), cut frames, camera changes and frame-number gaps against a fresh engine, single frames and sequences beyond 8 frames, black albedo / emissive / firefly / sky / non-finite pixels, the clamped linear EXR, the auto exposure on a black first frame, the MP4 / GIF step with a stubbed `ffmpeg`, a stand-in Blender for failure propagation, timeouts, Ctrl-C and cleanup, the `--save-noisy-png` image (the exposure-exact 1-SPP input, written only on request) and the bridge options that reach the denoiser only when set, and real Blender runs on unseen scenes, including the working-space, pixel-aspect, Freestyle and camera warnings (skipped, with the reason, when Blender or CUDA is missing) |
| `tests/test_ui.py` | 89 | the web UI: the streaming multipart parser and its size caps, zip handling (traversal, absolute, drive and reserved names, links, encryption, bombs, the allow-list), settings validation, progress and ETA parsing of both command-line tools, the jobs folder and the shell-free commands, a real HTTP server (Host / Origin / token / CSP, the static whitelist, strict frame names, 411 / 413 / 415 / 429 and what each leaves behind), the single-worker queue, Cancel (a whole process tree killed, the folder gone), TTL and orphan sweeps, the page itself (a JavaScript scanner that needs no Node, the contract of element ids and endpoints, no `innerHTML`, no inline script or style, no external URL, signatures of the guards that only a real browser run showed were needed), the GPU probe's child process (killed with the server), the command-line process (starts, serves, stops, frees the port), and real jobs through the server: an EXR zip, and a `.blend` with a cancelled render (skipped, with the reason, when the GPU, the ONNX graphs or Blender are missing) |

Tests that need the shipped model (`checkpoints/best_v2.pt` and its ONNX graphs), the rendered dataset (`dataset/`), a CUDA GPU or Blender report themselves as skipped, with the reason, when those are absent. Checked on a code-only copy of the repository with neither `checkpoints/` nor `dataset/`: all six suites finish with no failures or errors (282 tests, 121 skipped: 15 in phase 2, 17 in phase 3, 4 in phase 4, 13 in phase 5, 66 in phase 6 and 6 in the web UI's). On the full repository nothing is skipped. The MP4 step of `denoise_seq.py` is tested only against a stubbed `ffmpeg`: `ffmpeg` is not installed on the development machine, so the real H.264 encode has not been run (the GIF path, which needs no `ffmpeg`, is exercised for real).

**63-bug mutation testing.** `tests/mutation_check.py` copies the code and checkpoints to a temporary directory and points the copy's config at the real dataset (read only, nothing is linked), so the working tree is never touched. It then injects one realistic one-line bug at a time and requires the test named for that bug to fail. It first confirms that every target test passes, unskipped, on the unmutated copy; a timeout, crash or skip is reported as a harness problem, never as a catch.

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
| M13 | a cut frame does not reset the recurrent history | `test_phase6` `test_a_cut_frame_resets_the_history_exactly_like_a_fresh_start` |
| M14 | frames of the wrong size are not rejected (they would be tiled or distorted) | `test_phase6` `test_a_resolution_that_does_not_match_the_graph_is_rejected_loudly` |
| M15 | the guard against writing into `dataset/`, `checkpoints/` and `runs/` is inverted | `test_phase6` `test_outputs_in_dataset_checkpoints_or_runs_are_refused_unless_overridden` |
| M16 | `--cut-frames` Blender frame numbers map to the file one frame too early | `test_phase6` `test_cut_frame_numbers_map_to_files_and_unknown_cuts_are_errors` |
| M17 | camera changes on the timeline no longer start a new history | `test_phase6` `test_camera_changes_join_the_explicit_cuts_and_every_number_is_a_blender_frame` |
| M18 | the export saves the user's `.blend` back to disk | `test_phase6` `test_unseen_scene_single_frame_still` |
| M19 | camera rotation stored camera-to-world instead of world-to-camera | `test_phase6` `test_the_bridge_reproduces_the_dataset_passes_and_rotations_of_a_dataset_scene` |
| M20 | background pixels keep their zero motion vectors (a moving camera smears a gradient sky) | `test_phase6` `test_background_pixels_never_reproject_their_history_by_default` |
| M21 | input sanitation catches NaN but lets Inf through | `test_phase6` `test_non_finite_values_are_replaced_and_counted_and_finite_extremes_are_clamped` |
| M22 | a non-finite network output stays in the recurrent history | `test_phase6` `test_a_non_finite_network_output_is_replaced_and_drops_the_history` |
| M23 | the linear EXR keeps the negative radiance the remodulation produces in dark regions | `test_phase6` `test_the_linear_exr_is_clamped_to_zero_and_the_raw_negative_radiance_is_reported` |
| M24 | `--exposure auto` keys on a black first frame (every PNG about 45x too bright) | `test_phase6` `test_a_black_first_frame_does_not_key_the_exposure_and_its_png_follows_with_the_locked_one` |
| M25 | a gap in the frame numbers (1, 3, 5, 7) does not reset the history | `test_phase6` `test_gaps_in_the_frame_numbers_reset_the_history_at_every_gap` |
| M26 | the protected-folder guard compares path text only, so an alias of `runs/` or `dataset/` is accepted | `test_phase6` `test_a_junction_to_a_protected_folder_is_seen_through_by_the_ancestor_walk` |
| M27 | the stability ceiling is computed but never applied (a bright persistent feature grows without bound again) | `test_phase6` `test_a_static_hdr_glint_stays_bounded_for_240_frames_without_any_runaway_or_placeholder` |
| M28 | a non-finite network output is replaced by a huge placeholder (1e30) instead of the frame's own noisy value | `test_phase6` `test_a_non_finite_network_output_is_replaced_by_the_noisy_value_and_drops_the_history` |
| M29 | the history is not dropped after a non-finite network output | `test_phase6` `test_a_non_finite_network_output_is_replaced_by_the_noisy_value_and_drops_the_history` |
| M30 | a frame whose output runs away over a whole region keeps its recurrent history | `test_phase6` `test_a_frame_whose_output_runs_away_over_a_region_drops_the_history` |
| M31 | the ceiling has no floor, so pixels at or below the level the network was trained on can be limited | `test_phase6` `test_the_ceiling_is_the_per_channel_window_maximum_and_never_below_the_floor` |
| M32 | the metrics display the raw output again, so one extreme pixel turns the whole-run PSNR into `nan dB` | `test_phase6` `test_one_extreme_frame_cannot_turn_the_metrics_into_nan_and_is_flagged` |
| M33 | the report no longer counts the non-finite network outputs the engine replaced (the run would say `ok`) | `test_phase6` `test_a_non_finite_network_output_is_counted_warned_and_never_written` |
| M34 | the exporter lets Blender's Python write `cpython-313` `.pyc` files into the repository's `data_gen/__pycache__` again | `test_phase6` `test_a_real_export_leaves_no_bytecode_in_the_repositorys_data_gen` |
| M35 | the explicit zip-slip check for `..` parts is gone (the name is still refused as one that ends in a dot, but no longer as a zip slip) | `test_ui` `test_member_names_that_climb_out_are_absolute_drive_stream_or_windows_reserved_are_rejected` |
| M36 | the upload size cap is not enforced while the body streams in | `test_ui` `test_the_size_caps_are_enforced_while_reading_for_files_and_for_fields` |
| M37 | state-changing requests no longer need the per-process token | `test_ui` `test_state_changing_requests_need_the_token_and_a_same_origin` |
| M38 | a foreign `Origin` is accepted on state-changing requests | `test_ui` `test_state_changing_requests_need_the_token_and_a_same_origin` |
| M39 | the `Host` header is not checked (DNS rebinding) | `test_ui` `test_a_request_with_a_foreign_host_header_is_refused` |
| M40 | the server binds every network interface by default | `test_ui` `test_the_default_bind_is_loopback_and_the_loopback_test_is_exact` |
| M41 | the jobs folder may lie inside `dataset/`, `checkpoints/`, `runs/`, the repository or the demo output | `test_ui` `test_the_jobs_folder_cannot_be_inside_protected_folders` |
| M42 | Cancel kills the job's own process but not the tree below it (Blender and the denoiser would keep the GPU) | `test_ui` `test_cancelling_a_running_job_kills_the_whole_process_tree_and_removes_its_folder` |
| M43 | every scene runs with Blender's autoexec switched on, whatever the user chose | `test_ui` `test_the_command_of_a_scene_is_a_shell_free_list_with_safe_defaults` |
| M44 | the zip allow-list is gone: every member is extracted | `test_ui` `test_inspect_zip_keeps_only_the_sequence_files_flattens_folders_and_skips_the_rest` |
| M45 | the unzip cap counts only the declared sizes (a zip bomb with understated headers fills the disk) | `test_ui` `test_extraction_writes_flat_files_counts_the_bytes_it_really_writes_and_honours_cancel` |
| M46 | the queue has no limit | `test_ui` `test_jobs_run_one_at_a_time_in_order_and_the_queue_limit_is_enforced` |
| M47 | the "before" frame derived from an older `compare_XXXX.png` is its denoised panel (the wipe compares the output with itself) | `test_ui` `test_a_missing_noisy_png_is_cut_out_of_the_compare_image_exactly_and_cached` |
| M48 | the page is served without its Content-Security-Policy | `test_ui` `test_the_page_carries_the_per_process_token_a_strict_csp_and_nosniff` |
| M49 | a symbolic link inside an uploaded zip is accepted | `test_ui` `test_inspect_zip_rejects_duplicates_links_encryption_caps_and_incomplete_sequences` |
| M50 | Delete removes a folder of the jobs root that the server never marked as its own | `test_ui` `test_the_job_folder_is_removed_only_when_it_is_a_marked_child_of_the_jobs_root` |
| M51 | the start-up sweep removes marked folders whose names are not job ids | `test_ui` `test_sweep_orphans_removes_only_marked_old_uuid_named_folders` |
| M52 | `noisy_XXXX.png` holds the denoised frame | `test_phase6` `test_the_noisy_png_is_the_exposure_exact_1_spp_input_and_only_written_on_request` |
| M53 | `compare_panels` cuts the panels one row too high (no longer the inverse of `side_by_side`) | `test_ui` `test_compare_panels_inverts_side_by_side_exactly_for_several_sizes` |
| M54 | text from the server or the user (file names, log lines) reaches the page as HTML instead of `textContent` | `test_ui` `test_app_js_has_no_dangerous_apis_external_urls_or_inline_style_and_uses_textcontent` |
| M55 | the Cancel button calls an endpoint the server does not have | `test_ui` `test_app_js_speaks_the_whole_api_contract` |
| M56 | an element id the script looks up is missing from the page | `test_ui` `test_every_id_of_the_contract_exists_exactly_once_and_no_id_is_repeated` |
| M57 | zip slip at the sink: members are written under their own archive path instead of the planned flat name | `test_ui` `test_extraction_writes_flat_files_counts_the_bytes_it_really_writes_and_honours_cancel` |
| M58 | stopping the server leaves the GPU / Blender probe running (its python child, importing torch, outlives the server) | `test_ui` `test_stopping_the_server_kills_a_probe_that_is_still_running_and_starts_no_other` |
| M59 | the probe's `close()` does not find the child that is running, so it kills nothing | `test_ui` `test_stopping_the_server_kills_a_probe_that_is_still_running_and_starts_no_other` |
| M60 | a probe killed by the shutdown still reports an empty answer (the page would read it as "checked, no CUDA") | `test_ui` `test_stopping_the_server_kills_a_probe_that_is_still_running_and_starts_no_other` |
| M61 | the page never falls back to polling when the browser closes the event stream (a restarted server answers 404), so the job stays "running" for ever | `test_ui` `test_app_js_keeps_the_guards_that_only_a_real_browser_run_can_show` |
| M62 | aborted frame requests of a closed studio take the request count below zero, which lifts the limit of four at a time | `test_ui` `test_app_js_keeps_the_guards_that_only_a_real_browser_run_can_show` |
| M63 | playback waits for ever for a frame that failed to load instead of skipping it | `test_ui` `test_app_js_keeps_the_guards_that_only_a_real_browser_run_can_show` |

All 63 are caught. The first version of the harness had M1–M7 and caught only 6: M3 passed every test until `TestNoise2NoisePairing` was added. M8–M12 were added after a review of the test suite found no test that checked those behaviours; each has its own new test. M13–M22 cover the invariants of the Blender / EXR pipeline, M23–M26 those added by the v3 bug-hunt (the clamped EXR, the exposure of a black first frame, frame-number gaps and path aliases), and M27–M34 the v3.0.1 stability guard (the ceiling, the non-finite replacement and the history drops, the NaN-safe metrics and counters) and the bytecode-free exporter. M35–M57 cover the v3.1 web UI: zip slip, the upload and unzip caps, the token, `Origin` and `Host` checks, the loopback default, the protected jobs folders, Cancel killing the whole process tree, autoexec, the zip allow-list and links, the queue limit, deleting only marked folders, the Content-Security-Policy, `textContent`, and the contract between the page and the server, plus the two command-line changes it needs (`noisy_XXXX.png` and `compare_panels`). The first run of M35–M56 caught 21 of the 22: M35 was missed because a `..` part is also refused by the rule for names that end in a dot, so the explicit zip-slip check could be deleted without any test noticing. The test now pins the answer about zip slip, and M57, which mutates the extraction sink itself, was added with the fix. M58–M60 came from the live smoke test of the finished server, which found the GPU probe's child process (it imports torch) still running after the server had been stopped; the server now kills it, and a test stops a server whose probe is still busy. M61–M63 pin three fixes to the page that a read-only review of `app.js` found and a real browser confirmed (no fallback to polling once the browser had closed the event stream, a request counter that went negative, playback that waited for a frame that failed to load).

## Quickstart

Tested on Windows 11, Python 3.11, PyTorch 2.6.0+cu124, onnxruntime-gpu 1.26.0, Blender 5.3.1 and an RTX 3060 Laptop GPU. Commands are PowerShell, run from the repository root with the project's virtual environment `RT`.

The trained weights (`checkpoints/`), the dataset (`dataset/`, 31 GB) and the training logs (`runs/`) are git-ignored and not in the repository; generate or train them with the commands below. A machine-specific `uv.toml` (it points `uv pip` at this machine's `RT` environment) is git-ignored too and is not part of the repository; the commands below use `python -m pip` and need no `uv`.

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

# your own scene: a .blend through headless Blender + LuminaRT, or exported EXR passes (see "Use Your Own Blender Scene / EXRs")
RT\Scripts\python.exe scripts\render_and_denoise.py --blend scene.blend --output clean --frames 1:24 --save-compare
RT\Scripts\python.exe runtime\denoise_seq.py --input passes --output clean [--onnx 720p] [--cut-frames 25,61] [--save-compare] [--save-noisy-png]

# the same two tools behind a local drag-and-drop page, with a before / after viewer (see "Web UI")
RT\Scripts\python.exe runtime\web_ui.py --open

# tests
RT\Scripts\python.exe tests\test_phase2.py
RT\Scripts\python.exe tests\test_phase3.py
RT\Scripts\python.exe tests\test_phase4.py
RT\Scripts\python.exe tests\test_phase5.py
RT\Scripts\python.exe tests\test_phase6.py
RT\Scripts\python.exe tests\test_ui.py
RT\Scripts\python.exe tests\mutation_check.py
```

`export_onnx.py` exports `best_v2.pt` by default; the tests and the viewer expect the shipped graphs in `checkpoints\`, so export a retrained model with `--out-dir` (and pass `--onnx` to the viewer). Re-training with `--tag v2_locked` uses the same recipe as the shipped checkpoint (a test checks every stored setting against the profile) but is not guaranteed to be bit-exact. A run never writes over another run's files: a fresh run refuses to start while its `best_<tag>.pt` or `last_<tag>.pt` exists, and `--resume` refuses a checkpoint whose tag or recipe differs from the command line. `data_gen\add_camera_meta.py` only back-fills camera rotations into datasets rendered before they were recorded; a fresh render already contains them.

**Viewer controls.** Pick the sequence, play / pause / step / scrub (Space, Left / Right), toggle *Full temporal* against *Spatial-Only* (the history resets), choose Split Compare (drag on the image to move the wipe) or one of nine single views (1-SPP input, denoised, 512-SPP reference, absolute-error heatmap, albedo, normals, depth, disocclusion mask, motion vectors), and adjust exposure. The telemetry panel shows the provider and precision, ORT kernel time and the per-stage pipeline breakdown, process VRAM, and live PSNR / SSIM against the 512-SPP reference.

## Use Your Own Blender Scene / EXRs

LuminaRT denoises Cycles renders from their **multi-layer EXR passes** (the noisy Combined pass plus albedo, normals, depth and motion vectors); it cannot denoise a finished PNG or MP4. There are two entry points on one engine.

**A `.blend` file** (needs Blender 5.x, found through `--blender`, `LUMINART_BLENDER`, `PATH` or `C:\Program Files\Blender Foundation`):

```powershell
# an animation: Blender frames 1 to 24 at 1 SPP and 512x512; clean\ gets linear EXRs, PNGs, compare.gif or .mp4, report.json
RT\Scripts\python.exe scripts\render_and_denoise.py --blend scene.blend --output clean --frames 1:24 --save-compare
# one still render at 1280x720 (the 720p graph needs about 1.1 GB of VRAM; --res 1080p about 4.4 GB, with a warning)
RT\Scripts\python.exe scripts\render_and_denoise.py --blend model.blend --output clean --frames 1:1 --res 720p
```

**Exported EXRs** (no Blender needed):

```powershell
RT\Scripts\python.exe runtime\denoise_seq.py --input passes --output clean --save-compare
RT\Scripts\python.exe runtime\denoise_seq.py --input passes --output clean --onnx 720p --cut-frames 25,61   # history reset at scene cuts
```

`passes\` holds `frame_0000_seedA.exr, frame_0001_seedA.exr, ...` (multi-part Cycles EXRs with the parts Combined, Depth, Normal, Vector, Diffuse Color and Glossy Color) and a `meta.json` with `frames_rendered` and `camera_world_to_view`: one world-to-camera rotation per frame, which turns the world-space Normal pass into the view-space normals the network was trained on (optionally `blender_frames`, the Blender frame number of each file). `--keep-passes` leaves exactly that folder behind, the dataset renderer writes it, and `dataset\val\seq_0019` is a valid input (its 512-SPP references are scored automatically).

**What the bridge does.** Two processes, so all of Blender's OptiX memory is gone before inference starts. Phase A runs headless Blender (`--factory-startup --disable-autoexec --python-exit-code 1`, under a timeout) and exports the dataset's passes with the dataset's own `enable_passes` and `view_rotation` code; a test rebuilds a validation scene, exports it through the bridge and finds the albedo, normal, depth, motion-vector and environment passes of all 8 frames bit-identical to the stored dataset (the noisy Combined pass agrees to within GPU run-to-run noise). Phase B runs `denoise_seq.py` on them. The `.blend` is never saved: its SHA-256 is compared before and after and recorded in `report.json`. In memory the export forces Cycles with its own denoiser off, no motion blur, no render border, one view layer without a sample override, the compositor bypassed (a scene's compositor tree cannot alter the raw passes), square pixels (another pixel aspect is reset to 1:1, with a warning) and the preset's resolution (an aspect-ratio change is reported); lights, bounces, materials, world and camera stay the artist's. Frame numbers (`--frames`, `--cut-frames`, `--ref-frames`) are Blender frame numbers and name the outputs (`denoised_0001.exr` is Blender frame 1); camera switches on the timeline start a new history automatically. Further options: `--spp`, `--seed`, `--ref-spp 256` (renders high-SPP references of a few frames and reports PSNR / SSIM on your scene), `--work-dir`, `--keep-passes`, `--timeout`, `--spatial-only`, `--exposure`, `--cpu-fallback`, `--allow-autoexec` (see [Supported inputs and limitations](#supported-inputs-and-limitations)). Ctrl-C kills the whole process tree of Blender or of the denoiser and removes the temporary pass files the bridge created: a `--work-dir` that existed before the run stays in place, and with `--keep-passes` finished passes are kept. Blender 5.3's embedded Python (3.13) ignores `PYTHONDONTWRITEBYTECODE`, so the exporter sets `sys.dont_write_bytecode` itself, before it imports the repository's `data_gen` helpers: a real export leaves `data_gen/__pycache__` exactly as it found it (a test compares the folder before and after a Blender run).

**Outputs.** `denoised_XXXX.exr` (linear 32-bit float RGB, clamped to >= 0.0, ready for compositing), `denoised_XXXX.png` (ACES filmic + sRGB at one exposure for the whole sequence: `--exposure auto`, or a multiplier), `noisy_XXXX.png` (only with `--save-noisy-png`: the 1-SPP input at that same exposure, the "before" of a before / after wipe), `compare_XXXX.png` with `compare.mp4` (ffmpeg on PATH) or `compare.gif`, and `report.json` (resolution, graph and checkpoint metadata, execution provider, per-frame timing mean / median / p95 / p99, VRAM, history resets with their reasons, `working_space`, a `status` (`ok` or `warning`) with its `warnings`, the `stability` counters, NaN / Inf counts, PSNR / SSIM when references exist). Four details that are easy to trip over:

- **The linear EXR has no negative values.** The remodulation, `(exp(out) - 1) * albedo`, can dip below zero in dark and black-albedo regions (about -0.3 at the worst measured), so the written `denoised_XXXX.exr` is clamped at 0.0. `report.json` keeps the raw output in `linear_output`: `raw_negative_values`, `raw_min_radiance` and `clamped_to_zero`. The PNGs and the PSNR / SSIM do not change (the display transform already clamps at 0), and neither does the recurrence, which carries the unclamped log-domain output.
- **Auto exposure keys on the first lit frame.** `--exposure auto` fixes one exposure for the whole sequence from the first frame whose 1-SPP input has a mean luminance above 1e-4 (each pixel capped at 1.0, so a single firefly does not count as light), so a black first frame no longer sets it. The PNGs and compare panels of the earlier, near-black frames are written after the exposure locks, with the same value (`exposure.locked_on_frame`, `exposure.deferred_frames`), and a sequence that is black throughout uses 1.0. A slow fade from black keys on the first frame above the threshold, however dim; give such shots a fixed `--exposure`.
- **History resets carry a reason.** Every entry of `history_resets` in `report.json` is `cut` (a frame named in `--cut-frames`), `camera_change` (the camera switched on the timeline) or `gap` (the `blender_frames` in `meta.json` are not consecutive, as in 1, 3, 5, 7: a frame that does not follow its predecessor cannot reuse its history, so the history restarts at every gap); those start the named frame without history. `nonfinite_reset` and `runaway_reset` (marked `"after_this_frame": true`) are the stability guard dropping the history after the named frame because its network output was non-finite or ran away over a region; the status of such a run is `warning`.
- **The MP4 comes from an explicit frame list.** `compare.mp4` is encoded from the `compare_XXXX.png` frames this run wrote, in sequence order, so files left over from an earlier run are never picked up and gaps in the frame numbers do not cut it short. If `ffmpeg` is missing or fails, `compare.gif` is written instead (up to 120 frames, 960 px wide).

![An unseen open-air test scene: 1-SPP input and LuminaRT output at frame 16 of a 16-frame sequence](docs/unseen_scene.png)

*Frame 16 of an unseen test scene (`tests/make_unseen_scene.py`: checker floor, a pure-black cube, a visible emissive panel, a chrome sphere, a gradient sky, an orbiting camera; 1 SPP, no cut, so 15 frames of history).*

### Supported inputs and limitations

- **Cycles passes, not video.** The input is the multi-layer EXR layout above; PNG or MP4 renders and other renderers' passes are not supported, and a scene without an active camera stops with an error that names the fix.
- **Three static sizes.** 512x512, 1280x720 and 1920x1080. Frames of another size are rejected with the expected height x width and the available presets, never resized. `--res` renders at the preset size and reports an aspect-ratio change. At 1080p the ONNX Runtime session alone takes about 4.4 GB, so it does not fit next to a browser or a game on a 6 GB laptop GPU.
- **Trained on 200 indoor rooms** of diffuse and glossy materials. Hair, foliage, volumes and fog, heavy glass and refraction, caustics and outdoor scenes are out of distribution, and so are scenes much larger than the 30-unit depth range the network saw (depth is clamped at 30 units). The generator hid its lights from the camera, so visible emissive surfaces are new to the network too.
- **Measured on one unseen scene** (open air, a sky about 10x brighter than any training scene, 1 SPP, 256-SPP references). A single still goes from 18.03 dB / 0.559 to 26.47 dB / 0.746, and the 16-frame sequence from 17.93 dB / 0.540 to 26.46 dB / 0.856 (frames 1-8: 26.74 dB, frames 9-16: 26.19 dB; spatial-only 26.24 dB / 0.746). On the still, the emissive panel came out within 2% of the reference, but lit geometry is 12% and the sky 8% too bright in linear luminance (the 1-SPP input is unbiased), and the pure-black cube is lifted from 0.003 to about 0.07. One scene and one seed, not a benchmark.
- **Long sequences.** The model was trained on 8 frames; the recurrence runs for as many as you give it. In v3.0.0 a bright persistent feature made it run away within a few hundred frames (see [Stability guard](#stability-guard-v301)); v3.0.1 bounds that. On the 16-frame test scene nothing produced NaN or Inf and the frames inspected (10 and 16) show no ghost trails, but the benefit of the history fades: on the test scene the PSNR advantage over spatial-only was +0.4 dB over frames 1-8 (best +0.8 dB at frame 3) and gone by frame 15, while SSIM stayed much higher (0.873 against 0.748 at frame 16). A cut at frame 9 (`--cut-frames 9`) brought frames 9-16 back to 26.61 dB, so for long shots a history reset every few frames trades temporal smoothness for PSNR. Mirror reflections stay soft, very dark objects get a faint halo and a moving floor texture wobbles slightly.
- **The background never uses the history** (`--sky-history reset`, the default of `denoise_seq.py` and so of the bridge). Cycles writes zero motion vectors on the world background even while the camera moves, so with the plain engine behaviour a bright gradient sky was smeared more with every frame: PSNR fell from 26.5 to 22.9 dB over 16 frames, and the growth in error was entirely in the sky (`--sky-history keep` reproduces this). The reset gives those pixels a motion that leaves the frame; the engine's reprojection (border padding) then fills their history with the previous output's bottom-right corner pixel, a constant, and their disocclusion mask is 0. The network therefore gets a mask-0, spatial-denoising input that is close to, but not identical with, the cases it was trained on (frame 0 and disocclusions). On the 20 validation scenes, whose windows show a uniform sky, the reset scored 26.977 dB / 0.649 against 26.961 / 0.644 for the plain history, over both noise seeds (320 frames per setting, the headline protocol; on the seed-A frames alone, 160 frames, 26.971 / 0.649 against 26.957 / 0.644).
- **The viewer and the headline numbers use the plain history.** `runtime/viewer.py` and `runtime/denoiser_engine.py --smoke` keep the plain engine history (the v2.0.0 behaviour, now with the v3.0.1 stability guard), and the Results and Runtime performance numbers are for that path. The unseen-scene figures above were measured with `denoise_seq.py`, i.e. with the reset, except the 22.9 dB case, which is its `--sky-history keep` run. `runtime/denoise_seq.py`, and so `scripts/render_and_denoise.py`, defaults to `--sky-history reset` (`--sky-history keep` on either of them gives the plain behaviour; the bridge passes the option on only when it is not the default).
- **Scripts and drivers do not run.** Blender is started with `--disable-autoexec` and opens the file without trusting it, so drivers with Python expressions and embedded scripts stay off, and an animation that relies on them can differ from the artist's viewport. `--allow-autoexec` switches them on; use it only for files you trust.
- **Colour management and camera settings.** The network, the luminance weights and the PNG display transform assume Linear Rec.709, Blender's default working space. Blender 5 lets a file use another one (ACEScg, for example): the export records it as `working_space` in `meta.json` and `report.json` and warns when it is not Linear Rec.709, but it does not convert the passes. A pixel aspect other than 1:1 is reset to 1:1 with a warning. Freestyle being on (the scene's switch and the view layer's, which is on by default), or an orthographic or panoramic active camera (every training render used a perspective camera), is only warned about and left as it is.
- **Hardware.** An NVIDIA GPU with the CUDA 12 stack for the denoiser; the Cycles export uses OptiX or CUDA (`--cpu-fallback` renders on the CPU).
- **Not verified end to end on this hardware.** (1) The `ffmpeg` MP4 path: no `ffmpeg` is on this machine's PATH, so that code is covered only by unit tests with a stubbed `ffmpeg`; every real run wrote `compare.gif`. (2) A live 1080p bridge run: only its VRAM warning and the 1920x1080 size handed to Blender are tested, with a stand-in Blender. The 1080p graph itself was exported, parity-checked and benchmarked, but no 1080p frames went through `scripts/render_and_denoise.py` or `denoise_seq.py`. The same holds for 720p, whose graph was only run by the engine on 512x512 frames mirror-tiled up; the bridge and `denoise_seq.py` have so far only run with the 512x512 graph. (3) The web page was driven in Chromium-based browsers only (the VS Code integrated browser and Edge, one machine); Firefox and Safari were not tried, and no 720p or 1080p job went through it.

## Web UI (v3.1)

![LuminaRT local web UI on the 240-frame test shot: job setup on the left, the 1-SPP / LuminaRT split-wipe with its timeline on the right](docs/ui.png)

*The local web UI on the 10 s test shot, opened with `http://127.0.0.1:8765/?demo&frame=161`: the 1-SPP input left of the draggable wipe, LuminaRT right, the timeline with its history-reset ticks, the job setup in the sidebar; the health panel, the downloads and the log are below the fold.*

A local, drag-and-drop front end for the two command-line tools above. The server is the Python standard library and the page is one static HTML / CSS / JS bundle (`runtime/web_static/`): no new packages, no CDN, nothing leaves the machine, and it works offline. Every job runs in a child process, one at a time, so the server itself never imports PyTorch or ONNX Runtime and never holds GPU memory.

```powershell
RT\Scripts\python.exe runtime\web_ui.py --open        # http://127.0.0.1:8765/   (Ctrl-C stops it, and kills a running job)
```

**Three ways in.** Drop a Blender scene (`.blend`: `scripts/render_and_denoise.py` renders it with Cycles at 1 SPP and denoises it), drop a `.zip` of multi-layer EXRs (`frame_XXXX_seedA.exr` and `meta.json`, what `render_and_denoise.py --keep-passes` writes: `runtime/denoise_seq.py`, no Blender needed), or press **Instant demo**, which opens a finished output folder in under a second (scrub, wipe, play, read the report) without rendering anything. The demo folder is `--demo-dir`, else `$LUMINART_DEMO_DIR`, else the developer's `~/Downloads/luminart_demo_10s/outputs_512_v301`; a fresh clone has none of these, and then the button says "not available" until `--demo-dir` points at any finished output folder (`report.json`, `denoised_XXXX.png` and `noisy_XXXX.png` or `compare_XXXX.png`; folders written before `--save-noisy-png` existed work, the exposure-exact 1-SPP frame is cut out of `compare_XXXX.png`). `/?demo&frame=N` opens the demo at frame N. Settings: preset (512x512 about 0.81 GB of VRAM and 90 FPS, 720p 1.72 GB and 31 FPS, 1080p 4.4 GB for the ONNX Runtime session alone, with a prominent warning on a 6 GB card; an EXR zip detects its preset from the frames), frame range, SPP, seed, cut frames, sky history, spatial-only; under Advanced `--keep-passes` and `--allow-autoexec` (off by default: it lets the scene run its own Python drivers and scripts, so only for files you trust).

**While it runs.** One GPU job at a time: further uploads wait in a small FIFO queue (`--max-queue`, default 4) with their position shown. The page follows the job through Uploading, Preparing, Blender Rendering, LuminaRT Denoising, Packaging and Done with a frame counter, an ETA and a scrolling log, over Server-Sent Events (it falls back to polling). **Cancel** kills the whole process tree (`taskkill /T /F`: Blender, the denoiser and whatever they started) and removes the job's folder (during the upload it aborts the upload, and the server removes what it had received); **Delete** and a time-to-live (`--job-ttl-hours`, default 24) clear finished jobs. On Windows the children are also put in a job object, so they die with the server even when it is killed (checked: the server killed mid-render took Blender and the denoiser with it), and a crashed UI cannot leave Blender holding the GPU. A page that was following a job when the server was restarted reports the job as gone instead of waiting for it.

**The results studio** shows the 1-SPP input and LuminaRT's output as two synchronised canvases with a draggable split-wipe and plays them at 12 or 24 fps (0.5x / 1x, looping) from PNG frames decoded ahead of the playhead, so it needs no `ffmpeg`. A timeline scrubber carries tick marks where the history was reset (`cut`, `camera_change`, `gap`, and the stability guard's own resets), a 1x / 2x / 4x pixelated zoom is there for looking at edges and highlights, and the keyboard works (`Space`, `Left` / `Right`, `Shift` for 10 frames, `Home` / `End`, `1` `2` `4`, `L`). Next to it a health panel renders `report.json`: status and warnings, resolution, execution provider, ms per frame (mean / median / p95), the largest radiance written, the raw minimum and negative-value counts, the stability counters (pixels held by the ceiling, runaway, non-finite) and every history reset. Downloads: the denoised EXRs and PNGs (streamed zips), `compare.mp4` (needs `ffmpeg`) or `compare.gif`, `report.json` and, with `--keep-passes`, the pass files.

**Security.** The server can run Blender and write files, so it is closed by default. It binds `127.0.0.1` (another `--host` prints a warning: anyone who can reach the port can then submit jobs). Every request's `Host` header must be the server's own (DNS rebinding), and every `POST` / `DELETE` needs the per-process secret token the page carries plus, when a browser sends one, a same-origin `Origin`, so other websites cannot drive it (no CORS headers are ever sent). Uploads are `.blend` / `.zip` only and size-capped while they stream in (`--max-upload-mb`, default 500). The client's file name is never used for a path or a command (fixed names, list-form `subprocess` calls, never a shell). Zips are checked for traversal (`..`, absolute, drive, stream and Windows-reserved names), links and encryption; only the pass EXRs and `meta.json` are extracted, flattened, with caps on the file count and on the bytes actually written (`--max-unzip-mb`, default 2048; a bomb with lying headers is stopped). `.blend` jobs run with `--disable-autoexec` unless the job opts in (`--no-autoexec-option` removes the option). Only a fixed list of assets, a strict frame-name pattern and a fixed list of artifacts are ever served, under a Content-Security-Policy without inline scripts or styles, and the page puts server text on screen with `textContent` only. The jobs folder (`%TEMP%\luminart_ui_jobs`, or `--jobs-dir`) must not lie in `dataset/`, `checkpoints/`, `runs/`, the repository, the demo output or a `work_passes` folder, and only folders the server itself marked are ever deleted. The checks are described by `tests/test_ui.py`; there is no authentication beyond this, so use it on a machine and a network you trust.

| `runtime/web_ui.py` option | Default | Meaning |
|---|---|---|
| `--host`, `--port` | `127.0.0.1`, `8765` | where to listen (`--port 0` picks a free port) |
| `--open` | off | open the page in the default browser |
| `--demo-dir` | `$LUMINART_DEMO_DIR`, else `~/Downloads/luminart_demo_10s/outputs_512_v301` | the finished output folder behind the instant demo |
| `--jobs-dir` | `%TEMP%\luminart_ui_jobs` | where uploads and results live (refused inside the protected folders) |
| `--max-upload-mb`, `--max-unzip-mb`, `--max-queue` | `500`, `2048`, `4` | upload size, unpacked EXR-zip size, jobs queued or running at once |
| `--job-ttl-hours`, `--job-timeout-min` | `24`, `120` | finished jobs are deleted after this long (0 keeps them); minutes each phase of a job may take |
| `--blender`, `--no-autoexec-option`, `--no-probe`, `-v` | | Blender executable; refuse jobs that run the scene's Python; skip the GPU / Blender probe; log requests |

The same behaviour is a small REST API (JSON; errors are `{"error": text, "code": slug}`), so the page is only one client of it, and a hosted version could keep the contract and replace the child process by a remote GPU function:

| Endpoint | What it does |
|---|---|
| `GET /api/health` | presets and VRAM, GPU and execution providers, `ffmpeg`, Blender, demo, limits, the active job and the queue length |
| `GET /api/demo` | the demo output as a finished job with the id `demo` |
| `GET /api/jobs`, `POST /api/jobs` | list jobs; upload (multipart: a `settings` JSON field, then `file`) -> `202 {job_id, job}` |
| `GET /api/jobs/{id}[?since=N]` | status, progress, report, frames and artifacts (plus the events after `N`, for polling) |
| `GET /api/jobs/{id}/events` | Server-Sent Events: `snapshot`, `state`, `progress`, `log`, `end` (`Last-Event-ID` replays) |
| `POST /api/jobs/{id}/cancel`, `DELETE /api/jobs/{id}` | kill the tree and remove the folder; remove a finished job |
| `GET /api/jobs/{id}/frames/{kind}/{name}` | `noisy`, `denoised` or `compare` PNGs, e.g. `denoised_0240.png` |
| `GET /api/jobs/{id}/download/{artifact}` | `exrs` and `pngs` (streamed zips), `video`, `report`, `passes` |

**What it does not do.** It denoises what the two tools accept, no more: Cycles scenes (`.blend`) and multi-layer EXR sequences, not raw MP4 / PNG video, at the three static sizes, for a model trained on 200 indoor Linear Rec.709 rooms (see [Supported inputs and limitations](#supported-inputs-and-limitations)). Its viewer shows the model's artifacts as they are: soft curved mirror reflections, thin 1-SPP wires, blotchy walls, a lag of about 2-3 frames after lighting changes, dark objects lifted when they are out of distribution, and, on the 240-frame test shot, the dark cap, green fringe and dotted seam of the chrome sphere that the [stability guard](#stability-guard-v301) section traces to the model rather than to the guard. The page says so in its own "Honest limits" panel. It is a single-user local tool: one job runs at a time, and it was not built to be exposed to a network.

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
runtime/                 ONNX Runtime engine (history, IOBinding, telemetry), the ModernGL + ImGui viewer, denoise_seq.py (EXR sequence denoiser),
                         and web_ui.py + web_static/ (the local web UI: a standard-library server and one static page)
scripts/                 render_and_denoise.py (.blend -> denoised frames) and its Blender-side worker blender_export_passes.py
tests/                   282 tests (phases 2-6 and the web UI), the unseen-scene builder for the Blender tests, and the mutation harness
docs/                    images used by this README (the viewer, an unseen scene and the web UI)
```

## Limitations and future work

**Limitations**

- **Narrow domain.** Training and validation use one procedural generator (200 indoor rooms, diffuse and glossy materials, Cycles passes as inputs). The validation scenes are unseen, but they come from the same generator; nothing here shows generalisation to other scene families, other renderers, or real footage. The 512-SPP references are not noise-free either, which caps the attainable PSNR.
- **A denoiser, not an upscaler.** Input and output have the same resolution. The exported graphs are static: 512x512, 1280x720 and 1920x1080.
- **Latency targets missed** (see [Runtime performance](#runtime-performance)); the viewer needs an NVIDIA GPU with the CUDA 12 stack and moves only the final 8-bit frame to OpenGL (no CUDA-OpenGL interop).
- **Visible artifacts.** Mild low-frequency mottling on flat walls; faint vertical banding inside the window rectangle in later frames (cause not investigated); and a smear on curved mirror reflections: `seq_0019` frame 7 reaches 24.00 dB against 26.99 dB averaged over all scenes at frame 7, most likely because motion vectors follow the pillar's surface, not the reflected virtual images (not tested).
- **One training run per stage.** No seed-to-seed variance was measured.

**Future work (v3)**

- Fuse the remaining pre- and post-processing outside the graph (demodulation, warp, mask, packing, remodulation) into custom CUDA / Triton kernels; it is now about 3 ms of the engine's 11.1 ms, mostly kernel-launch overhead.
- Try the TensorRT execution provider.
- A lighter U-Net with fewer full-resolution channels, which account for 52% of the multiply-accumulates.
- Virtual-image motion vectors for mirror reflections.
- Motion vectors for the world background from the camera rotation, so the sky could use its history again instead of being reset (see Use Your Own Blender Scene / EXRs), and an optional automatic history reset every few frames for long shots, where the PSNR benefit of the history fades after about 8 frames.
- Remove the cause of the instability instead of bounding it: train with longer unrolls (or a leak of the history towards the 1-SPP input) so that a locked-off shot of any length stays at the right level, then drop the guard's floor. The same changes, plus persistent HDR highlights in the training data and a non-negative output, are what the dark cap and green fringe around a chrome highlight point to (see [Stability guard](#stability-guard-v301)).
- Evaluate on an independently generated scene family and with several training seeds.

## License

MIT License — Copyright (c) 2026 BaliyanDhananjay. See [LICENSE](LICENSE).
