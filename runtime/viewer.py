"""LuminaRT Phase 5 viewer: ModernGL + Dear ImGui desktop app on top of runtime/denoiser_engine.py.

    RT\\Scripts\\python.exe runtime\\viewer.py                       # validation sequences of dataset\\val, seq_0019 (the mirror pillar) first, playing
    RT\\Scripts\\python.exe runtime\\viewer.py --sequence seq_0007 --fps 6 --paused
    RT\\Scripts\\python.exe runtime\\viewer.py --onnx checkpoints\\luminart_720p_fp16.onnx    # cost of the 720p graph (frame mirror-tiled up)
    RT\\Scripts\\python.exe runtime\\viewer.py --selftest [--screenshot out.png]              # hidden window, scripted run, exit code 0 = ok

Design
  * No CUDA-OpenGL interop (unreliable on hybrid Optimus laptops): all pixel work runs in PyTorch on the GPU (display transform, wipe,
    heat map, G-buffer views), and only the finished 8-bit RGBA frame (1 MB at 512x512) is copied to a ModernGL texture that ImGui shows.
  * The display transform is train.py's own (exposure of the 512-SPP reference -> ACES filmic -> sRGB), so the viewer's images and its live
    PSNR / SSIM are the numbers of the training-time validation.
  * Only the ACTIVE sequence is decoded and cached (~15 MB of pinned memory per frame, loaded by a background thread); other sequences
    stay on disk. Each frame is uploaded once: the renderer reuses the engine's device-side inputs and adds only the 512-SPP reference.
  * Recurrent history: sequential playback feeds each frame the previous output. Frame 0, a seek, a sequence switch and the Temporal toggle
    call engine.reset_history(); after a seek the earlier frames are replayed silently from a clean state, so every frame always shows
    exactly what sequential playback would have produced.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch  # before onnxruntime (denoiser_engine imports it lazily)

RUNTIME = Path(__file__).resolve().parent
sys.path.insert(0, str(RUNTIME))
from denoiser_engine import DEFAULT_ONNX, DenoiserEngine, Sequence, list_sequences  # noqa: E402
from train import ERR_MAX, display, exposure_from_reference, inferno, psnr, srgb_oetf, ssim  # noqa: E402  (src/ is on sys.path via the engine)

VIEW_MODES = ("Split Compare", "Denoised", "1-SPP Noisy", "512-SPP Reference", "Abs Error Heatmap",
              "Albedo", "View Normals", "Depth", "Disocclusion Mask", "Motion Vectors")
SPLIT_SOURCES = ("1-SPP Noisy", "LuminaRT Denoised", "512-SPP Reference", "Abs Error Heatmap")
IMAGE_VIEW = {"Denoised": "LuminaRT Denoised"}  # view-mode name -> source name when they differ


# --------------------------------------------------------------------------- #
# pixels (PyTorch, no GL / ImGui): unit-testable
# --------------------------------------------------------------------------- #
def hsv_to_rgb(h, s, v):
    """Vectorised HSV -> RGB, all [H, W] in [0, 1] -> [3, H, W]."""
    i = torch.floor(h * 6.0)
    f = h * 6.0 - i
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    i = i.long() % 6
    pick = lambda *c: torch.stack([torch.where(i == k, c[k], torch.zeros_like(v)) for k in range(6)]).sum(0)
    return torch.stack([pick(v, q, p, p, t, v), pick(t, v, v, q, p, p), pick(p, p, t, v, v, q)])


def flow_to_rgb(flow, max_px=8.0):
    """Motion vectors [2, H, W] (pixels) -> colour wheel: hue = direction, brightness = length (black = static)."""
    ang = torch.atan2(flow[1], flow[0])
    return hsv_to_rgb((ang / (2 * np.pi)) % 1.0, torch.ones_like(ang), (flow.norm(dim=0) / max_px).clamp(0, 1))


def normal_vis(normal):
    rgb = (normal * 0.5 + 0.5).clamp(0, 1)
    sky = (normal.norm(dim=0, keepdim=True) < 0.5).expand_as(rgb)  # zeros on sky
    return torch.where(sky, torch.full_like(rgb, 0.08), rgb)


def depth_vis(depth):
    return inferno(depth[0]).permute(2, 0, 1)  # normalised depth, sky = 1 (brightest)


def error_heatmap(denoised_display, reference_display):
    return inferno((denoised_display - reference_display).abs().mean(0) / ERR_MAX).permute(2, 0, 1)


def wipe(left, right, pos):
    """Left | right split at the fraction `pos` of the width, with a 2 px white divider."""
    w = left.shape[-1]
    x = int(round(min(max(pos, 0.0), 1.0) * w))
    img = torch.cat([left[..., :x], right[..., x:]], dim=-1).clone()
    img[..., max(x - 1, 0):min(x + 1, w)] = 1.0
    return img


def to_rgba8(img):
    """[3, H, W] float in [0, 1] -> uint8 numpy [H, W, 4] (one device sync)."""
    u8 = (img.clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8)
    return torch.cat([u8, torch.full_like(u8[:1], 255)], dim=0).permute(1, 2, 0).contiguous().cpu().numpy()


class Renderer:
    """(denoiser result, 512-SPP reference) -> every displayable image, the composite for the chosen view, and the live PSNR / SSIM.
    The frame's inputs come from result.inputs (already on the device); `ref` is the [3, H, W] reference on the device, or None."""

    def __init__(self, device):
        self.device = torch.device(device)

    @torch.no_grad()
    def prepare(self, result, ref=None, ev=0.0):
        """{name: float [3, H, W] in [0, 1]}; display exposure = that of the 512-SPP reference (the denoiser output if there is none) * 2**ev."""
        fr = result.inputs
        den = result.linear[None]
        ref = ref[None] if ref is not None else None
        exposure = exposure_from_reference(ref if ref is not None else den) * (2.0 ** ev)
        out = {"1-SPP Noisy": display(fr.noisy[None], exposure)[0], "LuminaRT Denoised": display(den, exposure)[0]}
        grey = torch.full_like(out["1-SPP Noisy"], 0.12)  # placeholder where there is no reference (train sequences)
        out["512-SPP Reference"] = display(ref, exposure)[0] if ref is not None else grey
        out["Abs Error Heatmap"] = error_heatmap(out["LuminaRT Denoised"], out["512-SPP Reference"]) if ref is not None else grey
        out["Albedo"] = srgb_oetf(fr.albedo.clamp(0, 1))
        out["View Normals"] = normal_vis(fr.normal)
        out["Depth"] = depth_vis(fr.depth)
        out["Disocclusion Mask"] = result.mask.expand(3, -1, -1)
        out["Motion Vectors"] = flow_to_rgb(fr.flow)
        return out

    @torch.no_grad()
    def metrics(self, result, ref=None):
        """{'noisy': (psnr, ssim), 'denoised': (psnr, ssim)} against the 512-SPP reference, training-time display transform; None without one."""
        if ref is None:
            return None
        ref = ref[None]
        exposure = exposure_from_reference(ref)
        ref_d = display(ref, exposure)
        score = lambda lin: (float(psnr(display(lin, exposure), ref_d)[0]), float(ssim(display(lin, exposure), ref_d)[0]))
        return {"noisy": score(result.inputs.noisy[None]), "denoised": score(result.linear[None])}

    def compose(self, sources, mode, left, right, pos):
        """Float [3, H, W] of the chosen view mode ('Split Compare' wipes `left` | `right` at `pos`)."""
        if mode == "Split Compare":
            return wipe(sources[left], sources[right], pos)
        return sources[IMAGE_VIEW.get(mode, mode)]


# --------------------------------------------------------------------------- #
# application
# --------------------------------------------------------------------------- #
class ViewerApp:
    def __init__(self, args):
        self.args = args
        self.engine = DenoiserEngine(args.onnx, monitor_vram=not args.no_vram_monitor)
        self.renderer = Renderer(self.engine.device)
        self.sequences = list_sequences(args.dataset_dir, args.split)
        if not self.sequences:
            raise SystemExit(f"no sequences under dataset/{args.split}: generate the dataset first (data_gen/)")
        names = [p.name for p in self.sequences]
        start = names.index(args.sequence) if args.sequence in names else (names.index("seq_0019") if "seq_0019" in names else 0)
        self.playing, self.loop, self.fps = not args.paused, True, float(args.fps)
        self.view_mode, self.left_src, self.right_src, self.wipe_pos = 0, 0, 1, 0.5
        self.temporal, self.ev = True, 0.0
        self.seq, self.seq_idx, self.t = None, -1, 0
        self.frame = self.result = self.ref = self.metrics = self.sources = self.rgba = None
        self.dirty, self.tex_dirty, self.last_done = True, False, None  # last_done = (sequence name, frame index, temporal) of the engine's history
        self.last_tick = time.perf_counter()
        self.ctx = self.tex = None
        self.counters = {"denoised": 0, "composed": 0, "uploaded": 0, "ui_frames": 0}
        self.status = ""
        self.selftest_errors, self.shown, self.phase, self.phase_frame = [], set(), 0, 0
        self.select_sequence(start)

    # ---- sequence / playback state --------------------------------------------------------------------------------
    def select_sequence(self, i):
        if i == self.seq_idx:
            return
        self.seq_idx = i
        self.seq = Sequence(self.sequences[i], with_ref=True, with_b=False).start_background()  # the previous sequence's cache is dropped
        self.engine.reset_history()
        self.t, self.dirty, self.last_done = 0, True, None

    def goto(self, t):
        t = max(0, min(self.seq.n - 1, int(t)))
        if t != self.t:
            self.t, self.dirty = t, True

    def toggle_temporal(self, on):
        if on != self.temporal:
            self.temporal, self.dirty = on, True

    def advance(self):
        nxt = self.t + 1
        if nxt >= self.seq.n:
            if not self.loop:
                self.playing = False
                return
            nxt = 0
        self.goto(nxt)

    def update(self, now):
        if self.seq.error:
            self.status = f"load failed: {self.seq.error}"
            self.playing = False
            return
        if self.playing and not self.dirty and self.seq.ready(self.t) and now - self.last_tick >= 1.0 / max(self.fps, 0.1):
            self.advance()
            self.last_tick = now
        if self.dirty:
            if all(self.seq.ready(k) for k in range(self.t + 1)):
                self.run_frame()
            else:
                self.status = f"loading {self.seq.name}: {self.seq.loaded()}/{self.seq.n} frames"
        if self.sources is not None:
            need = self.rgba is None or self.tex_dirty
            if need:
                self.recompose()

    def run_frame(self):
        """Denoise frame t with the right history: continue the chain if the previous frame was the last one denoised, else reset + replay."""
        eng, t, name = self.engine, self.t, self.seq.name
        eng.set_temporal(self.temporal)
        if self.last_done != (name, t - 1, self.temporal):
            eng.reset_history()  # frame 0, seek, sequence switch, temporal toggle
            if self.temporal:
                for k in range(t):  # silent replay from a clean state: what sequential playback would have fed this frame
                    eng.denoise(self.seq.frame(k))
        frame = self.seq.frame(t)
        result = eng.denoise(frame)
        self.frame, self.result, self.last_done = frame, result, (name, t, self.temporal)
        self.ref = None if frame.ref is None else frame.ref.to(eng.device, non_blocking=True)  # the one extra upload per shown frame
        self.metrics = self.renderer.metrics(result, self.ref)
        self.sources = self.renderer.prepare(result, self.ref, self.ev)
        self.counters["denoised"] += 1
        self.dirty, self.tex_dirty, self.status = False, True, ""
        self.shown.add((name, t))

    def recompose(self):
        if self.frame is None:
            return
        self.sources = self.sources if self.sources is not None else self.renderer.prepare(self.result, self.ref, self.ev)
        img = self.renderer.compose(self.sources, VIEW_MODES[self.view_mode], SPLIT_SOURCES[self.left_src], SPLIT_SOURCES[self.right_src], self.wipe_pos)
        self.rgba = to_rgba8(img)
        self.tex_dirty = True
        self.counters["composed"] += 1

    def refresh_exposure(self):
        if self.frame is not None:
            self.sources = self.renderer.prepare(self.result, self.ref, self.ev)
            self.recompose()

    # ---- OpenGL ---------------------------------------------------------------------------------------------------
    def on_init(self):
        import moderngl
        self.ctx = moderngl.create_context()  # the context hello_imgui has just made current
        self.moderngl = moderngl
        self.gl_renderer = self.ctx.info.get("GL_RENDERER", "?")  # on a hybrid laptop the UI may be drawn by another GPU than CUDA uses

    def upload(self):
        h, w = self.rgba.shape[:2]
        if self.tex is None or self.tex.size != (w, h):
            self.tex = self.ctx.texture((w, h), 4, dtype="f1")
            self.tex.filter = (self.moderngl.LINEAR, self.moderngl.LINEAR)
        self.tex.write(self.rgba.tobytes())
        self.tex_dirty = False
        self.counters["uploaded"] += 1

    # ---- ImGui ----------------------------------------------------------------------------------------------------
    def gui(self):
        from imgui_bundle import hello_imgui, imgui
        self.counters["ui_frames"] += 1
        self.handle_keys(imgui)
        self.update(time.perf_counter())
        if self.rgba is not None and self.tex_dirty:
            self.upload()
        self.draw(imgui)
        if self.args.selftest:
            self.selftest_step(hello_imgui)

    def handle_keys(self, imgui):
        if imgui.get_io().want_text_input:
            return
        if imgui.is_key_pressed(imgui.Key.space):
            self.playing = not self.playing
        if imgui.is_key_pressed(imgui.Key.left_arrow):
            self.playing = False
            self.goto(self.t - 1)
        if imgui.is_key_pressed(imgui.Key.right_arrow):
            self.playing = False
            self.goto(self.t + 1)

    def draw(self, imgui):
        ImVec2 = imgui.ImVec2
        panel = imgui.calc_text_size("0" * 46).x + 28  # wide enough for the longest telemetry line, whatever the DPI scaling
        if imgui.begin_child("controls", ImVec2(panel, 0), imgui.ChildFlags_.borders):
            self.draw_controls(imgui)
        imgui.end_child()
        imgui.same_line()
        if imgui.begin_child("view", ImVec2(0, 0)):
            self.draw_image(imgui)
        imgui.end_child()

    def draw_controls(self, imgui):
        e = self.engine
        imgui.separator_text("Sequence")
        imgui.set_next_item_width(-1)
        if imgui.begin_combo("##seq", f"{self.seq.name}   ({self.args.split})"):
            for i, p in enumerate(self.sequences):
                if imgui.selectable(p.name, i == self.seq_idx)[0]:
                    self.select_sequence(i)
            imgui.end_combo()
        imgui.separator_text("Playback")
        if imgui.button("|<"):
            self.playing = False
            self.goto(0)
        imgui.same_line()
        if imgui.button("Step <"):
            self.playing = False
            self.goto(self.t - 1)
        imgui.same_line()
        if imgui.button("Pause" if self.playing else "Play"):
            self.playing = not self.playing
        imgui.same_line()
        if imgui.button("Step >"):
            self.playing = False
            self.goto(self.t + 1)
        imgui.same_line()
        self.loop = imgui.checkbox("Loop", self.loop)[1]
        imgui.set_next_item_width(-1)
        changed, t = imgui.slider_int("##frame", self.t, 0, max(self.seq.n - 1, 0), f"frame %d / {self.seq.n - 1}")
        if changed:
            self.playing = False
            self.goto(t)
        imgui.set_next_item_width(-1)
        self.fps = imgui.slider_float("##fps", self.fps, 1.0, 30.0, "playback %.1f FPS")[1]
        imgui.separator_text("Temporal history")
        changed, on = imgui.checkbox("Full temporal (off = Spatial-Only)", self.temporal)
        if changed:
            self.toggle_temporal(on)
        imgui.text_disabled("History resets: frame 0 / seek / switch.")
        imgui.separator_text("View")
        imgui.set_next_item_width(-1)
        if imgui.begin_combo("##mode", VIEW_MODES[self.view_mode]):
            for i, name in enumerate(VIEW_MODES):
                if imgui.selectable(name, i == self.view_mode)[0]:
                    self.view_mode, self.tex_dirty = i, True
            imgui.end_combo()
        if VIEW_MODES[self.view_mode] == "Split Compare":
            for label, attr in (("left ", "left_src"), ("right", "right_src")):
                imgui.set_next_item_width(-60)
                if imgui.begin_combo(f"{label}##{attr}", SPLIT_SOURCES[getattr(self, attr)]):
                    for i, name in enumerate(SPLIT_SOURCES):
                        if imgui.selectable(name, i == getattr(self, attr))[0]:
                            setattr(self, attr, i)
                            self.tex_dirty = True
                    imgui.end_combo()
            imgui.set_next_item_width(-1)
            changed, pos = imgui.slider_float("##wipe", self.wipe_pos, 0.0, 1.0, "wipe %.2f  (or drag on the image)")
            if changed:
                self.wipe_pos, self.tex_dirty = pos, True
        imgui.set_next_item_width(-1)
        changed, ev = imgui.slider_float("##ev", self.ev, -3.0, 3.0, "exposure %+.1f EV")
        if changed:
            self.ev = ev
            self.refresh_exposure()
        imgui.separator_text("Telemetry")
        self.draw_telemetry(imgui)
        imgui.separator()
        imgui.text_disabled("Space play/pause   Left/Right step")
        if self.status:
            imgui.text_colored(imgui.ImVec4(1.0, 0.8, 0.3, 1.0), self.status)

    def draw_telemetry(self, imgui):
        e, r = self.engine, self.result
        h, w = (self.rgba.shape[:2] if self.rgba is not None else (0, 0))
        imgui.text(f"Resolution   {w}x{h}   (graph {e.w}x{e.h})")
        imgui.text(f"Provider     {e.providers[0]}  {e.precision}")
        imgui.text_disabled(f"OpenGL (UI)  {getattr(self, 'gl_renderer', '?')[:30]}")
        if r is not None:
            tm = r.timings
            hist = "history used" if r.history_used else f"no history ({r.history_reset})"
            imgui.text(f"Denoiser     {tm['denoise']:6.2f} ms   (ORT kernels)")
            imgui.text(f"Frame total  {tm['total']:6.2f} ms   = {1000.0 / tm['total']:5.1f} FPS")
            imgui.text_disabled(f"  upload {tm['upload']:.1f} | demod {tm['demod']:.1f} | warp+mask {tm['warp_mask']:.1f}")
            imgui.text_disabled(f"  pack {tm['pack']:.1f} | guard {tm['guard']:.1f} | remod {tm['remod']:.1f}   (ms)")
            imgui.text(f"Frame {r.frame_index}  {hist}")
        imgui.text(f"UI loop      {imgui.get_io().framerate:6.1f} FPS")
        v = e.vram_snapshot()
        imgui.text(f"VRAM         {v['process_gb']:.2f} GB (peak {v['peak_process_gb']:.2f})")
        imgui.text(f"Device       {v['device_used_gb']:.1f} / {v['device_total_gb']:.1f} GB in use")
        if self.metrics is None:
            imgui.text_disabled("PSNR / SSIM   n/a (no 512-SPP reference)")
        else:
            (pn, sn), (pd, sd) = self.metrics["noisy"], self.metrics["denoised"]
            imgui.text(f"vs 512-SPP   noisy    {pn:5.2f} dB / {sn:.3f}")
            imgui.text(f"             denoised {pd:5.2f} dB / {sd:.3f}")

    def draw_image(self, imgui):
        ImVec2 = imgui.ImVec2
        if self.tex is None:
            imgui.text(self.status or "loading ...")
            return
        avail = imgui.get_content_region_avail()
        h, w = self.rgba.shape[:2]
        scale = max(min(avail.x / w, avail.y / h), 0.05)
        size = ImVec2(w * scale, h * scale)
        imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + max((avail.x - size.x) * 0.5, 0.0))
        imgui.image(imgui.ImTextureRef(int(self.tex.glo)), size)
        lo = imgui.get_item_rect_min()
        draw = imgui.get_window_draw_list()
        white = imgui.get_color_u32(imgui.ImVec4(1, 1, 1, 1))
        label = lambda x, y, s: (draw.add_text(ImVec2(x + 1, y + 1), imgui.get_color_u32(imgui.ImVec4(0, 0, 0, 1)), s), draw.add_text(ImVec2(x, y), white, s))
        if VIEW_MODES[self.view_mode] == "Split Compare":
            label(lo.x + 8, lo.y + 6, SPLIT_SOURCES[self.left_src])
            right = SPLIT_SOURCES[self.right_src]
            label(lo.x + size.x - 8 - imgui.calc_text_size(right).x, lo.y + 6, right)
            if imgui.is_item_hovered() and imgui.is_mouse_down(0):
                self.wipe_pos, self.tex_dirty = min(max((imgui.get_mouse_pos().x - lo.x) / size.x, 0.0), 1.0), True
        else:
            label(lo.x + 8, lo.y + 6, VIEW_MODES[self.view_mode])
        if self.result is not None:
            label(lo.x + 8, lo.y + size.y - 22, f"{self.seq.name}   frame {self.result.frame_index}/{self.seq.n - 1}   "
                  f"{'Full temporal' if self.temporal else 'Spatial-Only'}")

    # ---- scripted self-test (hidden window) -----------------------------------------------------------------------
    def expect(self, ok, what):
        if not ok:
            self.selftest_errors.append(what)

    def selftest_step(self, hello_imgui):
        """Drives the real UI code path: play through a sequence, cycle every view, toggle temporal, seek, switch sequence."""
        self.phase_frame += 1
        done = lambda: setattr(self.params, "app_shall_exit", True)
        if self.phase_frame > 6000:
            self.expect(False, f"timeout in phase {self.phase}")
            done()
            return
        loaded = self.seq.loaded() == self.seq.n
        if self.phase == 0:  # play the first sequence once, frame by frame
            self.fps = 30.0
            self.expect(self.engine.providers[0] == "CUDAExecutionProvider", "CUDA EP not active")
            if loaded and {(self.seq.name, k) for k in range(self.seq.n)} <= self.shown:
                self.next_phase(1)
        elif self.phase == 1:  # every view mode composes a valid RGBA frame
            if self.phase_frame % 3 == 0:
                i = self.phase_frame // 3 - 1
                if i < len(VIEW_MODES):
                    self.view_mode, self.tex_dirty = i, True
                if i >= 1 and i - 1 < len(VIEW_MODES):
                    self.expect(self.rgba is not None and self.rgba.shape[-1] == 4 and self.rgba.dtype == np.uint8, f"bad frame in {VIEW_MODES[i - 1]}")
                if i >= len(VIEW_MODES):
                    self.view_mode = 0
                    self.next_phase(2)
        elif self.phase == 2:  # Spatial-Only, then Full again, then a seek to frame 5
            self.playing = False
            if self.phase_frame == 2:
                self.toggle_temporal(False)
                self.goto(3)
            elif self.phase_frame == 6:
                self.expect(self.result is not None and not self.result.history_used and self.result.history_reset == "spatial-only", "spatial-only frame used history")
                self.toggle_temporal(True)
                self.goto(5)
            elif self.phase_frame == 12:
                self.expect(self.result is not None and self.result.frame_index == 5 and self.result.history_used and self.result.history_reset is None,
                            "seek to frame 5 did not replay a clean history")
                self.goto(0)
            elif self.phase_frame == 16:
                self.expect(self.result is not None and self.result.frame_index == 0 and not self.result.history_used and self.result.history_reset == "start",
                            "frame 0 did not start from a clean history")
                self.next_phase(3)
        elif self.phase == 3:  # switch the sequence: history must restart
            if self.phase_frame == 2:
                self.playing = False
                self.select_sequence((self.seq_idx + 1) % len(self.sequences))
            elif (self.phase_frame > 4 and self.seq.ready(0) and self.result is not None and self.result.frame_index == 0
                  and self.last_done is not None and self.last_done[0] == self.seq.name):  # frame 0 can finish loading after this UI frame's update()
                self.expect(not self.result.history_used and self.result.history_reset == "start", "sequence switch kept the old history")
                self.next_phase(4)
        elif self.phase == 4:  # settle on the showcase layout for the screenshot
            if self.phase_frame == 2:
                self.select_sequence(next((i for i, p in enumerate(self.sequences) if p.name == self.args.sequence), self.seq_idx))
                self.wipe_pos, self.view_mode, self.tex_dirty = 0.5, 0, True
            elif self.phase_frame > 8 and self.seq.loaded() == self.seq.n:
                self.goto(self.seq.n - 1)
                self.next_phase(5)
        elif self.phase == 5 and self.phase_frame > 10 and self.last_done is not None and self.last_done[1] == self.seq.n - 1:
            self.expect(self.counters["denoised"] >= self.seq.n, "too few denoise calls")
            done()

    def next_phase(self, p):
        self.phase, self.phase_frame = p, 0


def main():
    ap = argparse.ArgumentParser(description="LuminaRT split-screen viewer (ModernGL + Dear ImGui) on the ONNX Runtime FP16 engine.")
    ap.add_argument("--onnx", default=None, help=f"graph (default {DEFAULT_ONNX.relative_to(DEFAULT_ONNX.parent.parent)}); a 720p graph tiles the 512 frame up")
    ap.add_argument("--dataset-dir", default=None)
    ap.add_argument("--split", default="val", choices=("val", "train"), help="train sequences have no 512-SPP reference")
    ap.add_argument("--sequence", default="seq_0019", help="sequence to open first (default: the mirror-pillar scene seq_0019 when present)")
    ap.add_argument("--fps", type=float, default=5.0, help="playback speed (sequences are 8 frames long)")
    ap.add_argument("--paused", action="store_true", help="start paused on frame 0 (default: play, looping)")
    ap.add_argument("--no-vram-monitor", action="store_true")
    ap.add_argument("--selftest", action="store_true", help="hidden window, scripted run through every feature, exit code 0 = ok")
    ap.add_argument("--screenshot", default=None, metavar="PNG", help="with --selftest: save the final window contents")
    args = ap.parse_args()

    from imgui_bundle import hello_imgui
    app = ViewerApp(args)
    params = hello_imgui.RunnerParams()
    params.app_window_params.window_title = "LuminaRT - self-supervised neural ray-tracing denoiser"
    params.app_window_params.window_geometry.size = (1500, 960)
    params.app_window_params.hidden = args.selftest
    params.fps_idling.enable_idling = False  # the playback timer needs a steady UI loop
    params.ini_disable = True                # fixed layout: no HelloImGui .ini file in the working directory
    params.callbacks.post_init = app.on_init
    params.callbacks.show_gui = app.gui
    app.params = params
    t0 = time.perf_counter()
    hello_imgui.run(params)
    app.engine.vram.stop()
    if not args.selftest:
        return 0
    if args.screenshot:
        from PIL import Image
        try:
            shot = np.asarray(hello_imgui.final_app_window_screenshot())
            Image.fromarray(shot[..., :3] if shot.ndim == 3 else shot).save(args.screenshot)
            print(f"window screenshot saved: {args.screenshot}  {shot.shape}")
        except Exception as exc:  # noqa: BLE001
            print(f"window screenshot unavailable ({type(exc).__name__}: {exc}); saving the composed frame instead")
            Image.fromarray(app.rgba[..., :3]).save(args.screenshot)
    c = app.counters
    print(f"selftest: {c['ui_frames']} UI frames in {time.perf_counter() - t0:.1f} s | frames denoised {c['denoised']}, composed {c['composed']}, "
          f"uploaded to the GL texture {c['uploaded']} | provider {app.engine.providers[0]} | OpenGL renderer {getattr(app, 'gl_renderer', '?')}")
    if app.selftest_errors:
        print("selftest FAILED:", *app.selftest_errors, sep="\n  - ")
        return 1
    print("selftest OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
