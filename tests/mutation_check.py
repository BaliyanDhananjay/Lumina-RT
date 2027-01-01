"""Mutation check: inject known bugs one at a time and confirm that the test written for each of them catches it.

Usage (project root):  RT\\Scripts\\python.exe tests\\mutation_check.py [--only M3,M8]

src/, runtime/, scripts/, tests/, configs/, data_gen/ and checkpoints/ are copied to a temporary directory and the copy's config points
at the real dataset/ (read only, nothing is linked), so neither the working tree nor the real checkpoints can be touched.
Every mutation is a one-line change that a real mistake could produce, and names the test that must catch it. The harness
first checks that every mutation's anchor text occurs exactly once, then runs each target test on the unmutated copy (it
must pass, not be skipped), then applies one mutation at a time. A mutation counts as CAUGHT only when exactly its target
test fails; a timeout, a crash without a test result, a skip or a setUpClass error is reported as a PROBLEM, never as a
catch. Exit code 0 = every mutation caught.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COPIED = ("src", "runtime", "scripts", "tests", "configs", "data_gen", "checkpoints")
TIMEOUT = 900  # seconds per test run

# (id, file, old text, new text, what the bug is, test file, test that must catch it)
MUTATIONS = [
    ("M1", "src/warping.py", "-vector[..., 1, :, :]", "vector[..., 1, :, :]",
     "Blender motion vector: image-frame y sign not flipped (y-up vs y-down)",
     "tests/test_phase2.py", "TestAugmentation.test_augmented_warp_still_matches_the_augmented_frame"),
    ("M2", "src/dataset.py", "CAM_TO_IMAGE = np.diag([1.0, -1.0, 1.0])", "CAM_TO_IMAGE = np.diag([1.0, 1.0, 1.0])",
     "view-space normals keep Blender's +Y up instead of the image frame",
     "tests/test_phase2.py", "TestAugmentation.test_normal_rules_agree_with_the_geometry_for_every_flip_and_rotation"),
    ("M3", "src/losses.py", "radiance_l1(pred_a, noisy_b) + radiance_l1(pred_b, noisy_a)", "radiance_l1(pred_a, noisy_a) + radiance_l1(pred_b, noisy_b)",
     "Noise2Noise L1 target = the SAME seed's noisy frame (independence lost)",
     "tests/test_phase3.py", "TestNoise2NoisePairing.test_loss_pairs_each_prediction_with_the_other_seed"),
    ("M4", "src/warping.py", "torch.exp(-alpha * (diff - shift).abs() / (depth + eps))", "torch.exp(-alpha * diff.abs() / (depth + eps))",
     "disocclusion mask without the camera-translation depth shift",
     "tests/test_phase2.py", "TestWarping.test_mask_is_high_on_static_geometry_and_low_on_a_disocclusion"),
    ("M5", "src/train.py", "hist = hist.detach()  # truncated BPTT", "hist = hist  # truncated BPTT",
     "recurrent history not detached at the TBPTT chunk boundary",
     "tests/test_phase3.py", "TestUnroll.test_chunked_backward_equals_one_graph_with_the_same_truncation"),
    ("M6", "src/export_onnx.py", 'self.mode = "reflect" if self.pad_h < h and self.pad_w < w else "replicate"', 'self.mode = "replicate"',
     "ONNX export pads 1080p with replicate instead of the model's reflect pad",
     "tests/test_phase4.py", "TestExport.test_ort_cuda_matches_pytorch_in_fp32_and_fp16"),
    ("M7", "runtime/denoiser_engine.py", "torch.cat([noisy, history, mask,", "torch.cat([history, noisy, mask,",
     "engine feeds the network history and noisy channels swapped",
     "tests/test_phase5.py", "TestEngine.test_network_input_matches_the_training_pipeline"),
    ("M8", "src/losses.py", "relative_l2(lin(pred_a), lin(noisy_b).clamp(max=clamp), eps)", "relative_l2(lin(pred_a), lin(noisy_a).clamp(max=clamp), eps)",
     "relative-L2 (the shipped recipe's main term) scores run A against its own seed",
     "tests/test_phase3.py", "TestNoise2NoisePairing.test_the_shipped_recipe_pairs_relative_l2_across_the_seeds_and_temporal_within_each_run"),
    ("M9", "src/train.py", "    scaler.unscale_(optimizer)\n    gnorm = clip_grad_norm_(", "    gnorm = clip_grad_norm_(",
     "fp16 gradients clipped while still multiplied by the GradScaler's scale",
     "tests/test_phase3.py", "TestGradientAccumulation.test_optimizer_step_unscales_before_it_clips"),
    ("M10", "src/train.py", ".mean()) * size / (frames - 1)", ".mean()) * size / frames",
     "flicker metric averaged over T instead of the T - 1 frames that have a predecessor",
     "tests/test_phase3.py", "TestValidationMetricValues.test_bias_and_flicker_on_a_known_clip"),
    ("M11", "src/dataset.py", "int(torch.randint(0, 4, ()))", "0",
     "training augmentation never rotates",
     "tests/test_phase2.py", "TestDataset.test_training_items_draw_every_flip_rotation_and_varied_crops"),
    ("M12", "src/train.py", "for p in (last_path, best_path) if p.exists()", "for p in (last_path,) if p.exists()",
     "a fresh run overwrites an existing best_<tag>.pt",
     "tests/test_phase3.py", "TestTrainCommandLine.test_a_fresh_run_never_overwrites_an_existing_best_checkpoint"),
    ("M13", "runtime/denoise_seq.py", "            if reason:\n                engine.reset_history()\n", "            if reason:\n                pass\n",
     "a cut frame does not reset the recurrent history (ghosting across a scene cut)",
     "tests/test_phase6.py", "TestDenoiseSeq.test_a_cut_frame_resets_the_history_exactly_like_a_fresh_start"),
    ("M14", "runtime/denoise_seq.py", '    if (info.width, info.height) != (graph["width"], graph["height"]):', "    if False:",
     "frames that do not match the static graph are not rejected (they would be silently tiled / distorted)",
     "tests/test_phase6.py", "TestInputValidation.test_a_resolution_that_does_not_match_the_graph_is_rejected_loudly"),
    ("M15", "runtime/denoise_seq.py", "    if not allow_protected:", "    if allow_protected:",
     "the guard against writing into dataset/, checkpoints/ and runs/ is inverted",
     "tests/test_phase6.py", "TestInputValidation.test_outputs_in_dataset_checkpoints_or_runs_are_refused_unless_overridden"),
    ("M16", "runtime/denoise_seq.py", "    return sorted({index[c] for c in cut_labels})", "    return sorted({index[c] - 1 for c in cut_labels})",
     "--cut-frames Blender frame numbers map to the file one frame too early",
     "tests/test_phase6.py", "TestInputValidation.test_cut_frame_numbers_map_to_files_and_unknown_cuts_are_errors"),
    ("M17", "scripts/render_and_denoise.py", "    return sorted(set(explicit) | set(auto))", "    return sorted(set(explicit))",
     "camera changes on the timeline no longer start a new history",
     "tests/test_phase6.py", "TestBridgeUnits.test_camera_changes_join_the_explicit_cuts_and_every_number_is_a_blender_frame"),
    ("M18", "scripts/blender_export_passes.py", '    print(f"[export] done: {n} frame(s) in {time.time() - t_start:.1f} s -> {out}", flush=True)',
     '    bpy.ops.wm.save_mainfile()\n    print(f"[export] done: {n} frame(s) in {time.time() - t_start:.1f} s -> {out}", flush=True)',
     "the export saves the user's .blend (with its overridden render settings) back to disk",
     "tests/test_phase6.py", "TestBlenderIntegration.test_unseen_scene_single_frame_still"),
    ("M19", "data_gen/generate_scenes.py", "    return [list(row) for row in r.transposed()]", "    return [list(row) for row in r]",
     "camera rotation stored camera->world instead of world->camera (wrong view-space normals)",
     "tests/test_phase6.py", "TestBlenderIntegration.test_the_bridge_reproduces_the_dataset_passes_and_rotations_of_a_dataset_scene"),
    ("M20", "runtime/denoise_seq.py", "    flow = torch.where(sky[None], frame.flow.new_full((), FLOW_OUT), frame.flow)", "    flow = frame.flow",
     "background pixels keep their zero motion vectors, so a moving camera smears a gradient sky",
     "tests/test_phase6.py", "TestDenoiseSeq.test_background_pixels_never_reproject_their_history_by_default"),
    ("M21", "runtime/denoise_seq.py", "        bad = ~torch.isfinite(t)", "        bad = torch.isnan(t)",
     "input sanitation catches NaN but lets Inf through",
     "tests/test_phase6.py", "TestSanitation.test_non_finite_values_are_replaced_and_counted_and_finite_extremes_are_clamped"),
    ("M22", "runtime/denoise_seq.py", "                if bad_log:\n                    engine.reset_history()\n", "                if bad_log:\n                    pass\n",
     "a non-finite network output stays in the recurrent history and poisons the next frames",
     "tests/test_phase6.py", "TestDenoiseSeq.test_a_non_finite_network_output_is_replaced_and_drops_the_history"),
    ("M23", "runtime/denoise_seq.py", "linear = linear.clamp(min=0.0)", "linear = linear",
     "the linear EXR keeps the negative radiance the remodulation produces in dark regions (down to about -0.3)",
     "tests/test_phase6.py", "TestDenoiseSeq.test_the_linear_exr_is_clamped_to_zero_and_the_raw_negative_radiance_is_reported"),
    ("M24", "runtime/denoise_seq.py", "elif mean_luminance(res.inputs.noisy) > LIT_LUMINANCE:", "elif True:",
     "--exposure auto keys on a black first frame, so every PNG of the shot is about 45x too bright",
     "tests/test_phase6.py", "TestDenoiseSeq.test_a_black_first_frame_does_not_key_the_exposure_and_its_png_follows_with_the_locked_one"),
    ("M25", "runtime/denoise_seq.py", '    return "gap" if labels[t] != labels[t - 1] + 1 else None', "    return None",
     "a gap in the Blender frame numbers (1, 3, 5, 7) does not reset the history: frames that are not neighbours are reprojected onto each other",
     "tests/test_phase6.py", "TestDenoiseSeq.test_gaps_in_the_frame_numbers_reset_the_history_at_every_gap"),
    ("M26", "runtime/denoise_seq.py", "    return any(_same_file(ancestor, parent) for ancestor in (child, *child.parents))", "    return False",
     "the protected-folder guard compares path text only, so an alias (junction, \\\\localhost\\C$ share) of runs/ or dataset/ is accepted",
     "tests/test_phase6.py", "TestInputValidation.test_a_junction_to_a_protected_folder_is_seen_through_by_the_ancestor_walk"),
    ("M27", "runtime/denoiser_engine.py", "        if ceiling is not None:\n            out = torch.minimum(out, ceiling)\n", "        if ceiling is not None:\n            out = out\n",
     "the stability ceiling is computed but never applied: a bright persistent feature grows without bound again (1e4 after ~30 frames, overflow after ~200)",
     "tests/test_phase6.py", "TestStabilityGuard.test_a_static_hdr_glint_stays_bounded_for_240_frames_without_any_runaway_or_placeholder"),
    ("M28", "runtime/denoiser_engine.py", "    fallback = torch.nan_to_num(noisy_log, nan=0.0, posinf=NO_CEILING, neginf=0.0).clamp(max=NO_CEILING)", "    fallback = torch.full_like(noisy_log, 1e30)",
     "a non-finite network output is replaced by a huge placeholder instead of the frame's own noisy value",
     "tests/test_phase6.py", "TestStabilityGuard.test_a_non_finite_network_output_is_replaced_by_the_noisy_value_and_drops_the_history"),
    ("M29", "runtime/denoiser_engine.py", 'dropped = "nonfinite_reset"', "dropped = None",
     "the history is not dropped after a non-finite network output (the next frame is fed the repaired but suspect state)",
     "tests/test_phase6.py", "TestStabilityGuard.test_a_non_finite_network_output_is_replaced_by_the_noisy_value_and_drops_the_history"),
    ("M30", "runtime/denoiser_engine.py", 'dropped = "runaway_reset"', "dropped = None",
     "a frame whose output runs away over a whole region keeps its recurrent history",
     "tests/test_phase6.py", "TestStabilityGuard.test_a_frame_whose_output_runs_away_over_a_region_drops_the_history"),
    ("M31", "runtime/denoiser_engine.py", "    return torch.maximum(peak, torch.log1p(torch.div(floor, den)))", "    return peak",
     "the ceiling has no floor: pixels at or below the level the network was trained on can be limited by a window that happens to hold no bright sample",
     "tests/test_phase6.py", "TestStabilityGuardUnits.test_the_ceiling_is_the_per_channel_window_maximum_and_never_below_the_floor"),
    ("M32", "runtime/denoise_seq.py", "                    shown_lin, extreme = display_safe(lin)", "                    shown_lin, extreme = lin, False",
     "the metrics display the raw output again: one extreme pixel overflows the ACES polynomial and the whole-run PSNR becomes nan dB",
     "tests/test_phase6.py", "TestDenoiseSeq.test_one_extreme_frame_cannot_turn_the_metrics_into_nan_and_is_flagged"),
    ("M33", "runtime/denoise_seq.py", '                stab["nonfinite_network_pixels"] += g.nonfinite_pixels', "                pass",
     "the report no longer counts the non-finite network outputs the engine replaced (the run would say status ok)",
     "tests/test_phase6.py", "TestDenoiseSeq.test_a_non_finite_network_output_is_counted_warned_and_never_written"),
    ("M34", "scripts/blender_export_passes.py", "sys.dont_write_bytecode = True", "sys.dont_write_bytecode = False",
     "the exporter lets Blender's Python write cpython-313 .pyc files into the repository's data_gen/__pycache__ again",
     "tests/test_phase6.py", "TestBlenderIntegration.test_a_real_export_leaves_no_bytecode_in_the_repositorys_data_gen"),
    # --- the v3.1 web UI (runtime/web_ui.py, runtime/web_static/) and the flags it needs in the CLIs ---
    ("M35", "runtime/web_ui.py", '        if p == "..":', '        if p == "...":',
     "the explicit zip-slip check for '..' parts is gone (a name ending in a dot is still refused, but no longer with the answer about zip slip)",
     "tests/test_ui.py", "TestZipHandling.test_member_names_that_climb_out_are_absolute_drive_stream_or_windows_reserved_are_rejected"),
    ("M36", "runtime/web_ui.py", "                    if size > cap:", "                    if False:",
     "the upload size cap is not enforced while the body streams in (a chunked or lying client fills the disk)",
     "tests/test_ui.py", "TestMultipart.test_the_size_caps_are_enforced_while_reading_for_files_and_for_fields"),
    ("M37", "runtime/web_ui.py", "        if not secrets.compare_digest(token.encode(", "        if False and not secrets.compare_digest(token.encode(",
     "state-changing requests no longer need the per-process token (any web page could start or delete jobs)",
     "tests/test_ui.py", "TestServerSecurity.test_state_changing_requests_need_the_token_and_a_same_origin"),
    ("M38", "runtime/web_ui.py", "        if origin is not None and not self.server.allow_any_host and origin.lower() not in self.server.allowed_origins:", "        if False:",
     "a foreign Origin header is accepted on state-changing requests (cross-site form posts)",
     "tests/test_ui.py", "TestServerSecurity.test_state_changing_requests_need_the_token_and_a_same_origin"),
    ("M39", "runtime/web_ui.py", '        if (self.headers.get("Host") or "").lower() not in self.server.allowed_hosts:', "        if False:",
     "the Host header is not checked, so a DNS-rebinding page can talk to the local server",
     "tests/test_ui.py", "TestServerSecurity.test_a_request_with_a_foreign_host_header_is_refused"),
    ("M40", "runtime/web_ui.py", '    ap.add_argument("--host", default="127.0.0.1",', '    ap.add_argument("--host", default="0.0.0.0",',
     "the server binds every network interface by default instead of this machine only",
     "tests/test_ui.py", "TestServerSecurity.test_the_default_bind_is_loopback_and_the_loopback_test_is_exact"),
    ("M41", "runtime/web_ui.py", "        if S._inside(p, prot):", "        if False:",
     "the jobs folder may lie inside dataset/, checkpoints/, runs/, the repository or the demo output",
     "tests/test_ui.py", "TestJobsDirAndCommands.test_the_jobs_folder_cannot_be_inside_protected_folders"),
    ("M42", "runtime/web_ui.py", 'subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=30)',
     'subprocess.run(["taskkill", "/F", "/PID", str(proc.pid)], capture_output=True, timeout=30)',
     "Cancel kills the job's own process but not the tree below it (Blender and the denoiser keep running and keep the GPU)",
     "tests/test_ui.py", "TestQueueAndCancel.test_cancelling_a_running_job_kills_the_whole_process_tree_and_removes_its_folder"),
    ("M43", "runtime/web_ui.py", '        if s["allow_autoexec"]:\n            cmd.append("--allow-autoexec")', '        if True:\n            cmd.append("--allow-autoexec")',
     "every scene runs with Blender's autoexec (embedded Python) switched on, whatever the user chose",
     "tests/test_ui.py", "TestJobsDirAndCommands.test_the_command_of_a_scene_is_a_shell_free_list_with_safe_defaults"),
    ("M44", "runtime/web_ui.py", "            if MEMBER_NAME.match(base):", "            if True:",
     "the zip allow-list is gone: every member (any name, any type) is extracted into the job folder",
     "tests/test_ui.py", "TestZipHandling.test_inspect_zip_keeps_only_the_sequence_files_flattens_folders_and_skips_the_rest"),
    ("M45", "runtime/web_ui.py", "                        if written > max_bytes:", "                        if False:",
     "the unzip cap counts only the declared sizes, so a zip bomb with understated headers fills the disk",
     "tests/test_ui.py", "TestZipHandling.test_extraction_writes_flat_files_counts_the_bytes_it_really_writes_and_honours_cancel"),
    ("M46", "runtime/web_ui.py", "        return self.occupied() < self.cfg.max_queue", "        return True",
     "the queue has no limit: any number of uploads can pile up on the disk",
     "tests/test_ui.py", "TestQueueAndCancel.test_jobs_run_one_at_a_time_in_order_and_the_queue_limit_is_enforced"),
    ("M47", "runtime/web_ui.py", "            left, _ = S.compare_panels(", "            _, left = S.compare_panels(",
     "the 'before' frame derived from an older compare image is the denoised panel: the wipe compares the output with itself",
     "tests/test_ui.py", "TestOutputView.test_a_missing_noisy_png_is_cut_out_of_the_compare_image_exactly_and_cached"),
    ("M48", "runtime/web_ui.py", '{"Cache-Control": "no-store", "Content-Security-Policy": CSP}', '{"Cache-Control": "no-store"}',
     "the page is served without its Content-Security-Policy",
     "tests/test_ui.py", "TestServerSecurity.test_the_page_carries_the_per_process_token_a_strict_csp_and_nosniff"),
    ("M49", "runtime/web_ui.py", "                raise HTTPError(400, \"zip_unsafe\", f\"the zip holds a symbolic link ({zi.filename[:60]!r})\")", "                pass",
     "a symbolic link inside an uploaded zip is accepted",
     "tests/test_ui.py", "TestZipHandling.test_inspect_zip_rejects_duplicates_links_encryption_caps_and_incomplete_sequences"),
    ("M50", "runtime/web_ui.py", "        if d.parent.resolve() != self.jobs_dir.resolve() or not (d / MARKER).exists():", "        if d.parent.resolve() != self.jobs_dir.resolve():",
     "Delete removes a folder of the jobs root that this server never marked as its own",
     "tests/test_ui.py", "TestQueueAndCancel.test_the_job_folder_is_removed_only_when_it_is_a_marked_child_of_the_jobs_root"),
    ("M51", "runtime/web_ui.py", "re.fullmatch(JOB_ID, d.name) and (d / MARKER).exists():", "(d / MARKER).exists():",
     "the start-up sweep removes marked folders whose names are not job ids",
     "tests/test_ui.py", "TestJobsDirAndCommands.test_sweep_orphans_removes_only_marked_old_uuid_named_folders"),
    ("M52", "runtime/denoise_seq.py", '                write_png(out / f"noisy_{label:04d}.png", shown_noisy)', '                write_png(out / f"noisy_{label:04d}.png", shown)',
     "noisy_XXXX.png holds the denoised frame (the wipe's 'before' side would show the output twice)",
     "tests/test_phase6.py", "TestDenoiseSeq.test_the_noisy_png_is_the_exposure_exact_1_spp_input_and_only_written_on_request"),
    ("M53", "runtime/denoise_seq.py", "    bar = arr.shape[0] - height\n", "    bar = arr.shape[0] - height - 1\n",
     "compare_panels cuts the panels one row too high: the derived 'before' frames are no longer the inverse of side_by_side",
     "tests/test_ui.py", "TestCliAdditions.test_compare_panels_inverts_side_by_side_exactly_for_several_sizes"),
    ("M54", "runtime/web_static/app.js", "{ node.textContent = text; }", "{ node.innerHTML = text; }",
     "text from the server or the user (file names, log lines) reaches the page as HTML (script injection)",
     "tests/test_ui.py", "TestStaticAssets.test_app_js_has_no_dangerous_apis_external_urls_or_inline_style_and_uses_textcontent"),
    ("M55", "runtime/web_static/app.js", "'/api/jobs/' + S.job.id + '/cancel'", "'/api/jobs/' + S.job.id + '/abort'",
     "the Cancel button calls an endpoint the server does not have",
     "tests/test_ui.py", "TestStaticAssets.test_app_js_speaks_the_whole_api_contract"),
    ("M56", "runtime/web_static/index.html", 'id="btn-cancel"', 'id="btn-cancel-job"',
     "an element id the script looks up is missing from the page (the button would never be found)",
     "tests/test_ui.py", "TestStaticAssets.test_every_id_of_the_contract_exists_exactly_once_and_no_id_is_repeated"),
    ("M57", "runtime/web_ui.py", 'with zf.open(member) as src, open(dest / base, "wb") as out:', 'with zf.open(member) as src, open(dest / member, "wb") as out:',
     "zip slip at the sink: members are written under their own archive path instead of the planned flat name, so a traversal name that got past the checks would leave the job folder",
     "tests/test_ui.py", "TestZipHandling.test_extraction_writes_flat_files_counts_the_bytes_it_really_writes_and_honours_cancel"),
    ("M58", "runtime/web_ui.py", "        self.probe.close()", "        pass",
     "stopping the server leaves the GPU / Blender probe running: its python child (importing torch) outlives the server",
     "tests/test_ui.py", "TestHostProbe.test_stopping_the_server_kills_a_probe_that_is_still_running_and_starts_no_other"),
    ("M59", "runtime/web_ui.py", "        proc = self._proc", "        proc = None",
     "the probe's close() does not find the child that is running, so it kills nothing",
     "tests/test_ui.py", "TestHostProbe.test_stopping_the_server_kills_a_probe_that_is_still_running_and_starts_no_other"),
    ("M60", "runtime/web_ui.py", "            if self._closed.is_set():                   # killed by close()", "            if False:                   # killed by close()",
     "a probe killed by the shutdown still reports an (empty) answer: the page would read it as 'checked, no CUDA'",
     "tests/test_ui.py", "TestHostProbe.test_stopping_the_server_kills_a_probe_that_is_still_running_and_starts_no_other"),
    ("M61", "runtime/web_static/app.js", "if (es.readyState === EventSource.CLOSED || (!S.esOpened && S.esFailures >= 3)) {", "if (!S.esOpened && S.esFailures >= 3) {",
     "the page never falls back to polling when the browser closes the event stream (a restarted server answers 404): the job stays 'running' for ever",
     "tests/test_ui.py", "TestStaticAssets.test_app_js_keeps_the_guards_that_only_a_real_browser_run_can_show"),
    ("M62", "runtime/web_static/app.js", "if (gen === P.gen) { P.active -= 1; }", "P.active -= 1;",
     "aborted frame requests of a closed studio take the request count below zero, which lifts the limit of four at a time",
     "tests/test_ui.py", "TestStaticAssets.test_app_js_keeps_the_guards_that_only_a_real_browser_run_can_show"),
    ("M63", "runtime/web_static/app.js", "if (!P.failed.has(i)) { return i; }", "return i;",
     "playback waits for a frame that failed to load for ever instead of skipping it",
     "tests/test_ui.py", "TestStaticAssets.test_app_js_keeps_the_guards_that_only_a_real_browser_run_can_show"),
    # --- the redesigned page: one frame loop for the effects, decorations that never block a click, a hologram and a telemetry ring that follow the job's real state ---
    ("M64", "runtime/web_static/app.js", "return fxOn() ? (busy ? 30 : 60) : (busy ? 15 : 24);", "return fxOn() ? 60 : 24;",
     "the effects keep drawing at full rate while a GPU job runs (the page takes frame time from the machine that is rendering)",
     "tests/test_ui.py", "TestStaticAssets.test_app_js_runs_every_effect_from_one_frame_loop_and_keeps_the_gpu_and_accessibility_guardrails"),
    ("M65", "runtime/web_static/app.js", "document.addEventListener('visibilitychange', function () { if (document.hidden) { fxStop(); } else { fxKick(); } }, opt);",
     "document.addEventListener('visibilitychange', function () { fxKick(); }, opt);",
     "the effect loop keeps running in a hidden tab",
     "tests/test_ui.py", "TestStaticAssets.test_app_js_runs_every_effect_from_one_frame_loop_and_keeps_the_gpu_and_accessibility_guardrails"),
    ("M66", "runtime/web_static/styles.css", ".fx-layer { position: fixed; left: 0; top: 0; width: 100vw; height: 100vh; pointer-events: none; display: block; }",
     ".fx-layer { position: fixed; left: 0; top: 0; width: 100vw; height: 100vh; display: block; }",
     "the full-window effect canvases take pointer events: nothing under them can be clicked",
     "tests/test_ui.py", "TestStaticAssets.test_the_effect_layers_the_views_and_the_telemetry_exist_once_and_decorations_never_take_pointer_events"),
    ("M67", "runtime/web_static/app.js", "setFxMode(given ? stored : (FXC.reduce && FXC.reduce.matches ? 'minimal' : 'on'), false);", "setFxMode(given ? stored : 'on', false);",
     "prefers-reduced-motion is ignored: a user who asked for less motion gets the full effects",
     "tests/test_ui.py", "TestStaticAssets.test_app_js_runs_every_effect_from_one_frame_loop_and_keeps_the_gpu_and_accessibility_guardrails"),
    ("M68", "runtime/web_static/app.js", "if (frac !== null) { t.build = frac; }", "if (frac !== null) { t.build = 1; }",
     "the hologram is built at once instead of edge by edge as the rendered frames arrive (it no longer follows the job)",
     "tests/test_ui.py", "TestStaticAssets.test_the_hologram_and_the_telemetry_follow_the_jobs_real_state_stage_by_stage"),
    ("M69", "runtime/web_static/app.js", "if (frac === null) { t.scanMode = 'sweep'; } else { t.scanMode = 'value'; t.scan = frac; }",
     "if (frac === null) { t.scanMode = 'sweep'; } else { t.scanMode = 'value'; t.scan = 0.5; }",
     "the denoising scan plane sits in the middle whatever frame k / N the job is at",
     "tests/test_ui.py", "TestStaticAssets.test_the_hologram_and_the_telemetry_follow_the_jobs_real_state_stage_by_stage"),
    ("M70", "runtime/web_static/app.js", "if (!kind) { portalReject('Only .blend scenes and .zip EXR sequences are accepted (not ' + (file.name || 'this file') + ').'); return false; }",
     "if (!kind) { showError('Only .blend scenes and .zip EXR sequences are accepted (not ' + (file.name || 'this file') + ').'); return false; }",
     "a file with the wrong extension is refused without the portal reacting",
     "tests/test_ui.py", "TestStaticAssets.test_the_hologram_and_the_telemetry_follow_the_jobs_real_state_stage_by_stage"),
    ("M71", "runtime/web_static/app.js", "    showView('landing');\n    portalReject(message);\n  }", "    showView('landing');\n  }",
     "a refused upload goes back to the portal without shaking it and without saying why",
     "tests/test_ui.py", "TestStaticAssets.test_the_hologram_and_the_telemetry_follow_the_jobs_real_state_stage_by_stage"),
    ("M72", "runtime/web_static/app.js", "const arcEnd = ARC0 + TAU * CU.ring;", "const arcEnd = ARC0 + TAU * (1 - CU.ring);",
     "the ring under the figure closes the wrong way during an upload (it shows the fraction still to do)",
     "tests/test_ui.py", "TestStaticAssets.test_the_hologram_and_the_telemetry_follow_the_jobs_real_state_stage_by_stage"),
    ("M73", "runtime/web_static/app.js", "FXC.busy = busy; document.body.dataset.busy = busy ? '1' : '0';", "FXC.busy = busy; document.body.dataset.busy = '0';",
     "the page never tells its stylesheet that a job is running, so its decorative pulses keep running next to Blender and the denoiser",
     "tests/test_ui.py", "TestStaticAssets.test_app_js_runs_every_effect_from_one_frame_loop_and_keeps_the_gpu_and_accessibility_guardrails"),
    ("M74", "runtime/web_static/styles.css", 'body[data-busy="1"] .status.is-checking::before, body[data-busy="1"] .steps li.is-active .dot, body[data-busy="1"] .state.is-running::before { animation: none; }',
     'body[data-busy="1"] .status.is-checking::before, body[data-busy="1"] .steps li.is-active .dot, body[data-busy="1"] .state.is-running::before { }',
     "the page keeps its decorative pulses running while a job runs (frame time the machine that is rendering needs)",
     "tests/test_ui.py", "TestStaticAssets.test_app_js_runs_every_effect_from_one_frame_loop_and_keeps_the_gpu_and_accessibility_guardrails"),
    ("M75", "runtime/web_static/styles.css", ".hud { pointer-events: auto; padding: 22px 24px 12px; background:",
     ".hud { pointer-events: auto; padding: 22px 24px 12px; backdrop-filter: blur(14px); background:",
     "the telemetry strip blurs its backdrop again (the glass blur was about 70 percent of the old page's 3D-engine time)",
     "tests/test_ui.py", "TestStaticAssets.test_app_js_runs_every_effect_from_one_frame_loop_and_keeps_the_gpu_and_accessibility_guardrails"),
]


def kill_tree(proc):
    if os.name == "nt":  # the test may have started processes of its own (train.py, the viewer self-test)
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()


def run(work, test_file, test):
    """-> (status, detail, seconds); status: PASS | FAIL (the named test failed) | PROBLEM."""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    t0 = time.perf_counter()
    proc = subprocess.Popen([sys.executable, test_file, test], cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    try:
        out, _ = proc.communicate(timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        kill_tree(proc)
        proc.communicate()
        return "PROBLEM", f"timeout after {TIMEOUT} s", time.perf_counter() - t0
    secs = time.perf_counter() - t0
    failed = re.findall(r"^(FAIL|ERROR): (\w+) \(", out, flags=re.M)
    ran = re.findall(r"^Ran (\d+) tests? in", out, flags=re.M)
    if not ran or int(ran[-1]) == 0:
        return "PROBLEM", "no test result (crash?): " + " | ".join(out.strip().splitlines()[-3:])[:300], secs
    if re.search(r"\.\.\. skipped|skipped=\d+", out):
        return "PROBLEM", "the test was skipped", secs
    method = test.rsplit(".", 1)[-1]
    if proc.returncode == 0 and not failed:
        return "PASS", f"Ran {ran[-1]}", secs
    if any(name == method for _, name in failed):
        kind = next(k for k, name in failed if name == method)
        return "FAIL", kind, secs
    return "PROBLEM", f"exit code {proc.returncode}, failures {failed}", secs


def main():
    ap = argparse.ArgumentParser(description="Inject known bugs and check that their tests catch them.")
    ap.add_argument("--only", default=None, help="comma list of mutation ids, e.g. M3,M8")
    args = ap.parse_args()
    mutations = MUTATIONS if not args.only else [m for m in MUTATIONS if m[0] in {s.strip() for s in args.only.split(",")}]
    if not mutations:
        sys.exit(f"no mutation matches --only {args.only!r}")

    work = Path(tempfile.mkdtemp(prefix="lumina_mutation_"))
    try:
        for name in COPIED:
            shutil.copytree(ROOT / name, work / name, ignore=shutil.ignore_patterns("__pycache__"))
        cfg = work / "configs" / "default.yaml"
        text = cfg.read_text(encoding="utf-8")
        line = re.findall(r'^  dataset_dir: .*$', text, flags=re.M)
        if len(line) != 1:
            sys.exit("configs/default.yaml: expected exactly one 'dataset_dir:' line")
        cfg.write_text(text.replace(line[0], f'  dataset_dir: "{(ROOT / "dataset").as_posix()}"'), encoding="utf-8")
        print(f"isolated copy: {work} (dataset read from {ROOT / 'dataset'})\n", flush=True)

        originals = {}
        for mid, rel, old, *_ in mutations:  # every anchor first: a stale one must not surface after an hour of test runs
            originals.setdefault(rel, (work / rel).read_text(encoding="utf-8"))
            if originals[rel].count(old) != 1:
                sys.exit(f"{mid}: expected exactly one occurrence of {old!r} in {rel}, found {originals[rel].count(old)}")

        targets = sorted({(m[5], m[6]) for m in mutations})
        print("baseline: every target test must pass on the unmutated copy", flush=True)
        for test_file, test in targets:
            status, detail, secs = run(work, test_file, test)
            print(f"  {status:7s} {test_file} {test} ({detail}, {secs:.0f} s)", flush=True)
            if status != "PASS":
                sys.exit("the unmutated copy does not pass: fix that before trusting any mutation result")

        print("\nmutations:", flush=True)
        caught, problems = 0, []
        for mid, rel, old, new, what, test_file, test in mutations:
            (work / rel).write_text(originals[rel].replace(old, new), encoding="utf-8")
            try:
                status, detail, secs = run(work, test_file, test)
            finally:
                (work / rel).write_text(originals[rel], encoding="utf-8")  # back to the original before the next mutation
            verdict = {"FAIL": "CAUGHT", "PASS": "MISSED"}.get(status, "PROBLEM")
            caught += verdict == "CAUGHT"
            if verdict == "PROBLEM":
                problems.append(mid)
            print(f"  {mid:3s} {verdict:7s} {rel:28s} {what}\n      {test_file} {test.split('.')[-1]} -> {detail} ({secs:.0f} s)", flush=True)
        print(f"\n{caught}/{len(mutations)} injected bugs caught" + (f"; harness problems: {', '.join(problems)}" if problems else ""), flush=True)
        sys.exit(0 if caught == len(mutations) else 1)
    finally:
        shutil.rmtree(work, ignore_errors=True)  # nothing in the copy links outside it


if __name__ == "__main__":
    main()
