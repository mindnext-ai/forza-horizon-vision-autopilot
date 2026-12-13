# AGENTS.md

Repository guidance for **Sourcery** automated pull request reviews/summaries and AI coding agents working on `forza-horizon-vision-autopilot`.

## Project Overview

Pure-vision closed-loop driving research agent for *Forza Horizon* using monocular front-view frames (`30–50 m/s`), mapping visual inputs to detached physical intermediates (lane offset, arc-length waypoints, speed profile, tire slip) before control.

- `forza-visionai-research/`: Core models (`model*.py`), training (`train_v4.py`, `train_fh6.py`, `train_depth_v4.py`, `drivable_v4.py`, `train_candidates_p3.py`, `corridor_world_v5.py`), geometry/perception/safety (`vehicle_geometry.py`, `depth_v4.py`, `threat_gate_v4.py`, `safety_field_v4.py`, `safety_field_v5.py`, `ckpt_utils.py`, `panels_v4.py`), calibration/eval (`eval_p2_calibration.py`), and live drivers (`drive_v3.py`, `drive_v4.py`, `drive_v5.py`).
- `智驾数据采集工具/`: Windows data collector, UI, and geometry self-test (`self_test.py`).
- `code-review/`: Offline regression suites (`test_p0_fixes.py`–`test_p4_drivable_corridor_and_v5.py`, `test_v3.py`, `test_v4.py`) and offline braking benchmark (`brake_rate_sample.py`).
- `.github/workflows/ci.yml`: CPU regression (`python-tests` on Ubuntu) + collector geometry (`windows-collector-geometry` on Windows).
- `data/`, `tmp/`, `openpilot/`: Excluded from GitHub; datasets and trained checkpoints live on Hugging Face (`LittleTech/forza-horizon-vision-autopilot` and `LittleTech/forza-horizon-vision-autopilot-dataset`).

## Sourcery Review & PR Summary Guidelines

When generating PR summaries, Reviewer's Guides, linked-issue checks, and inline reviews:

- **Language & Style**: Summarize in concise Chinese (preserving exact module paths, class/function identifiers, metric values, and test counts in English/code spans).
- **Group Changes by Domain**: Organize summaries around perception/geometry, training & data pipeline, safety field & threat gating, dual-loop driving (`drive_v4.py` / `drive_v5.py`), regression tests (`code-review/`), and CI/docs (`.github/workflows/ci.yml`, `README.md`).
- **Highlight Safety & Runtime Semantics**: Explicitly call out changes to camera FOV projection, checkpoint deserialization (`weights_only=True`), safety arbitration (`ThreatGate`, `SafetyFieldV4`/`V5`), stale-plan decay (`SlowPlannerV5` / `FastActorV5`), or training artifact synchronization (`cam_params`, `artifacts_sha256`).
- **Out-of-Repo Artifacts**: Do not treat absent `data/models/`, `data/dataset*`, or `openpilot/` directories as broken imports in GitHub CI; CPU tests intentionally skip weight-dependent smoke tests when `CI=true`, while local runs verify weights via `--require-weights`.
- **Agent Review Loop**: Wait for the `Sourcery review` check after each push, read its summary and Reviewer's Guide, triage every unresolved Sourcery comment (fix or reply with technical rationale), and verify linked-issue items (clearly separating verified code/tests from manual GPU training, Hugging Face uploads, and live in-game verification).

## Architecture & Safety Invariants

- **Horizontal FOV Consistency**: Camera calibration (`cam_height`, `cam_back`, `cam_pitch_deg`, `cam_fov_deg`) must be validated with `validate_cam_calib` and kept mutually inverse across `vehicle_geometry.py`, `depth_v4.py` (`focal_length_px`), `corridor_world_v5.py` (`build_drivable_ground_grid()`), and `drive_v4.py`. Training outputs must record `cam_params` in metadata JSON.
- **Safe Checkpoint Loading & Naming**: Use `ckpt_utils.select_checkpoint` and load PyTorch checkpoints with `weights_only=True`. Handle `best`/`stopped` filenames cleanly while preferring numeric epoch checkpoints.
- **Concurrency & Atomic File Publishing**:
  - `RunState` uses `threading.RLock`; status endpoints (`GET /api/status`) read in-memory snapshots only and must never write to disk.
  - Protect training output directories with `OutputDirLock`.
  - Write checkpoints, metadata JSON, filtered CSVs, and `PackedJpegStore._build()` artifacts via unique temporary files + `os.replace` after validating sizes/manifests.
- **Hook Isolation & Conservative Safety Fallbacks**:
  - Run `Grad-CAM` / `AuxVis` on an isolated model copy so hooks never pollute main-model `PixOODMonitor`.
  - `SafetyFieldV5` must match `SafetyFieldV4` exactly when no corridor is supplied, evaluate `min(|ego_lat|, |rel_lat|)` safely, and return conservative max risk (`1.0`) on short, empty, or NaN trajectories.
  - `SlowPlannerV5` / `FastActorV5` must apply stale-plan decay, OOM fallback, and hysteresis rather than silent pass-through.
- **Self-Contained Inference Directories**: Training pipelines producing standalone inference directories (such as `train_candidates_p3.py` -> `run_p3_multimodal/`) must copy base inference `meta.json` (`sync_base_meta_json`) and record its SHA-256 in training metadata.
- **Headless CI Compatibility**: Guard Windows-only capture/input dependencies in `drive_v3.py`, `drive_v4.py`, and `drive_v5.py` so Ubuntu CPU CI can import all modules and run unit/regression tests cleanly.

## Verification Commands

Run syntax compilation and offline regression before finalizing PRs:

```bash
python -m py_compile forza-visionai-research/*.py code-review/test_*.py
python code-review/test_p0_fixes.py
python code-review/test_p1_optimizations.py
python code-review/test_p2_training_and_fov.py
python code-review/test_p3_multimodal_and_v5.py
python code-review/test_p4_drivable_corridor_and_v5.py
python code-review/test_v3.py
python code-review/test_v4.py
python -c "import sys; sys.path.insert(0, '智驾数据采集工具'); import self_test; self_test.test_vehicle_geometry(); print('GEOM_OK')"
```

When local checkpoints exist under `data/models/`, append `--require-weights` to P2/P3/P4 suites and verify offline braking metrics with `code-review/brake_rate_sample.py`.

## Boundaries (Do Not)

- Never commit `data/`, `tmp/`, `openpilot/`, `检查`, large binaries (`*.pt`, `*.bin`), or any credentials/tokens/PATs in code, `.git/config`, commit messages, or PR comments.
- Never bypass `weights_only=True`, relax test assertions to make CI pass, or claim in-game closed-loop verification when only offline tests were executed.
- Keep `README.md` regression commands and `.github/workflows/ci.yml` synchronized whenever adding new modules or `code-review/test_*.py` suites.
