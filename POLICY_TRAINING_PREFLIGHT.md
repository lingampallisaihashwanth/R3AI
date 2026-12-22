# R3AI LeRobot Policy Training Preflight (Milestone 9A)

**Date:** 2026-12-17  
**Inspected Environment:** `R3AI/.venv-lerobot` (`.venv` untouched)  
**Inspected Dataset:** `R3AI/lerobot_dataset/` (`repo_id="local/r3ai_two_joint_arm"`)  
**Decision:** **NOT READY** *(for direct `lerobot-train` execution on the current `.venv-lerobot` + `lerobot_dataset/` without first resolving schema/policy compatibility and missing training packages; see Section 7 for exact prerequisites and the two clean unblocking paths).*

---

## 1. Environment & Hardware Check (`.venv-lerobot`)

| Item | Observed Value | Notes |
| :--- | :--- | :--- |
| **Python version** | `3.12.16` | Isolated in `R3AI/.venv-lerobot`; original `R3AI/.venv` (`Python 3.11.9`, `mujoco 4.2.0`) untouched |
| **LeRobot version** | `0.7.1` | Installed with `[dataset]` extra only |
| **PyTorch version** | `2.15.0+cpu` | CPU-only build (`uv pip install lerobot[dataset]` resolved `+cpu` wheel) |
| **Torchvision version** | `0.29.2+cpu` | CPU-only build |
| **`torch.cuda.is_available()`** | `False` | `0` CUDA devices visible to PyTorch |
| **PyTorch CUDA runtime (`torch.version.cuda`)** | `None` | Host NVIDIA driver reports `Driver 621.40 / CUDA UMD Version 13.5` via `nvidia-smi` |
| **NVIDIA GPU name** | `NVIDIA GeForce RTX 2050` | Detected by `nvidia-smi` (WDDM mode) |
| **GPU memory** | `4096 MiB` total (`2089 MiB` used / `~2007 MiB` free at desktop idle) | Adequate for small/compact state-only models once CUDA PyTorch is installed |
| **`accelerate` installed** | `False` | Missing; required by `lerobot/scripts/lerobot_train.py:543` (`require_package("accelerate", extra="training")`) |
| **Other missing training/policy packages** | `diffusers`, `trackio`, `transformers`, `peft`, `scipy` | `diffusers` is required by `DiffusionPolicy`; `accelerate` + `trackio` belong to `lerobot[training]` |

> **Warning Observed on Import:** `TorchCodec could not load the FFmpeg libraries... Falling back to 'pyav' as a default decoder.` Harmless for state-only data (`use_videos=False`).

---

## 2. Dataset Check (`R3AI/lerobot_dataset/`)

Loaded directly from disk with `LeRobotDataset("local/r3ai_two_joint_arm", root="lerobot_dataset", download_videos=False)`:

| Check | Observed Value | Expected / Status |
| :--- | :--- | :--- |
| **Dataset loads cleanly** | Yes (`ds[0]` readable) | PASS |
| **Episode count (`ds.num_episodes`)** | `45` | Expected `45` — PASS |
| **Frame count (`ds.num_frames` / `len(ds)`)** | `10,159` / `10,159` | Expected `10,159` — PASS |
| **Frame rate (`ds.fps`)** | `50` | Expected `50` FPS — PASS |
| **`observation.state` feature & sample** | shape `(9,)`, `torch.float32` | `["shoulder_position", "elbow_position", "shoulder_velocity", "elbow_velocity", "desired_shoulder_position", "desired_elbow_position", "end_effector_x", "end_effector_y", "end_effector_z"]` — PASS |
| **`action` feature & sample** | shape `(2,)`, `torch.float32` | `["shoulder_actuator_ctrl", "elbow_actuator_ctrl"]` — PASS |
| **Camera features (`observation.images.*`)** | None (`video_path: null`) | State-only dataset — PASS |
| **Evaluation data leakage check** | Excluded (`4` training tasks only; `"held-out trajectory generalization evaluation"` absent) | PASS |

---

## 3. LeRobot `0.7.1` Policy Compatibility Results

Empirical `validate_features()`, `make_policy()`, and `forward()` code inspection were executed against `input_features={"observation.state": (9,)}` and `output_features={"action": (2,)}` (no fake or duplicated features added):

| Policy (`--policy.type`) | `validate_features()` on Current Schema | `make_policy()` Result | Actual Training / Data Compatibility Verdict |
| :--- | :--- | :--- | :--- |
| **`act`** | **FAIL** (`ValueError: You must provide at least one image or the environment state among the inputs.`) | Not reached | **Incompatible as-is.** `configuration_act.py:165` requires `image_features` or `env_state_feature` (`observation.environment_state`), rejecting `observation.state`-only data. Also `observation_delta_indices=None` (single frame only; cannot infer `qd_des`). |
| **`diffusion`** | **FAIL** (`ValueError: You must provide at least one image or the environment state among the inputs.`) | Not reached (also requires `diffusers`) | **Incompatible on current feature key + missing `diffusers`.** `configuration_diffusion.py:230` checks `len(image_features) == 0 and env_state_feature is None`, even though `DiffusionModel` uses `robot_state_feature` and supports `n_obs_steps >= 2`. |
| **`vqbet`** | **FAIL** (`ValueError: You must provide only one image among the inputs.`) | Not reached | **Incompatible.** Vision-only (`len(image_features) == 1`). |
| **`tdmpc`** | **PASS** | `OK` (`5,328,490` params) | **Incompatible with dataset/forward pass.** `TDMPCConfig.reward_delta_indices = [0..horizon-1]` requires `"next.reward"`, and `modeling_tdmpc.py:331, 347-349` indexes `batch["next.reward"]` and `next_observations["observation.environment_state"]` when no images exist. |
| **`gaussian_actor`** | **PASS** | `OK` (`136,708` params) | **Incompatible with `lerobot_train` BC loop.** Online SAC actor (`lerobot.rl.algorithms.sac`); `forward()` returns `{"action", "log_prob", "action_mean"}` instead of `(loss, loss_dict)`, `predict_action_chunk()` raises `NotImplementedError`, and `observation_delta_indices=None`. |
| **`multi_task_dit`** | **PASS** | **FAIL** (`ImportError: 'transformers' is required`) | **Impractical / unsuited.** Requires `transformers` + `diffusers` and unconditionally instantiates `CLIPTextModel.from_pretrained("openai/clip-vit-base-patch16")` (`modeling_multi_task_dit.py:313`), pulling Hub CLIP weights for a 9-D / 2-D two-joint arm. |
| **Other 25 registered policies** | 16 **FAIL** (`fastwam`, `flux3`, `g05`, `groot`, `lawam`, `lingbot_*`, `longwam`, `molmoact2`, `nat_vla`, `praxis`, `vla_jepa`, `wall_*`, `xvla`, `cosmos3_*`, `eo1`); 9 VLA configs pass (`smolvla`, `pi0`, `pi05`, `pi0_fast`, `evo1`, `dm05`, `fineart_vla`) | Not usable without VLM deps (`transformers`, pretrained weights, and/or vision tokens) | **Incompatible / unsuitable.** Built for multi-modal Vision-Language-Action or image-world models, not lightweight 9-D state-only joint control on a 4 GB RTX 2050. |

**Key Preflight Finding:** In unmodified `lerobot==0.7.1`, **zero** built-in supervised behavior-cloning policies work out of the box with `lerobot-train` on a dataset whose only input feature is `observation.state` without external Hub vision/language models (`CLIP`/VLA).

---

## 4. Controller Dependency Analysis (`SineWaveController.apply()`)

From `r3ai/controller.py` (lines 146–166) and compiled `MjModel` parameters in `r3ai/robot.py`:

```python
ctrl_val = q_des + ((kv + damping) * qd_des + bias_torque) / kp
```

| Joint | `kp` (servo) | `kv` (servo damping) | Joint `damping` | Velocity FF Sensitivity `(kv + damping) / kp` |
| :--- | :---: | :---: | :---: | :---: |
| **`shoulder`** | `120.0` | `10.2271` | `0.600` | `0.090225 rad / (rad/s)` |
| **`elbow`** | `80.0` | `2.6541` | `0.350` | `0.037552 rad / (rad/s)` |

Empirical measurement across all **10,159 frames** in `R3AI/traces/` (with `controller_config.enable_feedforward = True`):
- **Mean velocity-feedforward contribution `|((kv + damping) * qd_des) / kp|`:**
  - Shoulder: `0.08513 rad` (~`4.88°`)
  - Elbow: `0.04458 rad` (~`2.55°`)
- **Max velocity-feedforward contribution:**
  - Shoulder: **`0.26286 rad`** (~`15.06°`)
  - Elbow: **`0.15273 rad`** (~`8.75°`)
  - *(For comparison, max total feedforward `|applied_action - q_des|` across all 10,159 frames is `0.29758 rad` shoulder and `0.16419 rad` elbow—so `qd_des` accounts for ~`88–93%` of total feedforward shift!)*
- **Can 2+ frames of observation history (`n_obs_steps >= 2`) recover `qd_des`?**
  - Using backward finite differences `(q_des[t] - q_des[t-1]) / 0.02 s` on `t >= 1` reduces worst-case velocity-feedforward error across all 10,159 frames to **`0.00929 rad`** (`0.53°`) on shoulder and **`0.00643 rad`** (`0.37°`) on elbow (**>96% reduction**).
  - *Remaining edge case:* At episode frame `t = 0`, `LeRobotDataset` left-pads history with frame `0`, so `(q_des[0] - q_des[-1])` evaluates to `0` (`0` inferred velocity at `t = 0`).

### Assessment on Schema Update & Observation History
1. **Is observation history sufficient?**
   - **No** for `n_obs_steps = 1` (single-step policies like `ACT` or 1-frame MLPs see up to `0.263 rad` unobservable aliasing).
   - **Mostly yes (`>96%` accurate)** for `n_obs_steps >= 2` (temporal policies like `Diffusion` or a windowed BC MLP) on interior frames `t >= 1`, with small `t = 0` boundary error.
2. **Should `desired_joint_velocities` (`qd_des`) be recorded?**
   - **Yes, if traces/dataset are refreshed.** Recording `desired_joint_velocities` (`(2,)` rad/s) eliminates both the `t = 0` boundary ambiguity and finite-difference lag cleanly without inventing features downstream.
3. **Does the current dataset (`lerobot_dataset/`) need a schema update?**
   - **Yes, to use LeRobot's built-in `lerobot-train` pipeline cleanly without faking features:** Splitting genuine proprioceptive/arm kinematics (`[q (2), qdot (2), ee_pos (3)]`) under `observation.state` `(7,)` and genuine external reference inputs (`[q_des (2), qd_des (2)]`) under `observation.environment_state` `(4,)` satisfies `DiffusionConfig.validate_features()` natively *and* supplies `qd_des`.
   - **No, if keeping `lerobot_dataset/` frozen for a standalone PyTorch baseline:** `LeRobotDataset` with `delta_timestamps={"observation.state": [-0.04, -0.02, 0.0]}` (`n_obs_steps = 3`) feeds temporal state windows directly to a small custom PyTorch BC policy without modifying `lerobot_dataset/`.

---

## 5. Practical First-Policy Recommendation

### Recommended First Policy: **Compact Temporal `DiffusionPolicy` (`--policy.type=diffusion`)**
- **Why Diffusion over ACT for R3AI:**
  1. `DiffusionConfig` natively supports **`n_obs_steps >= 2`** (`observation_delta_indices = [-1, 0]` or `[-3, -2, -1, 0]`), letting the policy infer trajectory velocity/curvature across 50 Hz frames (`dt = 0.02 s`), whereas LeRobot's `ACT` only accepts `n_obs_steps = 1` (`observation_delta_indices = None`).
  2. `DiffusionPolicy` handles multi-modal trajectories (`multi_start`, `varied_trajectory`, `corrective_movement`) without VAE KL collapse and generates smooth multi-step action chunks (`n_action_steps = 8` at 50 Hz = `0.16 s`).
- *(Fallback without schema update: a tiny **3-layer Temporal-Window MLP BC** in PyTorch with `~80K` parameters taking `3` stacked `observation.state` frames (`27-D` input → `256 → 256 → 128 → 2`) trained directly from the existing `lerobot_dataset/` via `LeRobotDataset(..., delta_timestamps=...)`.)*

### Recommended Compact Model Size & Initial Config (Sized for `10,159` Frames & RTX 2050 `4 GB`)
Avoid `DiffusionConfig`'s image-sized defaults (`down_dims=(512, 1024, 2048)`, `horizon=64`, `n_action_steps=32`). Use a lightweight 1D-UNet (~`1–2M` parameters):
- `n_obs_steps = 2` (or `4`)
- `horizon = 16`, `n_action_steps = 8`, `drop_n_last_frames = 7`
- `down_dims = [128, 256]`, `kernel_size = 5`, `n_groups = 8`, `diffusion_step_embed_dim = 64`
- `noise_scheduler_type = "DDIM"`, `num_train_timesteps = 50`, `num_inference_steps = 10`
- `clip_sample = True`, `clip_sample_range = 1.0` (matches `MIN_MAX` normalized action bounds `[-1, 1]`)
- `batch_size = 64`, `steps = 10_000` (check loss curve at `2_000` / `5_000` / `10_000` steps), `optimizer.lr = 1e-4`
- `num_workers = 0` on Windows initially (`dataloader_multiprocessing_context` overhead on small in-RAM Parquet datasets)

### Training Dependencies Needed (Not Installed Yet)
1. **For native `lerobot-train` (`DiffusionPolicy`):**
   - `accelerate` + `trackio` (`lerobot[training]`) — required by `lerobot_train.py`.
   - `diffusers` (`lerobot[diffusion]`) — required by `DiffusionPolicy`.
   - CUDA-enabled `torch` / `torchvision` wheel replacing `2.15.0+cpu` in `.venv-lerobot` (to unlock the RTX 2050).
2. **CPU vs. CUDA Execution:**
   - Currently **only CPU** works in `.venv-lerobot` (`cuda_available=False`), which *is* viable for a tiny `<200K`-param temporal MLP baseline (~10k rows), while CUDA PyTorch is recommended before scaling Diffusion DDPM/DDIM sweeps on the `4 GB` RTX 2050 (~`2007 MiB` free VRAM easily accommodates `batch_size=64` compact 1D-UNet Diffusion).

### Separate Evaluation Protocol on `R3AI/traces_eval/` (`8` Episodes, `1,908` Frames)
Never add `traces_eval/` to `lerobot_dataset/`:
1. **Offline Open-Loop Action Error:** Convert `traces_eval/` strictly in-memory / temporary test evaluation (never into `lerobot_dataset/`), feed ground-truth `observation.state` windows to the trained checkpoint, and compute MSE/MAE and max error against `applied_action` (rad) across `eval_generalization` episodes.
2. **Closed-Loop MuJoCo Rollout in `.venv`:** Run headless 500 Hz MuJoCo episodes initialized from each `traces_eval/episode_000*.meta.json` (`initial_joint_positions`, `trajectory_parameters`, `duration_s`) using policy actions updated at 50 Hz, measuring:
   - Joint & end-effector tracking RMSE against `SineWaveController.target_at(t)`
   - Actuator saturation frequency (`|ctrl| >= 2.25 rad` or torque limit)
   - `DivergenceMonitor` / `RecoveryManager` safety rate (`0` false `WARNING` / `CRITICAL` / `SAFE_HOLD` transitions)

---

## 6. Privacy & Local-Only Configuration

All future training runs MUST enforce local-only execution and prevent Hub uploads or remote tracking:

```powershell
# Mandatory privacy & offline flags for any future lerobot-train invocation:
#   --trackio.enable=false
#   --trackio.push_to_hub=false
#   --policy.push_to_hub=false
#   --save_checkpoint_to_hub=false
# Plus environment guard:
#   $env:HF_HUB_OFFLINE = "1"
```

Verified in `lerobot/configs/default.py` and `lerobot/configs/policies.py`: both `TrackioConfig.enable` (`True`), `TrackioConfig.push_to_hub` (`True`), and `PreTrainedConfig.push_to_hub` (`True`) default to enabled in LeRobot `0.7.1`, making `--trackio.enable=false` and `--policy.push_to_hub=false` strictly mandatory for local privacy.

---

## 7. Final Decision: **NOT READY**

**Status:** **NOT READY** for immediate `lerobot-train` execution on the current `.venv-lerobot` and `lerobot_dataset/`.

**Blocking Items Identified:**
1. **LeRobot `0.7.1` built-in policy validation failure:** Both `ACT` and `Diffusion` reject `lerobot_dataset/` because `observation.environment_state` and `observation.images.*` are absent (`observation.state` alone fails `validate_features()`), `TDMPC` requires `next.reward` + `observation.environment_state`, `GaussianActor` lacks a supervised BC `forward()` loss, and `MultiTaskDiT` requires downloading Hugging Face CLIP (`transformers`).
2. **Missing training runtime packages:** `.venv-lerobot` currently lacks `accelerate` (blocking `lerobot_train.py` immediately at startup) and `diffusers` (blocking `DiffusionPolicy`).
3. **No CUDA PyTorch in `.venv-lerobot`:** `torch==2.15.0+cpu` gives `cuda_available=False`, leaving the `NVIDIA GeForce RTX 2050` unused.
4. **Missing `qd_des` velocity target:** Without `n_obs_steps >= 2` history or recording `desired_joint_velocities`, single-step inputs miss up to `0.26286 rad` of controller velocity feedforward.

**Exact Next Step Options to Reach READY:**
- **Option 1 (Clean Native LeRobot Path — Recommended):** Extend trace/converter schema to record `desired_joint_velocities` and place genuine external trajectory targets `[q_des, qd_des]` `(4,)` under `observation.environment_state` alongside robot kinematics `[q, qdot, ee_pos]` `(7,)` under `observation.state`, then install `accelerate`, `diffusers`, and CUDA PyTorch into `.venv-lerobot` and train compact `DiffusionPolicy` locally with `--trackio.enable=false --policy.push_to_hub=false`.
- **Option 2 (Zero-Schema-Change Baseline Path):** Keep `lerobot_dataset/` unchanged and train a lightweight standalone PyTorch temporal-window BC MLP (`n_obs_steps >= 2` via `LeRobotDataset(..., delta_timestamps=...)`) locally without `lerobot-train` / `diffusers`.
