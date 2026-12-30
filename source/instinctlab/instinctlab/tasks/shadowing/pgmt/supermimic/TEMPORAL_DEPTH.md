# Depth Base v2.0

Use **T1-EMA** for the single-frame baseline and **T6-Online** for the
recurrent baseline. All four recipes use the same physical history at exposure,
actor interface, raycast imagination and independent Height187 reconstruction.
The launcher uses uppercase names.

| Launcher | Role | Visual input or state | Encoder replay | Encoder weights |
| --- | --- | --- | --- | --- |
| `T1-EMA` | Main, single frame | Current frame | 32 | `ema` |
| `T6-ONLINE` | Main, temporal | GRU, 64 hidden units | 48 | `online` |
| `T6-EMA` | Control for recurrence and weight source | GRU, 64 hidden units | 48 | `ema` |
| `T4-ONLINE` | Control for memory architecture | Sparse stack at lags 0, 1, 2, 5, 10 and 20 | 52 | `online` |

Lags and replay capacities count 10 Hz camera exposures. T6 reserves 16
prefix slots and T4 reserves 20 in addition to the 32 eligible target frames.
T0 omits physical input to the encoder. Other variants remain available for
ablations. For [v1.0](SINGLE_FRAME_DEPTH.md) use the original task and schema.

## Choosing a comparison

- Compare T1-EMA with T6-EMA to hold the encoder source fixed. Comparing
  the two main recipes changes both recurrence and encoder source.
- Compare T6-Online with T6-EMA to measure the combined effect of encoder
  source during training and evaluation. Compare T4-Online with T6-Online
  for sparse history versus recurrent state.
- Use the same training seed, checkpoint step, starts and evaluation noise.
  Keep the chosen base fixed when evaluating a downstream change.

The following reference scores identify the release recipes at 50,000
updates. Each row averages training seeds 42 and 43, evaluated with seed 42.
NR uses v1.3 ten-second normalized return (100 × cumulative reward / 125),
with square-root category weights. Completion uses separate full-motion
trials. The L9 subset contains 640 of the 4,160 full-motion trials per run.

| Recipe | S1 NR | S2 NR | HS NR | Completion | L9 completion |
| --- | ---: | ---: | ---: | ---: | ---: |
| T1-EMA | 92.150 | 89.681 | 87.245 | 83.08% | 57.42% |
| T6-Online | 92.091 | 89.634 | 87.222 | 84.28% | 58.28% |
| T6-EMA | 92.127 | 89.633 | 87.209 | 83.19% | 56.02% |
| T4-Online | 92.117 | 89.678 | 87.317 | 83.97% | 60.70% |

T6-Online led full-motion completion. T4-Online led difficult-stair NR
and L9 completion. The T6-EMA advantage over T1-EMA on L9 at 40k reversed
at 50k. Two training seeds give limited evidence for a general memory gain.

## Reproducing a run

In the Newton environment with LAFAN40 and contact labels, set
`PGMT_OUTPUT_ROOT` to a fresh experiment directory. From the repository root
these commands print the launch configuration. Append `--execute` to run one.

```sh
python scripts/pgmt/d0_matrix.py T1-EMA --stage preflight --seed 42 --logroot "$PGMT_OUTPUT_ROOT"
python scripts/pgmt/d0_matrix.py T6-ONLINE --stage long --seed 42 --logroot "$PGMT_OUTPUT_ROOT"
```

Use the same stage and seed across recipes. The preflight changes the
curriculum early and runs 60 updates. The long recipe uses four ranks, 4096
environments per rank and 50,000 updates from scratch. The launcher sets the
architecture, source and replay capacity for
`Instinct-PGMT-SuperMimicD0Temporal-G1-Newton-v0`. Preserve these overrides
when launching directly. Save the full checkpoint and its `params` directory.
Resume with the same contract and rank count. Replay and live recurrent state
start cold on resume.

## Execution profiles

New runs default to `p2a` on both clusters. Select `--execution-profile p1`
for P0 and P1 only. To reproduce the release settings with WM recomputation
use `--execution-profile base`. All three retain the compact foot raster.
The [old cluster names](README.md#height187-and-d0-execution-options)
still work. The launcher keeps the original directory name for `base` and
appends the selected profile for optimized runs.

Fresh P2-A runs of T1-EMA (32 frames), T4-ONLINE (52 frames) and T6-ONLINE
(48 frames) share the previous action with the raw last-action observation
and keep only the reward history needed for logging. The replay still holds
500 steps per environment. Full replay diagnostics or a transformed last-action
observation disable automatic deduplication.
Survival runs on an auxiliary CUDA stream alongside the actor. This overlap
uses some of the memory saved by deduplication. Other Depth recipes and
the `base` and `p1` launcher profiles keep single-stream survival.

| P2-A comparison | Extra launcher options |
| --- | --- |
| Previous P2-A launch settings | `--no-deduplicate-replay --single-stream` |
| Replay deduplication only | `--deduplicate-replay --single-stream` |
| Concurrent survival only | `--no-deduplicate-replay --no-single-stream` |
| Both | `--deduplicate-replay --no-single-stream` |

Use a different log root for each comparison. The stream and replay switches
do not change the run directory name.

```sh
python scripts/pgmt/d0_matrix.py T1-EMA --stage preflight --seed 42 --logroot "$PGMT_OUTPUT_ROOT"
python scripts/pgmt/d0_matrix.py T6-ONLINE --stage preflight --seed 42 --logroot "$PGMT_OUTPUT_ROOT" --execution-profile base
```

With `--resume-preflight /path/to/train/model_60.pt`, omit the profile to
inherit the saved execution flags, replay mode, survival stream and foot raster. The launcher uses a
separate `-resume` output directory. Keep the checkpoint's `params` directory.

Append `--execute` to train. The original frame capacities, 10 Hz camera,
encoder source, BPTT horizon and update counts are unchanged. The visual
optimizer owns a separate graph pool. Only fixed-size actor inference is
captured during collection, after the camera and recurrent state have advanced.
The optimized profiles use BF16 hidden layers and reduce world-model gradients
in BF16. Rounding can change individual trajectories. Resume checkpoints with
the same precision, depth configuration and foot raster used to create them.
Use `--recompute` to save activation memory without reducing the training batch.

## Training boundary

- At each 10 Hz exposure use the current physical observation before selecting
  an action. Refresh on episode start and every five 50 Hz control steps.
- Train the visual encoder and decoder on valid Height187 targets. The
  packed sampler uses eight supervised positions per sequence. T6 reconstructs
  the initial hidden state from up to 16 preceding exposures without gradients.
  A reset inside the supervised span clears memory before processing its first
  image. Episode IDs separate histories across ring wrap and resets.
- Collection and imagined rollouts use the same encoder source. T1 caches the
  visual output. T6 stores the **pre-LayerNorm** hidden state in the same 64
  FP16 replay slots and normalizes it for the actor. Imagined exposures
  raycast from predicted poses. The detached visual path leaves physical BPTT
  intact. The 500-step physics replay and 32-step policy rollout use control
  steps. Neither defines the deployed GRU memory length.
- The camera and physical history are sufficient for encoding. Height187,
  terrain geometry, decoder and world model stay on the training side.

## Evaluation and external camera

Use the [evaluation protocol](evaluation/protocol/README.md) with
`--actor-weights ema` for all four recipes. Pass `--encoder-weights online`
for T6-Online and T4-Online. Pass `--encoder-weights ema` for T1-EMA and
T6-EMA. The CLI defaults to EMA for both switches. Evaluate checkpoints
with different encoder sources in separate invocations. For deployment,
read the source from the training contract and load the fixed weights once.

```python
import torch
from instinctlab.tasks.shadowing.pgmt.supermimic.evaluation.policy import load_policy

saved = torch.load(path, map_location="cpu", weights_only=True)
contract = saved["supermimic"]["contract"]
assert contract["depth_schema"] == "temporal-e0-ln-v2"
policy, _ = load_policy(saved, 29, device, "ema", encoder_weights=contract["depth"]["source"])
policy.initialize(batch_size, device)

@torch.inference_mode()
def control(obs, reset_ids, exposure_ids, depth, scale=0.001):
    policy.reset(reset_ids)
    if len(exposure_ids):
        policy.expose(depth, obs[exposure_ids, :930], ids=exposure_ids, scale=scale)
    return policy.act(obs[:, :1678], policy.held.float())
```

- Use device-local tensors. Pass empty index tensors when no rows reset or
  refresh. Include reset rows in the first exposure. Use `policy.reset()`
  to clear all environments. Reinitialize for a different batch size.
- Supply only fresh camera rows in index order. The nominal full image has
  87° × 58° FOV and shape `[N, 36, 64]`. The loader removes two rows at each
  edge and eight columns on each side. Already cropped `[N, 32, 48]` is valid.
  Supply Z16 and metres per unit or int16 millimetres bounded to 0–2500.
  Zero denotes invalid depth. All-invalid images hold the last output and
  GRU state. Never re-feed a stale frame as a new exposure.
- Preserve PGMT observation packing. The first 930 values contain ten
  93-dimensional controller samples packed by term (3, 3, 29, 29, 29).
  The encoder selects the last five samples, oldest first. The next 748
  values contain the reference. Each control call returns 29 actions.
