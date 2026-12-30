# Single-frame depth policies

This guide covers v1.0. Use `D0-C10-LN` to reproduce the original single-frame
reference. [Depth Base v2.0](TEMPORAL_DEPTH.md) adds a synchronized physical
history to the vision encoder and offers a recurrent variant. The
launcher requires an explicit variant. Existing task IDs keep their previous
normalization and checkpoint contracts.

| Launcher name | Imagined visual observation | Encoder training signal | Inference schema |
| --- | --- | --- | --- |
| D0-B10-LN | Separate predictor | Height187 reconstruction | d0-e0-ln-v1 |
| D0-C10-LN | Raycast | Height187 reconstruction | d0-e0-ln-v1 |
| D0-D10-LN | Raycast | Policy | d0-policy-ln-v1 |
| D0-J10-LN | Raycast | Policy plus Height187 reconstruction | d0-policy-ln-v1 |
| D0-B10 | Separate predictor | Height187 reconstruction | d0-elu-mm-32x48-e0-v2 |
| D0-C10 | Raycast | Height187 reconstruction | d0-elu-mm-32x48-e0-v2 |

### Training and evaluation

Run from the project root in the Newton environment with LAFAN40 and its
contact labels available. Set `PGMT_OUTPUT_ROOT` to your experiment directory.
The following command prints the four-GPU invocation.

```sh
python scripts/pgmt/d0_matrix.py D0-C10-LN --stage preflight --seed 42 --logroot "$PGMT_OUTPUT_ROOT"
```

Fresh runs use [P2-A](README.md#height187-and-d0-execution-options).
Add `--execution-profile base` for the original execution settings.
Append `--execute` to run. Use `--stage long` for 50,000 updates from scratch.
Each worker uses 4,096 environments. The preflight changes terrain early and
checks graph capture, memory headroom and checkpoint creation. Keep preflight
and training runs separate. For direct launch the C task ID is
`Instinct-PGMT-SuperMimicD0C10LN-G1-Newton-v0`. Resume with the matching task,
training contract and full checkpoint. Retain the run's `params` directory.
Replay history is rebuilt on restore. The [evaluation protocol](evaluation/protocol/README.md)
uses EMA weights. Compare checkpoints at the same update on paired starts.

### Deployment

```python
import torch
from instinctlab.tasks.shadowing.pgmt.supermimic.evaluation.policy import load_policy

saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
policy, _ = load_policy(saved, 29, device, "ema")
with torch.inference_mode():
    z = policy.encode(depth, scale=0.001)
    action = policy.act(history_reference, z)
```

- Supply camera depth as a batch of 36 by 64 images with the calibrated
  metres per unit. The default scale is 1 mm. The field of view is 87 by 58
  degrees before cropping. The crop removes 8 columns per side and 2 rows
  at top and bottom. Already cropped 32 by 48 images are accepted. Far range
  is 2.5 m.
- At reset acquire a fresh frame. Refresh the 64-dimensional feature every
  fifth 50 Hz control step per environment and hold it between frames. The
  32-frame visual replay capacity is unrelated to the deployed memory.
- Supply 930 history values followed by 748 reference values at every step.
  The returned action has 29 components. The predictor, geometry targets
  and decoder are training-only.
- LN uses FP32 per-sample LayerNorm over the 64 features without learned
  affine parameters. The loader reads the schema from the checkpoint. B/C
  use the target encoder. D/J select the encoder belonging to the chosen
  actor. Keep old running-statistic weights under their original schemas.

### Gradient boundaries

B/C detach the visual features for policy updates and train the encoder
separately. B also normalizes the predictor output. In C/D/J the renderer
consumes detached poses. The physical dynamics retain their gradients.
D/J backpropagate the policy objective through the CNN, with separate
gradient clipping and optimizers for the CNN and action network.

J accumulates ten replay batches at the same CNN weights and divides the
squared height errors by the global valid cell count. It adds that gradient
with unit weight before clipping and taking one encoder step. Decoder updates
use only reconstruction. B/C perform ten independent visual updates instead.
D versus J isolates the auxiliary objective more closely than C versus J.

Run the focused tests with the project environment and `source/instinctlab`
on the Python path.

```sh
python -m unittest source/instinctlab/test/pgmt/test_{d0,d0_ln,d10,wm_foot_patch}.py
```
