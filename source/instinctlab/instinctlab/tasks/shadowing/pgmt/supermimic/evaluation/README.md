# Native PGMT policy evaluation

The evaluation entry restores the saved training environment and applies only explicit
`EnvironmentOverrides`. The checkpoint selects the original heightscan or depth actor class,
its frozen normalization and raw/EMA weights. No learner or world-model rollout is required.

```bash
python -m instinctlab.tasks.shadowing.pgmt.supermimic.evaluation \
  --task Instinct-PGMT-SSRWalkRun-G1-Newton-v0 \
  --checkpoint /path/to/model_N.pt \
  --env-config /path/to/saved/env.yaml \
  --settings /path/to/evaluation_settings.yaml \
  --output /project-local/validation/pgmt/TIMESTAMP_evaluation \
  --weights raw --contacts
```

Use the actual saved environment file. Resumed runs may keep it under
`params/resume_TIMESTAMP/env.yaml`. Platform geometry, reference sampling, observations,
noise, physics and termination terms remain those of that saved configuration unless
explicitly overridden. Each environment contributes only its first episode, including
the terminal control step. Unfinished episodes are not published as a complete cohort.

## Contact metrics

The optional passive contact collector uses a separate **terrain-filtered** sensor;
self-contact does not count as terrain support. Default loading hysteresis is 5N on/2N off.
Each sole has a rotated 5x3 collision-AABB grid. Its downward rays query the real terrain
mesh, and the configured 9mm terrain margin is subtracted from the measured drop.

- `overhang_percent`: the existing mean percentage of sole samples more than 10cm above
  terrain, among loaded foot frames. Its historical formula is unchanged.
- `edge_support_frame_percent`: percentage of loaded, query-valid foot frames in which
  **at least one** sole sample has a drop greater than 10cm. Feet count separately.
- `edge_landing_percent`: percentage of observed landing events whose initial loaded
  frame meets the same edge criterion; summarized per episode before terrain aggregation.
- `off_platform_edge_support_frame_percent`: the same foot-frame metric while the root
  is outside the training configuration's `off_platform_half_width` threshold.
- `off_platform_time_percent` and `off_platform_support_foot_seconds` retain the exposure
  needed to interpret the off-platform rates. No-contact rates are undefined, not zero.

`contact_trace.npz` preserves force, slip, overhang fraction, nonfoot force, reference
labels, active-episode mask and the off-platform flag. Older 15-field traces remain
analyzable, with off-platform metrics undefined. Sampling remains at the original control
boundary; this does not claim physics-substep impact peaks.

## Paired comparison

```bash
python -m instinctlab.tasks.shadowing.pgmt.supermimic.evaluation.compare_contacts \
  --a /path/to/A_evaluation --b /path/to/B_evaluation \
  --output /project-local/validation/pgmt/TIMESTAMP_comparison
```

For three or more models, supply unique labels and directories instead:

```bash
python -m instinctlab.tasks.shadowing.pgmt.supermimic.evaluation.compare_contacts \
  --group 'A / No SSR' /path/to/A_evaluation \
  --group 'B / Hard SSR' /path/to/B_evaluation \
  --group 'C / Soft SSR' /path/to/C_evaluation \
  --output /project-local/validation/pgmt/TIMESTAMP_comparison
```

The comparison checks initial states, reference/placement observations and metric
configuration for every group, and requires all cohorts to be complete. It produces JSON, CSV, Markdown and
PNG/SVG plots, including per-terrain rates and a common-survival-prefix contact audit.
For each paired initial state, that prefix ends at the earliest episode end among all groups.
The original trace files stay unchanged. Macro results average episodes within each
terrain and then give each terrain equal weight; valid foot-frame counts are also saved.
Tracking errors, failures and episode duration accompany edge rates so reduced exposure
from an early failure is visible.

## Height187 SuperMimic spawn height

New SuperMimic and SuperMimicBaseline runs default to
`env.commands.motion.spawn_height_mode=collision`. Reset uses the commanded pose and
the simulation mesh. It lifts the robot by the largest positive terrain penetration
sampled on the G1 collision surfaces plus 3 cm. The reference, support filter and
termination thresholds are unchanged. Use `legacy` to reproduce the five probes
per link and 7.5 cm margin.

Evaluation inherits the saved environment. YAML without this field uses `legacy`.
To compare existing policies with the new placement, pass `--spawn-height-mode collision`
to `evaluation.protocol run` or set `environment.spawn_height_mode` in the evaluation
settings YAML. Use the same mode for every model in a comparison.
