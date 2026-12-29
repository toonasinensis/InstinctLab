# K04 · T6-Online with LAFAN40 and BONES-SEED

This experiment branch starts at Jin Depth Base v2.0 (`ed6927c`). Its PGMT training
code matches the K04 snapshot. The launcher accepts GPU indices, artifact paths and an
absolute final iteration so it can run without the original workspace or patch files.
Use the depth-base branch for other PGMT motion sets. This branch's terrain task checks
for the full ordered 10,040-clip manifest.

## Recipe

- G1 Newton, 4,096 environments, seed 42, H32, residual critic, T6 GRU with
  the online encoder and 48-frame training windows.
- Choose LAFAN or SEED with probability 0.5 per sampled reset. Within a source,
  select the start using that source's terrain-conditioned table. The ratio is
  independent of clip counts and durations.
- One-meter boxes have weight 0.10. The six LAFAN fall/get-up clips use a
  three-second recovery window after the 2,000-update flat warmup.
- K02 runs on one GPU. K04 resumes K02 at iteration 4,000. The first GPU owns
  simulation, replay, world model, visual updates, logging and checkpoints. The second
  owns H32 imagination, actor, critic, EMA and their optimizer state. Each process
  sees one device. A private NCCL pair exchanges batches and weights on one host.
- The first update runs synchronously and compares local and remote tensors.
  Subsequent policy updates overlap collection and fitting, using the previous
  world-model and vision snapshot. The actor waits for the previous policy update.
  K04 also disables actor recomputation and reuses the reference window.
  The K03 ray-mask modification is absent.

## Dataset

Run from the repository root in the usual Newton / Instinct-RL environment. Use a
Linux host with two available CUDA GPUs, NCCL, `nvidia-smi` and shared `/dev/shm`.
Use the prepared mixed directory directly if available. The following example
names point outside the checkout and can be changed.

```bash
export ARTIFACTS="$HOME/InstinctLab-local"
export LAFAN="$HOME/Datasets/pgmt_lafan_g1"
export SEED="$HOME/Datasets/bones_seed_div10k_prepared"
export MIX="$HOME/Datasets/pgmt_lafan40_seed10k"
```

If starting from prepared sources, run this once. Each source needs
`manifest.json`, `named/<clip>.named.npz` and
`contacts/<clip>.named.npz.contacts.npz`. Keep both sources available because
the combined directory contains symlinks. The script refuses to overwrite its output.

```bash
python scripts/pgmt/prepare_t6_seed.py --lafan "$LAFAN" --seed "$SEED" --output "$MIX"
```

For raw G1 motion NPZs, first use the existing named-motion converter below.
Set `RAW` to the raw tree and `DIV10K` to the PartyMimic
`bones_seed_div10k.txt` list. The raw tree must include
`lafan/run1_subject2.npz` for checking the joint and body order.
Preserve the original list order. The launcher checks the ordered filenames
against the snapshot. The SEED split covers the full div10k selection.

```bash
mkdir -p "$ARTIFACTS/runtime/pgmt/seed"
FILES="$ARTIFACTS/runtime/pgmt/seed/files.txt"
sed -e 's|^g1/csv/||' -e 's|\.csv$|.npz|' "$DIV10K" > "$FILES"
echo "6edd25a1fcaaf73c6d6dccfd82343e8421f8ecb2f371dfbfcaedcd2186c19b10  $FILES" | sha256sum -c -
A=source/instinctlab/instinctlab
PYTHONPATH="$PWD/source/instinctlab:${PYTHONPATH:-}" python "$A/tasks/shadowing/pgmt/ssr_v3/prepare_dataset.py" \
  --source "$RAW" --files "$FILES" --reference-source lafan/run1_subject2.npz \
  --reference-named "$LAFAN/named/run1_subject2.named.npz" \
  --reference-contacts "$LAFAN/contacts/run1_subject2.named.npz.contacts.npz" \
  --urdf "$A/assets/resources/pgmt_g1/urdf/g1/main.urdf" --workers 16 --out "$SEED"
```

Then run the merge command above. The converter's legacy selection text is
descriptive only. The input paths determine the actual motion set.

## Launch

K02 can produce the initial checkpoint if it is unavailable. This example stops
at the handoff. The original long-running single-GPU reference used a target of
1,000,000,000 and saved every 1,000 iterations.

```bash
python scripts/pgmt/train_t6_seed.py --cards 4 --dataset "$MIX" \
  --artifacts "$ARTIFACTS" --max-iterations 4000
```

Set `CKPT` to the path of the resulting `model_4000.pt` or an existing
compatible K02 checkpoint. Add `--dry-run` to validate files and inspect commands
without launching workers. This isolated check covers one synchronous and two
overlapped updates.

```bash
python scripts/pgmt/train_t6_seed.py --cards 5,7 --dataset "$MIX" \
  --artifacts "$ARTIFACTS" --checkpoint "$CKPT" --max-iterations 4003 --validation
```

For the original K04 training budget use the following command. Both GPUs must be
idle. The launcher exits if either is busy. Use the same two-card command with a
later K04 checkpoint to resume, specifying the absolute target iteration.

```bash
python scripts/pgmt/train_t6_seed.py --cards 5,7 --dataset "$MIX" \
  --artifacts "$ARTIFACTS" --checkpoint "$CKPT" --max-iterations 1000000000
```

The launcher prints the run and runtime paths. Inspect `collector.log`,
`learner.log`, the two command JSON files and `pair_parity.json` under the
runtime path. Each parity value contains the maximum absolute difference and
relative L2 error. Check `Pipeline/lag_wm_updates` for the transition from
0 to 1. At save time, the learner sends optimizer and generator state back to
the collector. Simulation state and replay are refilled on resume.

Only the collector writes the formal run under
`$ARTIFACTS/pgmt_jin_lafan/<run>`, with events in `tensorboard/`.
Auxiliary files stay under `$ARTIFACTS/runtime/pgmt/<run>`.
With `--validation`, both workers and all outputs go under
`$ARTIFACTS/validation/pgmt/<run>`. Training data and checkpoints are external.
