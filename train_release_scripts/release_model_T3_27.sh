#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"

local_dir="${project_dir%/*}/InstinctLab-local"
export PGMT_MM_PACKETS="${PGMT_MM_PACKETS:-$local_dir/datasets/mm_landing_turn35_stock_20261205}"
checkpoint="${PGMT_T3_27_INIT_CHECKPOINT:-$local_dir/logs/t3_27_pgmt_supermimic/20261207_181308_20261207181232_T3_27_4096_group1_4090_flatmoves_outer30cm_noactnoise_zoffset3m_init7000_xpgmt_20/model_10000.pt}"
if [[ ! -f "$checkpoint" || ! -r "$checkpoint" ]]; then
    printf 'Cannot read T3_27 initialization checkpoint: %s\n' "$checkpoint" >&2
    exit 1
fi
if [[ ! -f "$PGMT_MM_PACKETS/manifest.json" || ! -r "$PGMT_MM_PACKETS/manifest.json" ]]; then
    printf 'Cannot read T3_27 offline MM manifest: %s\n' "$PGMT_MM_PACKETS/manifest.json" >&2
    exit 1
fi

activate_training="$local_dir/envs/pgmt_training/activate-training.sh"
if [[ -z "${INSTINCTLAB_PYTHON:-}" && -r "$activate_training" ]]; then
    source "$activate_training"
fi

visible_devices="${CUDA_VISIBLE_DEVICES-0}"
export CUDA_VISIBLE_DEVICES="${visible_devices%%,*}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export PYTHONPATH="$project_dir/source/instinctlab${PYTHONPATH:+:$PYTHONPATH}"
unset LOCAL_RANK

run_name="${PGMT_TRAIN_RUN_NAME:-$(basename -- "${BASH_SOURCE[0]}" .sh)}"
log_dir_name="$(TZ=CST-8 date +%Y%m%d_%H%M%S)_${run_name}_$$"
log_root="${LOGROOT:-$local_dir/logs/t3_27_pgmt_supermimic}"
mkdir -p -- "$log_root/$log_dir_name"

"${INSTINCTLAB_PYTHON:-python}" -u scripts/instinct_rl/train.py \
    --task Instinct-PGMT-SuperMimic-T3_27-Newton-OfflineMM-TurnFootTracking-PDGains-v0 \
    --num_envs 4096 --device cuda:0 --viz none \
    --max_iterations "${MAX_ITERATIONS:-30000}" --seed "${SEED:-42}" \
    --run_name "$run_name" --logroot "$log_root" --log_dir_name "$log_dir_name" \
    "agent.initialize_checkpoint=$checkpoint" \
    env.sim.physics.load_visual_shapes=false \
    agent.supermimic.collection.action_noise=0.0 \
    env.commands.motion.velocity_correction_gain=1.0 \
    agent.horizontal_push.max_delta_speed=1.0 \
    agent.actor_height_scan_hz=10 \
    agent.actor_height_scan_flat_zero_probability=0.5 \
    agent.actor_elevation_map.enabled=true \
    agent.actor_elevation_map.vertical_offset_m=3.0 \
    agent.actor_elevation_map.vertical_noise_m=0.03 \
    agent.actor_elevation_map.roll_pitch_tilt_m=0.03 \
    agent.actor_elevation_map.yaw_rotation_rad=0.2 \
    agent.actor_elevation_map.repeat_probability=0.2 \
    agent.actor_elevation_map.flat_turn_noise_m=0.30 \
    agent.actor_elevation_map.flat_turn_noise_probability=0.5 \
    agent.actor_elevation_map.other_flat_episode_probability=0.5 \
    agent.progress_reward.enabled=true \
    env.commands.motion.flat_standing_tracking_std_scale=0.75 \
    env.commands.motion.relax_only_leg_pitch=true \
    env.commands.motion.align_lower_std_on_flat_or_standing=true \
    env.commands.motion.foothold_adaptation=false \
    env.commands.motion.curriculum_motion_end_min_s=null \
    env.rewards.lower.position.weight=1.0 \
    env.rewards.lower.position.params.std=0.45 \
    env.rewards.lower.orientation.weight=1.0 \
    env.rewards.lower.orientation.params.std=0.6 \
    env.rewards.lower.linear_velocity.weight=0.5 \
    env.rewards.lower.linear_velocity.params.std=1.5 \
    env.rewards.lower.angular_velocity.weight=0.5 \
    env.rewards.lower.angular_velocity.params.std=4.71 \
    env.rewards.lower.joint_position.weight=1.0 \
    env.rewards.lower.joint_position.params.std=0.75 \
    env.rewards.lower.joint_velocity.weight=0.5 \
    env.rewards.lower.joint_velocity.params.std=7.5 \
    2>&1 | tee "$log_root/$log_dir_name/console.log"
