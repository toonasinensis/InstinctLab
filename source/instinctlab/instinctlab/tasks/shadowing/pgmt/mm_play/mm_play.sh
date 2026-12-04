#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "$here/../../../../../../.." && pwd)"
local_dir="${PGMT_LOCAL_DIR:-${repo_dir}-local}"
if [[ -z "${PGMT_LOCAL_DIR:-}" && ! -d "$local_dir" ]] &&
  git_common_dir="$(git -C "$repo_dir" rev-parse --path-format=absolute --git-common-dir 2>/dev/null)" &&
  [[ -d "${git_common_dir%/*}-local" ]]; then
  local_dir="${git_common_dir%/*}-local"
fi
bfm_dir="${TARS_BFM_DIR:-$HOME/AWE/tars_bfm}"
sdk="${MM_CORE_SDK:-$bfm_dir/active_adaptation/mm_online/third_party/mm_core_sdk}"
python="${PGMT_MUJOCO_PYTHON:-$local_dir/envs/t3_smoke/.venv/bin/python}"
if [[ ! -x "$python" && -z "${PGMT_MUJOCO_PYTHON:-}" ]]; then
  python=python3
fi
export PYTHONPATH="$repo_dir/source/instinctlab${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PGMT_LOCAL_DIR="$local_dir"
export MM_PACKAGE="${MM_PACKAGE:-$bfm_dir/dataset/mm_online/mmrp-1f61305125736dd4}"

if [[ $# == 0 ]]; then
  exec "$python" "$here/mm_play.py" --help
fi
library_arg=false
for arg in "$@"; do
  if [[ "$arg" == --help || "$arg" == -h ]]; then
    exec "$python" "$here/mm_play.py" --help
  fi
  if [[ "$arg" == --mm-library || "$arg" == --mm-library=* ]]; then
    library_arg=true
  fi
done

if [[ -z "${MM_PLAY_LIBRARY:-}" && "$library_arg" == false ]]; then
  output_dir="$local_dir/mm_play"
  archive="$sdk/lib/x86_64-linux-gnu/libmmr_core.a"
  header="$sdk/include/mmr/mmr.h"
  if [[ ! -r "$archive" || ! -r "$header" ]]; then
    printf 'Set MM_CORE_SDK to the tars_bfm mm_core_sdk directory.\n' >&2
    exit 1
  fi
  mkdir -p "$output_dir"
  fingerprint="$(sha256sum "$here/live_mm.cpp" "$archive" "$header" | sha256sum | cut -c 1-16)"
  library="$output_dir/libmm_play-$fingerprint.so"
  if [[ ! -e "$library" ]]; then
    temporary="$(mktemp "$output_dir/.libmm_play.XXXXXX")"
    trap 'rm -f "$temporary"' EXIT
    "${CXX:-g++}" -std=c++17 -O2 -fPIC -shared -Wall -Wextra -I"$sdk/include" \
      "$here/live_mm.cpp" "$archive" -static-libstdc++ -static-libgcc -pthread \
      -Wl,--exclude-libs,ALL -o "$temporary"
    mv -f "$temporary" "$library"
  fi
  export MM_PLAY_LIBRARY="$library"
fi

exec "$python" -u -m instinctlab.tasks.shadowing.pgmt.mm_play.mm_play "$@"
