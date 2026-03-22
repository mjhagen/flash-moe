#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${ROOT_DIR}/metal_infer"
MODELS_DIR="${ROOT_DIR}/models"
MODEL_REPO="${MODEL_REPO:-mlx-community/Qwen3.5-397B-A17B-4bit}"
MODEL_NAME="${MODEL_NAME:-Qwen3.5-397B-A17B-4bit}"
MODEL_DIR="${MODELS_DIR}/${MODEL_NAME}"
PIP_CACHE_DIR="${ROOT_DIR}/.vexp/pip-cache"
PORT="${PORT:-8000}"
SPACE_MONITOR_INTERVAL="${SPACE_MONITOR_INTERVAL:-15}"
PURGEABLE_GIB_ESTIMATE="${PURGEABLE_GIB_ESTIMATE:-0}"
FORCE_PURGEABLE=0
PYTHON_BOOTSTRAP_MODULES=(huggingface_hub numpy)
PACKED_EXPERT_TOTAL_LAYERS=60
STREAM_PREP_FALLBACK_GIB="${STREAM_PREP_FALLBACK_GIB:-220}"
SPACE_HEADROOM_GIB="${SPACE_HEADROOM_GIB:-10}"

if [[ "${MIN_FREE_GIB+x}" == x ]]; then
  MIN_FREE_GIB_IS_EXPLICIT=1
else
  MIN_FREE_GIB_IS_EXPLICIT=0
  MIN_FREE_GIB=0
fi

usage() {
  cat <<EOF
Usage: ./run_qwen_cli.sh [options]

Options:
  --force-purgeable        Continue even if hard free space is below the guard.
  --purgeable-gib N        Add N GiB of manually estimated purgeable space to the guard check.
  --help                   Show this help.

Environment:
  MIN_FREE_GIB             Optional explicit hard free-space guard
  SPACE_MONITOR_INTERVAL   Seconds between disk-space updates, default: 15
  PURGEABLE_GIB_ESTIMATE   Same as --purgeable-gib
  STREAM_PREP_FALLBACK_GIB Fallback peak-extra estimate if streaming planner cannot query sizes
  SPACE_HEADROOM_GIB       Extra headroom added to remaining-work estimate, default: 10
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --force-purgeable)
      FORCE_PURGEABLE=1
      shift
      ;;
    --purgeable-gib)
      PURGEABLE_GIB_ESTIMATE="${2:?missing value for --purgeable-gib}"
      shift 2
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

need_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Missing required command: $1" >&2
    exit 1
  fi
}

stage() {
  echo
  echo "==> $1"
}

format_gib_from_bytes() {
  awk -v bytes="$1" 'BEGIN { printf "%.1f", bytes / 1024 / 1024 / 1024 }'
}

apfs_container_free_bytes() {
  diskutil info -plist /System/Volumes/Data 2>/dev/null | \
    plutil -extract APFSContainerFree raw -o - - 2>/dev/null || true
}

fallback_free_bytes() {
  local kib
  kib="$(df -Pk "${ROOT_DIR}" | awk 'NR==2 {print $4}')"
  awk -v kib="${kib}" 'BEGIN { printf "%.0f", kib * 1024 }'
}

hard_free_bytes() {
  local apfs_free
  apfs_free="$(apfs_container_free_bytes)"
  if [[ -n "${apfs_free}" ]]; then
    printf '%s\n' "${apfs_free}"
  else
    fallback_free_bytes
  fi
}

estimate_bytes_from_gib() {
  awk -v gib="$1" 'BEGIN { printf "%.0f", gib * 1024 * 1024 * 1024 }'
}

add_bytes() {
  awk -v a="$1" -v b="$2" 'BEGIN { printf "%.0f", a + b }'
}

compare_ge() {
  awk -v a="$1" -v b="$2" 'BEGIN { exit !(a >= b) }'
}

count_existing_packed_layers() {
  find "${MODEL_DIR}/packed_experts" -maxdepth 1 -name 'layer_*.bin' 2>/dev/null | wc -l | tr -d ' '
}

count_existing_source_shards() {
  find "${MODEL_DIR}" -maxdepth 1 -name 'model-*-of-*.safetensors' 2>/dev/null | wc -l | tr -d ' '
}

expected_source_shard_count() {
  if [[ ! -f "${MODEL_DIR}/model.safetensors.index.json" ]]; then
    printf '0\n'
    return
  fi

  python3 - "${MODEL_DIR}/model.safetensors.index.json" <<'PY'
import json
import sys

with open(sys.argv[1], 'r', encoding='utf-8') as f:
    data = json.load(f)
print(len({v for v in data.get('weight_map', {}).values() if v.endswith('.safetensors')}))
PY
}

model_download_required() {
  local packed_count source_count expected_count
  packed_count="$(count_existing_packed_layers)"
  if (( packed_count > 0 )); then
    return 1
  fi

  if [[ -f "${MODEL_DIR}/packed_experts/inplace_repack_state.json" ]]; then
    return 1
  fi

  if [[ ! -f "${MODEL_DIR}/model.safetensors.index.json" ]]; then
    return 0
  fi

  source_count="$(count_existing_source_shards)"
  expected_count="$(expected_source_shard_count)"
  if [[ -z "${expected_count}" || "${expected_count}" == "0" ]]; then
    return 1
  fi

  if (( source_count < expected_count )); then
    return 0
  fi

  return 1
}

model_preparation_required() {
  if model_download_required; then
    return 0
  fi

  if [[ ! -f "${RUNTIME_DIR}/model_weights.bin" || ! -f "${RUNTIME_DIR}/model_weights.json" ]]; then
    return 0
  fi

  local layer_count
  layer_count="$(count_existing_packed_layers)"
  if (( layer_count < PACKED_EXPERT_TOTAL_LAYERS )); then
    return 0
  fi

  return 1
}

estimate_stream_prepare_peak_bytes() {
  local tmp_out fallback_bytes
  tmp_out="/tmp/flash_moe_stream_peak.$$"
  fallback_bytes="$(estimate_bytes_from_gib "${STREAM_PREP_FALLBACK_GIB}")"

  if python3 "${ROOT_DIR}/stream_download_and_repack.py" \
      --repo "${MODEL_REPO}" \
      --model-dir "${MODEL_DIR}" \
      --weights-dir "${RUNTIME_DIR}" \
      --print-peak-extra-bytes >"${tmp_out}" 2>/dev/null; then
    tr -d '[:space:]' <"${tmp_out}"
    printf '\n'
    rm -f "${tmp_out}"
    return
  fi

  rm -f "${tmp_out}" 2>/dev/null || true
  printf '%s\n' "${fallback_bytes}"
}

estimate_remaining_work_bytes() {
  local total=0 part=0

  if model_preparation_required; then
    part="$(estimate_stream_prepare_peak_bytes)"
    total="$(add_bytes "${total}" "${part}")"
  fi

  printf '%s\n' "${total}"
}

print_remaining_work_estimate() {
  local layer_count remaining_layers peak_bytes
  echo "    Remaining-work estimate:"
  layer_count="$(count_existing_packed_layers)"
  remaining_layers=$(( PACKED_EXPERT_TOTAL_LAYERS - layer_count ))

  if model_preparation_required; then
    if model_download_required; then
      echo "      Streaming prepare will download missing model shards as needed."
    else
      echo "      Streaming prepare will reuse the current local model workspace."
    fi
    if [[ ! -f "${RUNTIME_DIR}/model_weights.bin" || ! -f "${RUNTIME_DIR}/model_weights.json" ]]; then
      echo "      Non-expert weights still need extraction."
    else
      echo "      Non-expert weights already extracted."
    fi
    if (( remaining_layers > 0 )); then
      echo "      Packed experts remaining: ${remaining_layers}/${PACKED_EXPERT_TOTAL_LAYERS} layers"
    else
      echo "      Packed experts already complete."
    fi
    peak_bytes="$(estimate_stream_prepare_peak_bytes)"
    echo "      Streaming prepare peak extra space from current state: ~$(format_gib_from_bytes "${peak_bytes}") GiB"
  else
    echo "      Model assets already prepared."
  fi
}

print_free_space() {
  local hard_bytes purgeable_bytes effective_bytes
  hard_bytes="$(hard_free_bytes)"
  purgeable_bytes="$(estimate_bytes_from_gib "${PURGEABLE_GIB_ESTIMATE}")"
  effective_bytes="$(add_bytes "${hard_bytes}" "${purgeable_bytes}")"
  echo "    Hard free now: $(format_gib_from_bytes "${hard_bytes}") GiB"
  if compare_ge "${purgeable_bytes}" "1"; then
    echo "    Purgeable estimate: ${PURGEABLE_GIB_ESTIMATE} GiB"
    echo "    Hard free + purgeable estimate: $(format_gib_from_bytes "${effective_bytes}") GiB"
  else
    echo "    Purgeable estimate: unavailable from CLI, using 0 GiB unless you pass --purgeable-gib"
  fi
  echo "    Note: Disk Utility may show a larger 'Available' number because it includes purgeable storage."
}

start_space_monitor() {
  local label="$1"
  (
    while true; do
      local_bytes="$(hard_free_bytes)"
      printf '    [%s] hard free now: %s GiB\n' "${label}" "$(format_gib_from_bytes "${local_bytes}")" >&2
      sleep "${SPACE_MONITOR_INTERVAL}"
    done
  ) &
  SPACE_MONITOR_PID=$!
}

stop_space_monitor() {
  if [[ -n "${SPACE_MONITOR_PID:-}" ]]; then
    kill "${SPACE_MONITOR_PID}" >/dev/null 2>&1 || true
    wait "${SPACE_MONITOR_PID}" 2>/dev/null || true
    unset SPACE_MONITOR_PID
  fi
}

cleanup() {
  stop_space_monitor
  if [[ -n "${SERVER_PID:-}" ]]; then
    kill "${SERVER_PID}" >/dev/null 2>&1 || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
}

trap cleanup EXIT INT TERM

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "This repo is intended to run on macOS with Metal." >&2
  exit 1
fi

need_cmd python3
need_cmd clang
need_cmd make
need_cmd curl

mkdir -p "${MODELS_DIR}" "${ROOT_DIR}/.vexp" "${PIP_CACHE_DIR}"

stage "Ensuring Python bootstrap packages are available"
MISSING_MODULES=()
for module in "${PYTHON_BOOTSTRAP_MODULES[@]}"; do
  if ! python3 -c "import ${module}" >/dev/null 2>&1; then
    MISSING_MODULES+=("${module}")
  fi
done

if (( ${#MISSING_MODULES[@]} > 0 )); then
  echo "    Installing missing modules into the active Python: ${MISSING_MODULES[*]}"
  if python3 -c 'import sys; raise SystemExit(0 if sys.prefix != sys.base_prefix else 1)' >/dev/null 2>&1; then
    PIP_CACHE_DIR="${PIP_CACHE_DIR}" python3 -m pip install -U "${MISSING_MODULES[@]}"
  else
    PIP_CACHE_DIR="${PIP_CACHE_DIR}" python3 -m pip install --user --break-system-packages -U "${MISSING_MODULES[@]}"
  fi
else
  echo "    All required Python bootstrap packages are already available."
fi

stage "Checking free disk space"
HARD_FREE_BYTES="$(hard_free_bytes)"
PURGEABLE_BYTES="$(estimate_bytes_from_gib "${PURGEABLE_GIB_ESTIMATE}")"
EFFECTIVE_FREE_BYTES="$(add_bytes "${HARD_FREE_BYTES}" "${PURGEABLE_BYTES}")"
REMAINING_WORK_BYTES="$(estimate_remaining_work_bytes)"
HEADROOM_BYTES="$(estimate_bytes_from_gib "${SPACE_HEADROOM_GIB}")"
REQUIRED_FREE_BYTES="$(add_bytes "${REMAINING_WORK_BYTES}" "${HEADROOM_BYTES}")"
if (( MIN_FREE_GIB_IS_EXPLICIT == 1 )); then
  MIN_FREE_BYTES="$(estimate_bytes_from_gib "${MIN_FREE_GIB}")"
  if compare_ge "${MIN_FREE_BYTES}" "${REQUIRED_FREE_BYTES}"; then
    REQUIRED_FREE_BYTES="${MIN_FREE_BYTES}"
  fi
fi
print_free_space
print_remaining_work_estimate
echo "    Added headroom: ${SPACE_HEADROOM_GIB} GiB"
echo "    Required free space for remaining work: $(format_gib_from_bytes "${REQUIRED_FREE_BYTES}") GiB"
if (( MIN_FREE_GIB_IS_EXPLICIT == 1 )); then
  echo "    Explicit MIN_FREE_GIB override: ${MIN_FREE_GIB} GiB"
fi
if ! compare_ge "${HARD_FREE_BYTES}" "${REQUIRED_FREE_BYTES}"; then
  if compare_ge "${EFFECTIVE_FREE_BYTES}" "${REQUIRED_FREE_BYTES}"; then
    cat >&2 <<EOF
Warning: hard free space is below the remaining-work estimate, but hard free + purgeable estimate clears it.
Continuing, but macOS purgeable space is not guaranteed to be reclaimed instantly.
EOF
  elif (( FORCE_PURGEABLE == 1 )); then
    cat >&2 <<EOF
Warning: hard free space is below the remaining-work estimate and the configured purgeable estimate does not fully cover the gap.
Continuing anyway because --force-purgeable was set.
EOF
  else
  cat >&2 <<EOF
Warning: only $(format_gib_from_bytes "${HARD_FREE_BYTES}") GiB of hard free APFS space is available, but the remaining work is estimated to need about $(format_gib_from_bytes "${REQUIRED_FREE_BYTES}") GiB.
If you trust purgeable space to cover the gap, either:
  1. pass --purgeable-gib N to include your own estimate in the guard, or
  2. pass --force-purgeable to continue anyway.
EOF
    exit 1
  fi
fi

stage "Building native runtime"
make -C "${RUNTIME_DIR}"
make -C "${RUNTIME_DIR}" chat

if model_preparation_required; then
  if model_download_required; then
    stage "Estimating remote download size"
    python3 - "${MODEL_REPO}" <<'PY'
import sys

try:
    from huggingface_hub import HfApi
except Exception as exc:
    print(f"    Could not query remote size: {exc}")
    raise SystemExit(0)

repo_id = sys.argv[1]
try:
    info = HfApi().model_info(repo_id=repo_id, files_metadata=True)
except Exception as exc:
    print(f"    Could not query remote size: {exc}")
    raise SystemExit(0)

total = 0
known = 0
for sibling in getattr(info, "siblings", []) or []:
    size = getattr(sibling, "size", None)
    if isinstance(size, int):
        total += size
        known += 1

if known:
    print(f"    Repo: {repo_id}")
    print(f"    Files with known size: {known}")
    print(f"    Estimated download size: {total / 1024**3:.1f} GiB")
else:
    print(f"    Repo: {repo_id}")
    print("    Remote size metadata unavailable")
PY
  fi

  stage "Preparing model assets with streaming download + in-place repack"
  print_free_space
  start_space_monitor "prepare"
  STREAM_ARGS=(
    --repo "${MODEL_REPO}"
    --model-dir "${MODEL_DIR}"
    --weights-dir "${RUNTIME_DIR}"
  )
  python3 "${ROOT_DIR}/stream_download_and_repack.py" "${STREAM_ARGS[@]}"
  stop_space_monitor
  print_free_space
else
  stage "Model assets already prepared, skipping download/extract/repack"
fi

if [[ ! -f "${RUNTIME_DIR}/tokenizer.bin" ]]; then
  stage "Exporting tokenizer.bin"
  python3 "${RUNTIME_DIR}/export_tokenizer.py" \
    "${MODEL_DIR}/tokenizer.json" \
    "${RUNTIME_DIR}/tokenizer.bin"
else
  stage "tokenizer.bin already present, skipping export"
fi

if [[ ! -f "${RUNTIME_DIR}/vocab.bin" ]]; then
  stage "Exporting vocab.bin"
  python3 - "${MODEL_DIR}/tokenizer.json" "${RUNTIME_DIR}/vocab.bin" <<'PY'
import json
import struct
import sys

tok_path, out_path = sys.argv[1], sys.argv[2]
with open(tok_path, "r", encoding="utf-8") as f:
    tokenizer = json.load(f)

id_to_token = {}
for token, token_id in tokenizer["model"]["vocab"].items():
    id_to_token[token_id] = token
for item in tokenizer.get("added_tokens", []):
    id_to_token[item["id"]] = item["content"]

max_id = max(id_to_token)
num_entries = max_id + 1

with open(out_path, "wb") as f:
    f.write(struct.pack("<I", num_entries))
    f.write(struct.pack("<I", max_id))
    for idx in range(num_entries):
        payload = id_to_token.get(idx, "").encode("utf-8")
        f.write(struct.pack("<H", len(payload)))
        f.write(payload)

print(f"Wrote {out_path} with {num_entries} entries")
PY
else
  stage "vocab.bin already present, skipping export"
fi

stage "Starting local inference server on port ${PORT}"
SERVER_LOG="${ROOT_DIR}/.vexp/infer-server.log"
(
  cd "${ROOT_DIR}"
  exec ./metal_infer/infer \
    --model "${MODEL_DIR}" \
    --weights "${RUNTIME_DIR}/model_weights.bin" \
    --manifest "${RUNTIME_DIR}/model_weights.json" \
    --vocab "${RUNTIME_DIR}/vocab.bin" \
    --serve "${PORT}" \
    >"${SERVER_LOG}" 2>&1
) &
SERVER_PID=$!

stage "Waiting for server health check"
for _ in $(seq 1 180); do
  if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

if ! curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  echo "Server failed to start cleanly. See ${SERVER_LOG}." >&2
  exit 1
fi

stage "Launching chat client"
cd "${ROOT_DIR}"
./metal_infer/chat --port "${PORT}"
