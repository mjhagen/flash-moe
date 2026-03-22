#!/usr/bin/env python3
"""Stream-download Qwen shards and repack experts in-place as layers become unblocked.

V1 goals:
- Download required repo metadata first.
- Download all shards needed for non-expert extraction, then run extract_weights.py.
- Download remaining safetensor shards sequentially.
- As soon as a layer has all of its source shards locally, repack it immediately.
- After non-expert extraction, delete any safetensor shard that is no longer needed by
  any unfinished target layer.
- Resume safely from existing local files and packed layers.

This is intended for low-disk-space machines where keeping the full raw model and the
full packed layout on disk at once is undesirable.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

WEIGHTS_EXTRACT_ESTIMATE_BYTES = 6 * 1024 ** 3

from repack_experts import LAYER_SIZE, NUM_LAYERS, load_index, parse_layers, write_layout
from repack_experts_inplace import (
    build_layer_files,
    check_weights_manifest,
    component_sizes_match,
    delete_shard,
    detect_completed_layers,
    gib_str,
    repack_one_layer,
    weights_ready,
)


ESSENTIAL_METADATA_FILES = [
    ".gitattributes",
    "README.md",
    "model.safetensors.index.json",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
]

EXPERT_PATTERN = re.compile(r"\.switch_mlp\.(gate_proj|up_proj|down_proj)\.(weight|scales|biases)$")
VISION_PATTERN = re.compile(r"^(vision_tower|model\.visual)")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def hard_free_bytes(path: Path) -> int:
    import os

    info = os.statvfs(path)
    return info.f_bavail * info.f_frsize


def download_hf_file(repo_id: str, filename: str, local_dir: Path) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:
        raise RuntimeError(f"huggingface_hub is required: {exc}") from exc

    local_dir.mkdir(parents=True, exist_ok=True)
    path = local_dir / filename
    if path.exists():
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    kwargs = {
        "repo_id": repo_id,
        "filename": filename,
        "repo_type": "model",
        "local_dir": str(local_dir),
    }
    try:
        out = hf_hub_download(local_dir_use_symlinks=False, **kwargs)
    except TypeError:
        out = hf_hub_download(**kwargs)
    elapsed = time.monotonic() - t0
    size = Path(out).stat().st_size if Path(out).exists() else 0
    print(f"  downloaded {filename} ({gib_str(size)} in {elapsed:.1f}s)")
    return Path(out)


def ensure_metadata(repo_id: str, model_dir: Path, allow_network: bool) -> None:
    for filename in ESSENTIAL_METADATA_FILES:
        local_path = model_dir / filename
        if local_path.exists():
            continue
        if not allow_network:
            if filename == "model.safetensors.index.json":
                raise FileNotFoundError(f"Missing required metadata file: {local_path}")
            continue
        try:
            download_hf_file(repo_id, filename, model_dir)
        except Exception as exc:
            # Some metadata files are optional across repos; only the index is mandatory.
            if filename == "model.safetensors.index.json":
                raise
            print(f"  metadata skip {filename}: {exc}")


def load_weight_index(model_dir: Path) -> Dict[str, str]:
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Missing {index_path}")
    with open(index_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["weight_map"]


def compute_nonexpert_shards(weight_map: Dict[str, str]) -> Set[str]:
    shards: Set[str] = set()
    for tensor_name, filename in weight_map.items():
        if not filename.endswith(".safetensors"):
            continue
        if VISION_PATTERN.match(tensor_name):
            continue
        if EXPERT_PATTERN.search(tensor_name):
            continue
        shards.add(filename)
    return shards


def all_safetensor_shards(weight_map: Dict[str, str]) -> Set[str]:
    return {filename for filename in weight_map.values() if filename.endswith(".safetensors")}


def existing_local_shards(model_dir: Path, shard_files: Iterable[str]) -> Set[str]:
    return {fname for fname in shard_files if (model_dir / fname).exists()}


def load_remote_file_sizes(repo_id: str) -> Dict[str, int]:
    try:
        from huggingface_hub import HfApi
    except Exception as exc:
        raise RuntimeError(f"huggingface_hub is required for remote size lookup: {exc}") from exc

    info = HfApi().model_info(repo_id=repo_id, files_metadata=True)
    sizes: Dict[str, int] = {}
    for sibling in getattr(info, "siblings", []) or []:
        filename = getattr(sibling, "rfilename", None) or getattr(sibling, "path", None)
        size = getattr(sibling, "size", None)
        if filename and isinstance(size, int):
            sizes[filename] = size
    return sizes


def resolve_file_sizes(repo_id: str, model_dir: Path, filenames: Iterable[str]) -> Dict[str, int]:
    names = sorted(set(filenames))
    sizes: Dict[str, int] = {}
    missing: List[str] = []
    for filename in names:
        local_path = model_dir / filename
        if local_path.exists():
            sizes[filename] = local_path.stat().st_size
        else:
            missing.append(filename)

    if missing:
        remote_sizes = load_remote_file_sizes(repo_id)
        unresolved = [fname for fname in missing if fname not in remote_sizes]
        if unresolved:
            raise RuntimeError(f"Remote size metadata unavailable for {len(unresolved)} files")
        for filename in missing:
            sizes[filename] = remote_sizes[filename]

    return sizes


def layer_is_ready(layer_idx: int, layer_files: Dict[int, List[str]], local_shards: Set[str]) -> bool:
    return all(filename in local_shards for filename in layer_files.get(layer_idx, []))


def choose_next_shard_from_local(
    local_shards: Set[str],
    target_layers: List[int],
    completed_layers: Set[int],
    layer_files: Dict[int, List[str]],
    remaining_layers_by_file: Dict[str, Set[int]],
) -> str | None:
    missing_needed = [
        fname for fname, layers in remaining_layers_by_file.items()
        if layers and fname not in local_shards
    ]
    if not missing_needed:
        return None

    earliest_layer = min(layer for layer in target_layers if layer not in completed_layers)
    earliest_missing = [
        fname for fname in layer_files.get(earliest_layer, [])
        if fname not in local_shards
    ]
    candidates = earliest_missing if earliest_missing else missing_needed

    def shard_key(fname: str) -> Tuple[int, int, int, str]:
        layers = sorted(remaining_layers_by_file.get(fname, []))
        touches_earliest = 0 if earliest_layer in layers else 1
        last_needed = layers[-1] if layers else NUM_LAYERS + 999
        reuse = -len(layers)
        return (touches_earliest, last_needed, reuse, fname)

    return min(candidates, key=shard_key)


def estimate_peak_extra_bytes(
    repo_id: str,
    model_dir: Path,
    weights_dir: Path,
    requested_layers: List[int],
    all_shards: List[str],
    nonexpert_shards: List[str],
    layer_files: Dict[int, List[str]],
    completed_layers: Set[int],
    delete_source_shards: bool,
) -> int:
    file_sizes = resolve_file_sizes(repo_id, model_dir, all_shards)
    local_shards = existing_local_shards(model_dir, all_shards)
    completed = set(completed_layers)
    remaining_layers_by_file = build_remaining_layers_by_file(all_shards, requested_layers, completed, layer_files)
    weights_done, weights_bin, _weights_json = weights_ready(weights_dir)

    current_delta = 0
    peak_delta = 0

    def note_delta(delta: int) -> None:
        nonlocal current_delta, peak_delta
        current_delta += delta
        if current_delta > peak_delta:
            peak_delta = current_delta

    def simulate_ready_packs(can_reclaim: bool) -> None:
        while True:
            next_ready = None
            for layer_idx in requested_layers:
                if layer_idx in completed:
                    continue
                if layer_is_ready(layer_idx, layer_files, local_shards):
                    next_ready = layer_idx
                    break
            if next_ready is None:
                break

            note_delta(LAYER_SIZE)
            completed.add(next_ready)
            for filename in layer_files.get(next_ready, []):
                remaining_layers_by_file.setdefault(filename, set()).discard(next_ready)

            if can_reclaim and delete_source_shards:
                for filename in sorted(list(local_shards)):
                    if remaining_layers_by_file.get(filename):
                        continue
                    local_shards.discard(filename)
                    note_delta(-file_sizes[filename])

    if not weights_done:
        missing_nonexpert = [fname for fname in nonexpert_shards if fname not in local_shards]
        while missing_nonexpert:
            next_shard = choose_next_shard_from_local(local_shards, requested_layers, completed, layer_files, remaining_layers_by_file)
            if next_shard is None or next_shard not in missing_nonexpert:
                next_shard = min(missing_nonexpert)
            local_shards.add(next_shard)
            note_delta(file_sizes[next_shard])
            simulate_ready_packs(False)
            missing_nonexpert = [fname for fname in nonexpert_shards if fname not in local_shards]

        weights_size = weights_bin.stat().st_size if weights_bin.exists() else WEIGHTS_EXTRACT_ESTIMATE_BYTES
        note_delta(weights_size)
        weights_done = True

        if delete_source_shards:
            for filename in sorted(list(local_shards)):
                if remaining_layers_by_file.get(filename):
                    continue
                local_shards.discard(filename)
                note_delta(-file_sizes[filename])

    simulate_ready_packs(weights_done)

    while True:
        remaining = [layer for layer in requested_layers if layer not in completed]
        if not remaining:
            break
        next_shard = choose_next_shard_from_local(local_shards, requested_layers, completed, layer_files, remaining_layers_by_file)
        if next_shard is None:
            break
        local_shards.add(next_shard)
        note_delta(file_sizes[next_shard])
        simulate_ready_packs(weights_done)

    return max(0, peak_delta)


def build_remaining_layers_by_file(
    all_shards: Iterable[str],
    target_layers: List[int],
    completed_layers: Set[int],
    layer_files: Dict[int, List[str]],
) -> Dict[str, Set[int]]:
    remaining = {fname: set() for fname in all_shards}
    for layer_idx in target_layers:
        if layer_idx in completed_layers:
            continue
        for filename in layer_files.get(layer_idx, []):
            remaining.setdefault(filename, set()).add(layer_idx)
    return remaining


def write_stream_state(
    state_path: Path,
    repo_id: str,
    model_dir: Path,
    weights_dir: Path,
    target_layers: List[int],
    completed_layers: Set[int],
    remaining_layers_by_file: Dict[str, Set[int]],
    weights_done: bool,
    deleted_shards: List[str],
    phase: str,
) -> None:
    local_shards = sorted(
        fname for fname in remaining_layers_by_file.keys() if (model_dir / fname).exists()
    )
    state = {
        "mode": "stream_download_and_repack_v1",
        "updated_at": utc_now(),
        "repo_id": repo_id,
        "model_dir": str(model_dir),
        "weights_dir": str(weights_dir),
        "phase": phase,
        "target_layers": target_layers,
        "completed_layers": sorted(completed_layers),
        "weights_ready": weights_done,
        "local_shards": local_shards,
        "deleted_shards": sorted(set(deleted_shards)),
        "remaining_layers_by_file": {
            fname: sorted(layers) for fname, layers in remaining_layers_by_file.items() if layers
        },
    }
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
        f.write("\n")


def run_extract_weights(script_dir: Path, model_dir: Path, weights_dir: Path) -> None:
    cmd = [
        sys.executable,
        str(script_dir / "metal_infer" / "extract_weights.py"),
        "--model",
        str(model_dir),
        "--output",
        str(weights_dir),
    ]
    print("Running extract_weights.py ...")
    subprocess.run(cmd, check=True)


def reclaim_unused_local_shards(
    model_dir: Path,
    remaining_layers_by_file: Dict[str, Set[int]],
    deleted_shards: List[str],
) -> int:
    reclaimed = 0
    for filename in sorted(remaining_layers_by_file.keys()):
        if remaining_layers_by_file[filename]:
            continue
        path = model_dir / filename
        if not path.exists():
            continue
        freed = delete_shard(model_dir, filename)
        if freed:
            deleted_shards.append(filename)
            reclaimed += freed
            print(f"  reclaimed {filename} ({gib_str(freed)})")
    return reclaimed


def drain_ready_layers(
    expert_reads: Dict[str, dict],
    model_dir: Path,
    output_dir: Path,
    target_layers: List[int],
    layer_files: Dict[int, List[str]],
    completed_layers: Set[int],
    remaining_layers_by_file: Dict[str, Set[int]],
    delete_source_shards: bool,
    deleted_shards: List[str],
) -> Tuple[int, int]:
    packed = 0
    reclaimed = 0
    while True:
        next_ready = None
        for layer_idx in target_layers:
            if layer_idx in completed_layers:
                continue
            if all((model_dir / filename).exists() for filename in layer_files.get(layer_idx, [])):
                next_ready = layer_idx
                break

        if next_ready is None:
            break

        print(f"Packing newly-unblocked layer {next_ready:02d} ...")
        bytes_written, elapsed = repack_one_layer(next_ready, expert_reads, model_dir, output_dir)
        throughput = bytes_written / elapsed / (1024 ** 3) if elapsed > 0 else float("inf")
        print(
            f"  packed layer {next_ready:02d}: {gib_str(bytes_written)} in {elapsed:.1f}s "
            f"({throughput:.2f} GiB/s)"
        )
        completed_layers.add(next_ready)
        packed += 1

        for filename in layer_files.get(next_ready, []):
            remaining_layers_by_file.setdefault(filename, set()).discard(next_ready)

        if delete_source_shards:
            reclaimed += reclaim_unused_local_shards(model_dir, remaining_layers_by_file, deleted_shards)

    return packed, reclaimed


def choose_next_shard(
    model_dir: Path,
    target_layers: List[int],
    completed_layers: Set[int],
    layer_files: Dict[int, List[str]],
    remaining_layers_by_file: Dict[str, Set[int]],
) -> str | None:
    local_shards = existing_local_shards(model_dir, remaining_layers_by_file.keys())
    return choose_next_shard_from_local(
        local_shards, target_layers, completed_layers, layer_files, remaining_layers_by_file
    )


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Stream-download + in-place repack orchestrator (v1)")
    parser.add_argument("--repo", default="mlx-community/Qwen3.5-397B-A17B-4bit",
                        help="Hugging Face model repo")
    parser.add_argument("--index", default=str(script_dir / "expert_index.json"),
                        help="Path to expert_index.json")
    parser.add_argument("--model-dir", default=str(script_dir / "models" / "Qwen3.5-397B-A17B-4bit"),
                        help="Local model directory")
    parser.add_argument("--weights-dir", default=str(script_dir / "metal_infer"),
                        help="Directory containing / receiving model_weights.bin/json")
    parser.add_argument("--layers", default="all",
                        help='Layer spec: "all", "0-4", "0,5,10"')
    parser.add_argument("--keep-source-shards", action="store_true",
                        help="Do not delete source safetensor shards after they become unnecessary")
    parser.add_argument("--plan-only", action="store_true",
                        help="Print current streaming/repack plan and exit")
    parser.add_argument("--print-peak-extra-bytes", action="store_true",
                        help="Print only the estimated peak extra bytes needed from the current state and exit")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    model_dir = Path(args.model_dir).expanduser().resolve()
    weights_dir = Path(args.weights_dir).expanduser().resolve()
    output_dir = model_dir / "packed_experts"
    state_path = output_dir / "stream_download_state.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)

    expert_reads, model_path_from_index = load_index(args.index)
    _ = model_path_from_index
    if not component_sizes_match(expert_reads):
        print("ABORTING: component size mismatch", file=sys.stderr)
        return 1

    requested_layers = parse_layers(args.layers)

    quiet_peak_only = args.print_peak_extra_bytes

    if not quiet_peak_only:
        print("Ensuring model metadata is present ...")
    ensure_metadata(args.repo, model_dir, allow_network=not args.plan_only)

    weight_map = load_weight_index(model_dir)
    all_shards = sorted(all_safetensor_shards(weight_map))
    nonexpert_shards = sorted(compute_nonexpert_shards(weight_map))
    layer_files = build_layer_files(expert_reads)
    completed_layers = set(detect_completed_layers(output_dir))
    target_layers = [layer for layer in requested_layers if layer not in completed_layers]
    remaining_layers_by_file = build_remaining_layers_by_file(
        all_shards, requested_layers, completed_layers, layer_files
    )
    ready_weights, weights_bin, weights_json = weights_ready(weights_dir)
    deleted_shards: List[str] = []

    if args.print_peak_extra_bytes:
        peak_extra = estimate_peak_extra_bytes(
            args.repo,
            model_dir,
            weights_dir,
            requested_layers,
            all_shards,
            nonexpert_shards,
            layer_files,
            completed_layers,
            delete_source_shards=not args.keep_source_shards,
        )
        print(peak_extra)
        return 0

    print(f"Repo:         {args.repo}")
    print(f"Model dir:    {model_dir}")
    print(f"Weights dir:  {weights_dir}")
    print(f"Packed done:  {len(completed_layers)}/{NUM_LAYERS}")
    print(f"Target now:   {len(target_layers)}/{NUM_LAYERS}")
    print(f"All shards:   {len(all_shards)}")
    print(f"Non-expert shards needed for extract: {len(nonexpert_shards)}")
    print(f"Hard free:    {gib_str(hard_free_bytes(model_dir))}")

    if args.plan_only:
        missing_nonexpert = [f for f in nonexpert_shards if not (model_dir / f).exists()]
        missing_expert = [
            f for f, layers in remaining_layers_by_file.items()
            if layers and not (model_dir / f).exists()
        ]
        print(f"Missing non-expert shards before extraction: {len(missing_nonexpert)}")
        print(f"Missing shards still needed for target layers: {len(missing_expert)}")
        if target_layers:
            next_shard = choose_next_shard(model_dir, requested_layers, completed_layers, layer_files, remaining_layers_by_file)
            if next_shard:
                print(f"Next shard by heuristic: {next_shard}")
        return 0

    write_layout(str(output_dir))
    write_stream_state(
        state_path, args.repo, model_dir, weights_dir, requested_layers,
        completed_layers, remaining_layers_by_file, ready_weights, deleted_shards,
        phase="bootstrap",
    )

    if not ready_weights:
        print("\nDownloading shards required for non-expert weight extraction ...")
        while True:
            missing_nonexpert = [fname for fname in nonexpert_shards if not (model_dir / fname).exists()]
            if not missing_nonexpert:
                break

            next_shard = choose_next_shard(model_dir, requested_layers, completed_layers, layer_files, remaining_layers_by_file)
            if next_shard is None or next_shard not in missing_nonexpert:
                next_shard = min(missing_nonexpert)
            download_hf_file(args.repo, next_shard, model_dir)

            packed, reclaimed = drain_ready_layers(
                expert_reads, model_dir, output_dir, requested_layers, layer_files,
                completed_layers, remaining_layers_by_file, False, deleted_shards,
            )
            if packed or reclaimed:
                print(f"Progress during download bootstrap: packed {packed} layers")

            write_stream_state(
                state_path, args.repo, model_dir, weights_dir, requested_layers,
                completed_layers, remaining_layers_by_file, False, deleted_shards,
                phase="download_nonexpert_shards",
            )

        run_extract_weights(script_dir, model_dir, weights_dir)
        ready_weights, weights_bin, weights_json = weights_ready(weights_dir)
        if not ready_weights:
            print("ERROR: extract_weights.py did not produce model_weights.bin/json", file=sys.stderr)
            return 1
        check_weights_manifest(weights_json, model_dir)
        print(f"Weights ready: {weights_bin} and {weights_json}")
    else:
        check_weights_manifest(weights_json, model_dir)
        print("Non-expert weights already extracted; skipping extraction.")

    delete_source_shards = not args.keep_source_shards
    if delete_source_shards:
        print("\nReclaiming any local shards no longer needed by unfinished target layers ...")
        reclaim_unused_local_shards(model_dir, remaining_layers_by_file, deleted_shards)

    packed, reclaimed = drain_ready_layers(
        expert_reads, model_dir, output_dir, requested_layers, layer_files,
        completed_layers, remaining_layers_by_file, delete_source_shards, deleted_shards,
    )
    if packed or reclaimed:
        print(f"Initial local progress: packed {packed} layers, reclaimed {gib_str(reclaimed)}")

    while True:
        target_remaining = [layer for layer in requested_layers if layer not in completed_layers]
        if not target_remaining:
            break

        next_shard = choose_next_shard(model_dir, requested_layers, completed_layers, layer_files, remaining_layers_by_file)
        if not next_shard:
            print("ERROR: No missing shard selected, but target layers are still incomplete.", file=sys.stderr)
            print(f"Remaining layers: {target_remaining}", file=sys.stderr)
            return 1

        print(f"\nDownloading next shard: {next_shard}")
        download_hf_file(args.repo, next_shard, model_dir)
        write_stream_state(
            state_path, args.repo, model_dir, weights_dir, requested_layers,
            completed_layers, remaining_layers_by_file, True, deleted_shards,
            phase=f"download_shard:{next_shard}",
        )

        packed, reclaimed = drain_ready_layers(
            expert_reads, model_dir, output_dir, requested_layers, layer_files,
            completed_layers, remaining_layers_by_file, delete_source_shards, deleted_shards,
        )
        if packed or reclaimed:
            print(f"Progress after {next_shard}: packed {packed} layers, reclaimed {gib_str(reclaimed)}")

        write_stream_state(
            state_path, args.repo, model_dir, weights_dir, requested_layers,
            completed_layers, remaining_layers_by_file, True, deleted_shards,
            phase="streaming",
        )

    write_stream_state(
        state_path, args.repo, model_dir, weights_dir, requested_layers,
        completed_layers, remaining_layers_by_file, True, deleted_shards,
        phase="done",
    )
    print("\n" + "=" * 60)
    print(f"DONE: packed {len([l for l in requested_layers if l in completed_layers])}/{len(requested_layers)} target layers")
    print(f"Packed output: {output_dir}")
    print(f"Weights: {weights_bin}")
    print(f"State: {state_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
