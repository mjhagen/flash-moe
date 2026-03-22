#!/usr/bin/env python3
"""In-place 4-bit expert repack with source shard reclamation.

This workflow is for low-disk-space machines. It repacks missing expert layers into
packed_experts/layer_XX.bin one layer at a time, verifies each layer, and deletes
source safetensor shards as soon as they are no longer needed by any unpacked layer.

Safety properties:
- Only verified layer files are considered complete.
- Each output layer is written to layer_XX.bin.partial and atomically renamed.
- Source shard deletion is blocked unless model_weights.bin/json already exist.
- Resume is automatic: existing layer_XX.bin files are treated as completed.

Typical usage:
    python3 repack_experts_inplace.py --model models/Qwen3.5-397B-A17B-4bit \
        --weights-dir metal_infer

Planning only:
    python3 repack_experts_inplace.py --model models/Qwen3.5-397B-A17B-4bit \
        --plan-only
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Set, Tuple

from repack_experts import (
    COMPONENTS,
    EXPERT_SIZE,
    LAYER_SIZE,
    NUM_EXPERTS,
    NUM_LAYERS,
    load_index,
    parse_layers,
    write_layout,
)


def gib_str(num_bytes: int) -> str:
    return f"{num_bytes / (1024 ** 3):.1f} GiB"


def hard_free_bytes(path: Path) -> int:
    stat = os.statvfs(path)
    return stat.f_bavail * stat.f_frsize


def load_weight_index(model_path: Path) -> Dict[str, str]:
    index_path = model_path / "model.safetensors.index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Missing weight index: {index_path}")
    with open(index_path, "r", encoding="utf-8") as f:
        idx = json.load(f)
    return idx["weight_map"]


def detect_completed_layers(output_dir: Path) -> List[int]:
    completed = []
    for layer_idx in range(NUM_LAYERS):
        out_path = output_dir / f"layer_{layer_idx:02d}.bin"
        tmp_path = output_dir / f"layer_{layer_idx:02d}.bin.partial"
        if tmp_path.exists():
            print(f"WARNING: removing stale partial file {tmp_path}")
            tmp_path.unlink()
        if out_path.exists():
            size = out_path.stat().st_size
            if size != LAYER_SIZE:
                raise RuntimeError(
                    f"Existing packed layer has wrong size: {out_path} "
                    f"({size} bytes, expected {LAYER_SIZE})"
                )
            completed.append(layer_idx)
    return completed


def build_layer_files(expert_reads: Dict[str, dict]) -> Dict[int, List[str]]:
    layer_files: Dict[int, List[str]] = {}
    for layer_idx in range(NUM_LAYERS):
        layer_key = str(layer_idx)
        layer_info = expert_reads.get(layer_key)
        if not layer_info:
            continue
        layer_files[layer_idx] = sorted({info["file"] for info in layer_info.values()})
    return layer_files


def load_shard_sizes(model_path: Path, shard_files: List[str]) -> Dict[str, int | None]:
    sizes: Dict[str, int | None] = {}
    for filename in shard_files:
        path = model_path / filename
        sizes[filename] = path.stat().st_size if path.exists() else None
    return sizes


def component_sizes_match(expert_reads: Dict[str, dict]) -> bool:
    expected = {c['name']: c['size'] for c in COMPONENTS}
    for layer_key, comps in expert_reads.items():
        for comp_name, info in comps.items():
            if comp_name not in expected:
                return False
            if info['expert_size'] != expected[comp_name]:
                return False
    return True


def build_plan(
    model_path: Path,
    expert_reads: Dict[str, dict],
    target_layers: List[int],
    delete_source_shards: bool,
) -> dict:
    output_dir = model_path / "packed_experts"
    completed_layers = detect_completed_layers(output_dir)
    completed_set = set(completed_layers)
    incomplete_layers = [i for i in range(NUM_LAYERS) if i not in completed_set]
    target_layers = [i for i in target_layers if i in incomplete_layers]

    weight_map = load_weight_index(model_path)
    all_shards = sorted({fname for fname in weight_map.values() if fname.endswith(".safetensors")})
    layer_files = build_layer_files(expert_reads)
    shard_sizes = load_shard_sizes(model_path, all_shards)

    remaining_layers_by_file: Dict[str, Set[int]] = {fname: set() for fname in all_shards}
    for layer_idx in incomplete_layers:
        for filename in layer_files.get(layer_idx, []):
            remaining_layers_by_file.setdefault(filename, set()).add(layer_idx)

    missing_source_shards = sorted(
        fname for fname, layers in remaining_layers_by_file.items()
        if layers and shard_sizes.get(fname) is None
    )

    reclaimable_now = sorted(
        fname for fname, layers in remaining_layers_by_file.items()
        if not layers and shard_sizes.get(fname) is not None
    )
    reclaimable_now_bytes = sum(shard_sizes[fname] or 0 for fname in reclaimable_now)

    deletions_after_layer: Dict[int, List[str]] = defaultdict(list)
    for fname, layers in remaining_layers_by_file.items():
        if not layers:
            continue
        last_layer = max(layers)
        if last_layer in target_layers and shard_sizes.get(fname) is not None:
            deletions_after_layer[last_layer].append(fname)

    peak_extra = 0
    current_delta = 0
    if delete_source_shards:
        current_delta -= reclaimable_now_bytes

    per_layer = []
    for layer_idx in target_layers:
        reclaimed = 0
        deleted_files = []
        if delete_source_shards:
            deleted_files = sorted(deletions_after_layer.get(layer_idx, []))
            reclaimed = sum(shard_sizes[fname] or 0 for fname in deleted_files)
        current_delta += LAYER_SIZE
        peak_extra = max(peak_extra, current_delta)
        current_delta -= reclaimed
        per_layer.append({
            "layer": layer_idx,
            "writes_bytes": LAYER_SIZE,
            "deletes_bytes": reclaimed,
            "deleted_files": deleted_files,
            "post_layer_delta_bytes": current_delta,
        })

    future_reclaim_bytes = sum(
        sum(shard_sizes[fname] or 0 for fname in files)
        for files in deletions_after_layer.values()
    )

    return {
        "model_path": str(model_path),
        "output_dir": str(output_dir),
        "completed_layers": completed_layers,
        "incomplete_layers": incomplete_layers,
        "target_layers": target_layers,
        "all_shards": all_shards,
        "shard_sizes": shard_sizes,
        "remaining_layers_by_file": {k: sorted(v) for k, v in remaining_layers_by_file.items()},
        "missing_source_shards": missing_source_shards,
        "reclaimable_now": reclaimable_now,
        "reclaimable_now_bytes": reclaimable_now_bytes,
        "deletions_after_layer": {k: sorted(v) for k, v in deletions_after_layer.items()},
        "future_reclaim_bytes": future_reclaim_bytes,
        "peak_extra_bytes": peak_extra,
        "per_layer": per_layer,
        "delete_source_shards": delete_source_shards,
    }


def weights_ready(weights_dir: Path) -> Tuple[bool, Path, Path]:
    weights_bin = weights_dir / "model_weights.bin"
    weights_json = weights_dir / "model_weights.json"
    return weights_bin.exists() and weights_json.exists(), weights_bin, weights_json


def check_weights_manifest(weights_json: Path, model_path: Path) -> None:
    try:
        with open(weights_json, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    except Exception as exc:
        print(f"WARNING: could not read {weights_json}: {exc}")
        return

    manifest_model = manifest.get("model")
    if manifest_model and os.path.abspath(manifest_model) != os.path.abspath(str(model_path)):
        print(
            "WARNING: model_weights.json was extracted from a different model path:\n"
            f"  manifest: {manifest_model}\n"
            f"  current:  {model_path}\n"
            "Continuing because the file contents may still match, but verify carefully."
        )


def print_plan_summary(plan: dict) -> None:
    print(f"Model: {plan['model_path']}")
    print(f"Completed packed layers: {len(plan['completed_layers'])}/{NUM_LAYERS}")
    print(f"Layers still missing:    {len(plan['incomplete_layers'])}/{NUM_LAYERS}")
    print(f"Layers targeted now:    {len(plan['target_layers'])}/{NUM_LAYERS}")
    print(f"Source shards present:  {sum(1 for v in plan['shard_sizes'].values() if v is not None)}/{len(plan['all_shards'])}")
    print(f"Can reclaim immediately: {len(plan['reclaimable_now'])} shards ({gib_str(plan['reclaimable_now_bytes'])})")
    print(f"Peak extra space needed this run: {gib_str(plan['peak_extra_bytes'])}")
    print(f"Future reclaim during this run:   {gib_str(plan['future_reclaim_bytes'])}")
    if plan['missing_source_shards']:
        print("Missing source shards still needed for incomplete layers:")
        for fname in plan['missing_source_shards'][:10]:
            layers = plan['remaining_layers_by_file'].get(fname, [])
            print(f"  {fname} -> layers {layers}")
        if len(plan['missing_source_shards']) > 10:
            print(f"  ... and {len(plan['missing_source_shards']) - 10} more")


def write_state(
    output_dir: Path,
    model_path: Path,
    weights_dir: Path,
    completed_layers: List[int],
    deleted_shards: List[str],
    remaining_layers_by_file: Dict[str, Set[int]],
) -> None:
    state = {
        "mode": "inplace_4bit_repack",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path),
        "weights_dir": str(weights_dir),
        "completed_layers": completed_layers,
        "deleted_shards": sorted(deleted_shards),
        "remaining_shards": sorted(
            fname for fname, layers in remaining_layers_by_file.items() if layers
        ),
    }
    path = output_dir / "inplace_repack_state.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
        f.write("\n")


def repack_one_layer(
    layer_idx: int,
    expert_reads: Dict[str, dict],
    model_path: Path,
    output_dir: Path,
) -> Tuple[int, float]:
    layer_key = str(layer_idx)
    if layer_key not in expert_reads:
        raise KeyError(f"Layer {layer_idx} not found in expert index")

    out_path = output_dir / f"layer_{layer_idx:02d}.bin"
    tmp_path = output_dir / f"layer_{layer_idx:02d}.bin.partial"
    if out_path.exists():
        raise RuntimeError(f"Refusing to overwrite existing packed layer: {out_path}")
    if tmp_path.exists():
        tmp_path.unlink()

    layer_info = expert_reads[layer_key]
    source_files = sorted({info["file"] for info in layer_info.values()})
    source_fds = {}
    try:
        for filename in source_files:
            src_path = model_path / filename
            source_fds[filename] = os.open(src_path, os.O_RDONLY)

        fd_out = os.open(tmp_path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            os.ftruncate(fd_out, LAYER_SIZE)
            read_plan = []
            for expert_idx in range(NUM_EXPERTS):
                for comp in COMPONENTS:
                    info = layer_info[comp["name"]]
                    read_plan.append((
                        info["file"],
                        info["abs_offset"] + expert_idx * info["expert_stride"],
                        expert_idx * EXPERT_SIZE + comp["offset"],
                        comp["size"],
                        comp["name"],
                        expert_idx,
                    ))
            read_plan.sort(key=lambda item: (item[0], item[1]))

            t0 = time.monotonic()
            bytes_written = 0
            for filename, src_offset, dst_offset, size, _comp_name, _expert_idx in read_plan:
                data = os.pread(source_fds[filename], size, src_offset)
                if len(data) != size:
                    raise IOError(
                        f"Short read from {filename}: expected {size}, got {len(data)} at {src_offset}"
                    )
                written = os.pwrite(fd_out, data, dst_offset)
                if written != size:
                    raise IOError(
                        f"Short write to {tmp_path}: expected {size}, wrote {written} at {dst_offset}"
                    )
                bytes_written += size

            verify_one_layer(tmp_path, layer_idx, expert_reads, model_path)
            os.fsync(fd_out)
            elapsed = time.monotonic() - t0
        finally:
            os.close(fd_out)

        os.replace(tmp_path, out_path)
        return bytes_written, elapsed
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    finally:
        for fd in source_fds.values():
            os.close(fd)


def verify_one_layer(tmp_path: Path, layer_idx: int, expert_reads: Dict[str, dict], model_path: Path) -> None:
    layer_key = str(layer_idx)
    layer_info = expert_reads[layer_key]
    source_files = sorted({info["file"] for info in layer_info.values()})

    source_fds = {}
    fd_packed = None
    try:
        for filename in source_files:
            src_path = model_path / filename
            source_fds[filename] = os.open(src_path, os.O_RDONLY)
        fd_packed = os.open(tmp_path, os.O_RDONLY)

        for expert_idx in (0, 1, 255, 511):
            for comp in COMPONENTS:
                info = layer_info[comp["name"]]
                src_offset = info["abs_offset"] + expert_idx * info["expert_stride"]
                dst_offset = expert_idx * EXPERT_SIZE + comp["offset"]
                original = os.pread(source_fds[info["file"]], comp["size"], src_offset)
                packed = os.pread(fd_packed, comp["size"], dst_offset)
                if original != packed:
                    raise RuntimeError(
                        f"Verification failed for layer {layer_idx}, expert {expert_idx}, {comp['name']}"
                    )
    finally:
        if fd_packed is not None:
            os.close(fd_packed)
        for fd in source_fds.values():
            os.close(fd)


def delete_shard(model_path: Path, filename: str) -> int:
    path = model_path / filename
    if not path.exists():
        return 0
    size = path.stat().st_size
    path.unlink()
    return size


def main() -> int:
    parser = argparse.ArgumentParser(description="In-place low-space 4-bit expert repack")
    script_dir = Path(__file__).resolve().parent
    parser.add_argument("--index", default=str(script_dir / "expert_index.json"),
                        help="Path to expert_index.json")
    parser.add_argument("--model", default=None,
                        help="Override model directory from the index")
    parser.add_argument("--weights-dir", default="metal_infer",
                        help="Directory containing model_weights.bin/json")
    parser.add_argument("--layers", default="all",
                        help='Layer spec: "all", "0-4", "0,5,10"')
    parser.add_argument("--headroom-gib", type=float, default=0.0,
                        help="Extra free-space headroom required before starting")
    parser.add_argument("--plan-only", action="store_true",
                        help="Only print the reclaim/repack plan")
    parser.add_argument("--print-peak-extra-bytes", action="store_true",
                        help="Print only the computed peak extra bytes and exit")
    parser.add_argument("--keep-source-shards", action="store_true",
                        help="Do not delete source safetensor shards after repack")
    parser.add_argument("--ignore-free-space-check", action="store_true",
                        help="Skip the peak-space guard")
    args = parser.parse_args()

    expert_reads, model_path_from_index = load_index(args.index)
    model_path = Path(args.model or model_path_from_index).expanduser().resolve()
    weights_dir = Path(args.weights_dir).expanduser().resolve()
    output_dir = model_path / "packed_experts"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not component_sizes_match(expert_reads):
        print("ABORTING: component size mismatch", file=sys.stderr)
        return 1

    requested_layers = parse_layers(args.layers)
    delete_source_shards = not args.keep_source_shards
    plan = build_plan(model_path, expert_reads, requested_layers, delete_source_shards)

    if args.print_peak_extra_bytes:
        print(plan["peak_extra_bytes"])
        return 0

    if args.plan_only:
        print_plan_summary(plan)
        return 0

    if plan["missing_source_shards"]:
        print("ERROR: Some incomplete layers still depend on missing source shards.", file=sys.stderr)
        print("This model directory cannot finish repacking until those shards are restored.", file=sys.stderr)
        for fname in plan["missing_source_shards"][:10]:
            layers = plan["remaining_layers_by_file"].get(fname, [])
            print(f"  {fname} -> layers {layers}", file=sys.stderr)
        if len(plan["missing_source_shards"]) > 10:
            print(f"  ... and {len(plan['missing_source_shards']) - 10} more", file=sys.stderr)
        return 1

    if delete_source_shards:
        ready, weights_bin, weights_json = weights_ready(weights_dir)
        if not ready:
            print(
                "ERROR: Refusing to delete source safetensor shards before non-expert weights are extracted.\n"
                f"Expected:\n  {weights_bin}\n  {weights_json}",
                file=sys.stderr,
            )
            return 1
        check_weights_manifest(weights_json, model_path)

    current_free = hard_free_bytes(model_path)
    required_free = plan["peak_extra_bytes"] + int(args.headroom_gib * (1024 ** 3))
    if current_free < required_free and not args.ignore_free_space_check:
        print(
            f"ERROR: Hard free space {gib_str(current_free)} is below required peak {gib_str(required_free)} "
            f"(including {args.headroom_gib:.1f} GiB headroom).",
            file=sys.stderr,
        )
        print("Hint: free more space, trust purgeable space and pass --ignore-free-space-check, or process elsewhere.", file=sys.stderr)
        return 1

    print_plan_summary(plan)
    print(f"Hard free space now: {gib_str(current_free)}")
    if args.headroom_gib:
        print(f"Configured headroom: {args.headroom_gib:.1f} GiB")
    write_layout(str(output_dir))

    remaining_layers_by_file: Dict[str, Set[int]] = {
        fname: set(layers) for fname, layers in plan["remaining_layers_by_file"].items()
    }
    deleted_shards: List[str] = []
    total_reclaimed = 0
    total_written = 0

    if delete_source_shards and plan["reclaimable_now"]:
        print("\nDeleting shards that are no longer needed before any new writes...")
        for filename in plan["reclaimable_now"]:
            freed = delete_shard(model_path, filename)
            if freed:
                deleted_shards.append(filename)
                total_reclaimed += freed
                print(f"  deleted {filename} ({gib_str(freed)})")

    completed_layers = detect_completed_layers(output_dir)
    completed_set = set(completed_layers)
    write_state(output_dir, model_path, weights_dir, completed_layers, deleted_shards, remaining_layers_by_file)

    target_layers = plan["target_layers"]
    if not target_layers:
        print("\nNo incomplete target layers remain.")
        print(f"Total reclaimed this run: {gib_str(total_reclaimed)}")
        return 0

    t_start = time.monotonic()
    for i, layer_idx in enumerate(target_layers, start=1):
        if layer_idx in completed_set:
            continue

        for filename in build_layer_files(expert_reads).get(layer_idx, []):
            if not (model_path / filename).exists():
                print(f"ERROR: source shard disappeared before packing layer {layer_idx}: {filename}", file=sys.stderr)
                return 1

        t_layer = time.monotonic()
        bytes_written, elapsed = repack_one_layer(layer_idx, expert_reads, model_path, output_dir)
        total_written += bytes_written
        layer_reclaimed = 0

        for filename in build_layer_files(expert_reads).get(layer_idx, []):
            remaining_layers_by_file.setdefault(filename, set()).discard(layer_idx)

        if delete_source_shards:
            for filename in sorted(build_layer_files(expert_reads).get(layer_idx, [])):
                if not remaining_layers_by_file[filename]:
                    freed = delete_shard(model_path, filename)
                    if freed:
                        deleted_shards.append(filename)
                        total_reclaimed += freed
                        layer_reclaimed += freed
                        print(f"  reclaimed {filename} ({gib_str(freed)})")

        completed_layers.append(layer_idx)
        completed_layers.sort()
        completed_set.add(layer_idx)
        write_state(output_dir, model_path, weights_dir, completed_layers, deleted_shards, remaining_layers_by_file)

        throughput = bytes_written / elapsed / (1024 ** 3) if elapsed > 0 else float("inf")
        elapsed_total = time.monotonic() - t_start
        avg = total_written / elapsed_total / (1024 ** 3) if elapsed_total > 0 else 0.0
        remaining = len(target_layers) - i
        eta = remaining * (elapsed_total / i) if i else 0
        print(
            f"\nLayer {layer_idx:2d}: wrote {gib_str(bytes_written)} in {elapsed:.1f}s "
            f"({throughput:.2f} GiB/s), reclaimed {gib_str(layer_reclaimed)} | "
            f"total written {gib_str(total_written)}, total reclaimed {gib_str(total_reclaimed)}, "
            f"avg {avg:.2f} GiB/s, ETA {eta:.0f}s"
        )

    total_elapsed = time.monotonic() - t_start
    remaining_shards = sum(1 for layers in remaining_layers_by_file.values() if layers)
    print("\n" + "=" * 60)
    print(f"DONE: packed {gib_str(total_written)} in {total_elapsed:.1f}s")
    print(f"Reclaimed this run: {gib_str(total_reclaimed)}")
    print(f"Packed output: {output_dir}")
    print(f"Shards still needed for unfinished layers: {remaining_shards}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
