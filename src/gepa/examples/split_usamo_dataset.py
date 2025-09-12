import argparse
import json
import os
import random
from collections import defaultdict
import math
from typing import Any


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    return rows


def _write_jsonl(path: str, rows: list[dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            json.dump(r, f, ensure_ascii=False)
            f.write("\n")


def _human_avg(row: dict[str, Any]) -> float:
    s = []
    if isinstance(row.get("points_judge_1"), (int, float)):
        s.append(float(row["points_judge_1"]))
    if isinstance(row.get("points_judge_2"), (int, float)):
        s.append(float(row["points_judge_2"]))
    return sum(s) / len(s) if s else 0.0


def _bin_score(x: float, max_points: float = 7.0, bins: int = 7) -> int:
    if max_points <= 0:
        max_points = 7.0
    r = max(0.0, min(max_points, x)) / max_points
    b = int(r * bins)
    return min(b, bins - 1)


def _largest_remainder_alloc(capacities: list[int], target_total: int) -> list[int]:
    total_cap = sum(capacities)
    if target_total <= 0 or total_cap <= 0:
        return [0] * len(capacities)
    target_total = min(target_total, total_cap)

    # Ideal fractional allocations proportional to capacity
    factor = target_total / total_cap
    raw = [c * factor for c in capacities]
    alloc = [int(math.floor(x)) for x in raw]
    assigned = sum(alloc)
    remainder = target_total - assigned

    # Distribute remainder by largest fractional part, respecting capacities
    order = sorted(range(len(raw)), key=lambda i: (raw[i] - math.floor(raw[i])), reverse=True)
    idx = 0
    while remainder > 0 and idx < len(order):
        i = order[idx]
        if alloc[i] < capacities[i]:
            alloc[i] += 1
            remainder -= 1
        idx += 1

    return alloc


def stratified_split(rows: list[dict[str, Any]], val_frac: float, test_frac: float, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    buckets: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        b = _bin_score(_human_avg(r))
        buckets[b].append(r)

    # Prepare per-bin capacities
    bin_ids = sorted(buckets.keys())
    capacities = [len(buckets[b]) for b in bin_ids]
    total = sum(capacities)
    n_test_total = int(round(total * test_frac))
    n_val_total = int(round(total * val_frac))

    # Allocate counts with largest remainder to match global proportions
    test_alloc = _largest_remainder_alloc(capacities, n_test_total)
    remaining_caps = [c - a for c, a in zip(capacities, test_alloc, strict=False)]
    val_alloc = _largest_remainder_alloc(remaining_caps, n_val_total)

    # Sample items per bin according to allocations
    train, val, test = [], [], []
    for idx, b in enumerate(bin_ids):
        items = buckets[b][:]
        rng.shuffle(items)
        t_count = test_alloc[idx]
        v_count = val_alloc[idx]
        test_items = items[:t_count]
        val_items = items[t_count:t_count + v_count]
        train_items = items[t_count + v_count:]
        test.extend(test_items)
        val.extend(val_items)
        train.extend(train_items)

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def main() -> None:
    p = argparse.ArgumentParser(description="Stratified split of USAMO data into train/val/test")
    p.add_argument("--input", required=True, help="Path to combined JSONL of all items")
    p.add_argument("--out-dir", required=True, help="Output directory; will write train.jsonl/val.jsonl/test.jsonl")
    p.add_argument("--val-frac", type=float, default=0.1, help="Validation fraction (e.g., 0.1)")
    p.add_argument("--test-frac", type=float, default=0.2, help="Test fraction (e.g., 0.2)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rows = _read_jsonl(args.input)
    train, val, test = stratified_split(rows, val_frac=args.val_frac, test_frac=args.test_frac, seed=args.seed)

    _write_jsonl(os.path.join(args.out_dir, "train.jsonl"), train)
    _write_jsonl(os.path.join(args.out_dir, "val.jsonl"), val)
    _write_jsonl(os.path.join(args.out_dir, "test.jsonl"), test)

    print("Split sizes:")
    print(" train:", len(train))
    print(" val:", len(val))
    print(" test:", len(test))


if __name__ == "__main__":
    main()


