import argparse
import json
import os
from typing import Any, Dict, List


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    _ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        for r in rows:
            json.dump(r, f, ensure_ascii=False)
            f.write("\n")


def _read_usamo_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "source" not in rec:
                    rec["source"] = "usamo"
                rows.append(rec)
            except Exception:
                # Skip malformed lines
                continue
    return rows


def _load_parquet(path: str) -> List[Dict[str, Any]]:
    try:
        import pyarrow.parquet as pq  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "pyarrow is required to read parquet files; please pip install pyarrow"
        ) from e

    table = pq.read_table(path)
    # Convert to Python dicts without importing pandas to minimize deps
    cols = table.column_names
    arrays = [table.column(i).to_pylist() for i in range(len(cols))]
    out: List[Dict[str, Any]] = []
    for i in range(len(arrays[0]) if arrays else 0):
        rec = {cols[j]: arrays[j][i] for j in range(len(cols))}
        out.append(rec)
    return out


def _format_grading_scheme_json(scheme: Any, total_points: Any) -> str:
    try:
        pts = int(total_points) if total_points is not None else None
    except Exception:
        pts = None

    # Normalize scheme to list of dicts
    if not isinstance(scheme, list):
        try:
            parsed = json.loads(str(scheme))
            if isinstance(parsed, list):
                scheme = parsed
            else:
                scheme = []
        except Exception:
            scheme = []

    details: List[Dict[str, Any]] = []
    for item in scheme:
        try:
            title = str(item.get("title", "") or "").strip()
            desc = str(item.get("desc", "") or "").strip()
            ipts_raw = item.get("points")
            try:
                ipts = int(ipts_raw) if ipts_raw is not None else None
            except Exception:
                ipts = None
            out: Dict[str, Any] = {
                "title": title,
                "desc": desc,
            }
            if ipts is not None:
                out["points"] = ipts
            details.append(out)
        except Exception:
            continue

    obj: Dict[str, Any] = {"details": details}
    if pts is not None:
        obj["points"] = pts
    # Return as JSON string to match existing USAMO representation
    return json.dumps(obj, ensure_ascii=False)


def convert_imo_to_usamo_schema(
    outputs_parquet: str,
    scheme_parquet: str,
    problem_id_prefix: str = "IMO-",
) -> List[Dict[str, Any]]:
    outputs = _load_parquet(outputs_parquet)
    schemes = _load_parquet(scheme_parquet)

    # Build scheme by problem_idx
    idx_to_scheme: Dict[str, Dict[str, Any]] = {}
    for s in schemes:
        key = str(s.get("problem_idx"))
        idx_to_scheme[key] = s

    converted: List[Dict[str, Any]] = []
    for r in outputs:
        pid_raw = str(r.get("problem_idx"))
        pid = f"{problem_id_prefix}{pid_raw}"
        problem_text = str(r.get("problem", ""))
        model_solution = str(r.get("answer", ""))

        # Scores
        p1 = r.get("points_judge_1")
        p2 = r.get("points_judge_2")
        try:
            p1 = float(p1) if p1 is not None else None
        except Exception:
            p1 = None
        try:
            p2 = float(p2) if p2 is not None else None
        except Exception:
            p2 = None

        # Details (can be list; adapter will str() them)
        d1 = r.get("grading_details_judge_1", "")
        d2 = r.get("grading_details_judge_2", "")

        # Max points per judge if present
        max_p1 = r.get("max_points_judge_1")
        max_p2 = r.get("max_points_judge_2")

        # Sample solution is not available
        sample_solution = ""

        # Sample grading: derive from grading scheme table if available
        scheme_row = idx_to_scheme.get(pid_raw, {})
        scheme_points = scheme_row.get("points")
        scheme_items = scheme_row.get("grading_scheme", [])
        sample_grading = _format_grading_scheme_json(scheme_items, scheme_points)

        rec: Dict[str, Any] = {
            "source": "imo",
            "problem_id": pid,
            "problem_text": problem_text,
            "model_solution": model_solution,
            "points_judge_1": p1 if p1 is not None else 0.0,
            "points_judge_2": p2 if p2 is not None else 0.0,
            "grading_details_judge_1": d1,
            "grading_details_judge_2": d2,
            "sample_solution": sample_solution,
            "sample_grading": sample_grading,
        }

        # Preserve optional max points if present
        if isinstance(max_p1, (int, float)):
            rec["max_points_judge_1"] = max_p1
        if isinstance(max_p2, (int, float)):
            rec["max_points_judge_2"] = max_p2

        # Optionally carry metadata from outputs
        for meta_key in [
            "model_name",
            "model_config",
            "idx_answer",
            "input_tokens",
            "output_tokens",
            "cost",
            "input_cost_per_tokens",
            "output_cost_per_tokens",
            "error_judge_1",
            "error_judge_2",
        ]:
            if meta_key in r:
                rec[meta_key] = r.get(meta_key)

        converted.append(rec)

    return converted


def main() -> None:
    p = argparse.ArgumentParser(description="Merge IMO 2025 outputs with USAMO dataset in USAMO schema")
    p.add_argument("--usamo-jsonl", default="runs/usamo/dataset/all_items.jsonl", help="Path to existing USAMO combined JSONL")
    p.add_argument("--imo-outputs", default="runs/imo_2025_outputs/data/train-00000-of-00001.parquet", help="Path to IMO outputs parquet")
    p.add_argument("--imo-scheme", default="runs/imo_2025/data/train-00000-of-00001.parquet", help="Path to IMO grading scheme parquet")
    p.add_argument("--out-dir", default="runs/imo_usamo/dataset", help="Output dataset directory for merged files")
    p.add_argument("--problem-id-prefix", default="IMO-", help="Prefix to add to IMO problem_id field")
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    usamo_rows = _read_usamo_jsonl(args.usamo_jsonl)
    imo_rows = convert_imo_to_usamo_schema(args.imo_outputs, args.imo_scheme, args.problem_id_prefix)

    merged = usamo_rows + imo_rows

    out_all = os.path.join(args.out_dir, "all_items.jsonl")
    _write_jsonl(out_all, merged)

    # Inline stratified split (copy of logic from split_usamo_dataset.py to avoid import issues)
    import random
    from collections import defaultdict
    import math

    def _human_avg_local(row: Dict[str, Any]) -> float:
        s = []
        try:
            v1 = float(row.get("points_judge_1"))
            s.append(v1)
        except Exception:
            pass
        try:
            v2 = float(row.get("points_judge_2"))
            s.append(v2)
        except Exception:
            pass
        return sum(s) / len(s) if s else 0.0

    def _bin_score_local(x: float, max_points: float = 7.0, bins: int = 7) -> int:
        if max_points <= 0:
            max_points = 7.0
        r = max(0.0, min(max_points, x)) / max_points
        b = int(r * bins)
        return min(b, bins - 1)

    def _largest_remainder_alloc_local(capacities: List[int], target_total: int) -> List[int]:
        total_cap = sum(capacities)
        if target_total <= 0 or total_cap <= 0:
            return [0] * len(capacities)
        target_total = min(target_total, total_cap)

        factor = target_total / total_cap
        raw = [c * factor for c in capacities]
        alloc = [int(math.floor(x)) for x in raw]
        assigned = sum(alloc)
        remainder = target_total - assigned

        order = sorted(range(len(raw)), key=lambda i: (raw[i] - math.floor(raw[i])), reverse=True)
        idx = 0
        while remainder > 0 and idx < len(order):
            i = order[idx]
            if alloc[i] < capacities[i]:
                alloc[i] += 1
                remainder -= 1
            idx += 1
        return alloc

    def stratified_split_local(rows: List[Dict[str, Any]], val_frac: float, test_frac: float, seed: int):
        rng = random.Random(seed)
        buckets: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for r in rows:
            b = _bin_score_local(_human_avg_local(r))
            buckets[b].append(r)

        bin_ids = sorted(buckets.keys())
        capacities = [len(buckets[b]) for b in bin_ids]
        total = sum(capacities)
        n_test_total = int(round(total * test_frac))
        n_val_total = int(round(total * val_frac))

        test_alloc = _largest_remainder_alloc_local(capacities, n_test_total)
        remaining_caps = [c - a for c, a in zip(capacities, test_alloc)]
        val_alloc = _largest_remainder_alloc_local(remaining_caps, n_val_total)

        train, val, test = [], [], []
        for idx_b, b in enumerate(bin_ids):
            items = buckets[b][:]
            rng.shuffle(items)
            t_count = test_alloc[idx_b]
            v_count = val_alloc[idx_b]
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

    train, val, test = stratified_split_local(merged, val_frac=args.val_frac, test_frac=args.test_frac, seed=args.seed)
    _write_jsonl(os.path.join(args.out_dir, "train.jsonl"), train)
    _write_jsonl(os.path.join(args.out_dir, "val.jsonl"), val)
    _write_jsonl(os.path.join(args.out_dir, "test.jsonl"), test)

    print("Merged sizes:")
    print(" total:", len(merged))
    print(" train:", len(train))
    print(" val:", len(val))
    print(" test:", len(test))


if __name__ == "__main__":
    main()


