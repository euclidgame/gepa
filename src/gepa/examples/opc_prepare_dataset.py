import os
import argparse
import json
import random

from datasets import load_dataset


def _dump_jsonl(path: str, rows: list[dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            json.dump(r, f, ensure_ascii=False)
            f.write("\n")


def main():
    parser = argparse.ArgumentParser(description="Prepare deterministic OPC splits and save to JSONL")
    parser.add_argument("--data-dir", default="runs/opc/dataset", help="Output directory for JSONL files")
    parser.add_argument(
        "--default-model-id",
        default="unknown",
        help="If source rows lack model_id, fill with this non-empty default",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting generic into train/val")
    args = parser.parse_args()

    out_dir = args.data_dir
    os.makedirs(out_dir, exist_ok=True)

    ds = load_dataset("INSAIT-Institute/OPC")

    # Build generic rows for splitting
    generic_rows = []
    for x in ds["generic"]:
        model_id = x.get("model_id")
        if not model_id:
            model_id = args.default_model_id
        generic_rows.append(
            {
                "problem_id": x["problem_id"],
                "model_id": model_id,
                "problem": x["problem"],
                "solution": x["solution"],
                "score": x.get("score", []),
                "feedback": x.get("feedback", []),
            }
        )

    rng = random.Random(args.seed)
    rng.shuffle(generic_rows)
    # Use exactly 200 examples for validation; the rest go to train
    val_size = min(100, len(generic_rows))
    val = generic_rows[:val_size]
    train = generic_rows[val_size:]

    # Build test rows directly from test split
    test_rows = []
    for x in ds["test"]:
        model_id = x.get("model_id")
        if not model_id:
            model_id = args.default_model_id
        test_rows.append(
            {
                "problem_id": x["problem_id"],
                "model_id": model_id,
                "problem": x["problem"],
                "solution": x["solution"],
                "score": x.get("score", []),
                "feedback": x.get("feedback", []),
            }
        )

    _dump_jsonl(os.path.join(out_dir, "train.jsonl"), train)
    _dump_jsonl(os.path.join(out_dir, "val.jsonl"), val)
    _dump_jsonl(os.path.join(out_dir, "test.jsonl"), test_rows)

    print(f"Wrote train ({len(train)}), val ({len(val)}), test ({len(test_rows)}) to {out_dir}")


if __name__ == "__main__":
    main()


