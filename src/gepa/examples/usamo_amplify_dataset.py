import os
import json
from typing import Any, Dict

from datasets import load_dataset


def load_reference_index() -> Dict[str, Dict[str, Any]]:
    ref = load_dataset("MathArena/usamo_2025", split="train")
    index: Dict[str, Dict[str, Any]] = {}
    for ex in ref:
        pid = str(ex.get("problem_idx") or ex.get("id") or "")
        if not pid:
            continue
        index[pid] = {
            "sample_solution": ex.get("solution") or ex.get("sample_solution") or "",
            "sample_grading": ex.get("grading") or ex.get("sample_grading") or "",
        }
    return index


def amplify_file(path: str, ref_index: Dict[str, Dict[str, Any]], out_path: str | None = None) -> None:
    src_path = path
    dst_path = out_path or path
    tmp_path = dst_path + ".tmp"
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)

    wrote_any = False
    with open(src_path, "r") as fin, open(tmp_path, "w") as fout:
        for line in fin:
            try:
                if not line.strip():
                    continue
                ex = json.loads(line)
                pid = str(ex.get("problem_id") or ex.get("problem_idx") or ex.get("id") or "")
                ref = ref_index.get(pid)
                if ref:
                    if "sample_solution" not in ex or not ex.get("sample_solution"):
                        ex["sample_solution"] = ref.get("sample_solution", "")
                    if "sample_grading" not in ex or not ex.get("sample_grading"):
                        ex["sample_grading"] = ref.get("sample_grading", "")
                json.dump(ex, fout, ensure_ascii=False)
                fout.write("\n")
                wrote_any = True
            except Exception:
                # Skip malformed lines rather than corrupting the file
                continue

    # Only replace if we successfully wrote something; otherwise keep original
    if wrote_any:
        os.replace(tmp_path, dst_path)
    else:
        try:
            os.remove(tmp_path)
        except Exception:
            pass


def main():
    base_dir = os.getenv("USAMO_DATASET_DIR", "runs/usamo/dataset")
    ref_index = load_reference_index()

    for name in ["train.jsonl", "val.jsonl", "test.jsonl"]:
        path = os.path.join(base_dir, name)
        if os.path.exists(path):
            amplify_file(path, ref_index)


if __name__ == "__main__":
    main()


