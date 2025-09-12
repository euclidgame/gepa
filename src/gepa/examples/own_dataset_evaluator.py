import os
import argparse
import json

from gepa.adapters.own_dataset_adapter import OwnDatasetEvaluatorAdapter, OwnDataInst
from gepa.api import optimize
from gepa.logging.logger import StdOutLogger


def _read_jsonl_rows(path: str) -> list[OwnDataInst]:
    rows: list[OwnDataInst] = []
    with open(path, "r") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))  # type: ignore[arg-type]
    return rows


def _load_splits_from_dir(data_dir: str) -> tuple[list[OwnDataInst], list[OwnDataInst], list[OwnDataInst]]:
    train = _read_jsonl_rows(os.path.join(data_dir, "train.jsonl"))
    val = _read_jsonl_rows(os.path.join(data_dir, "val.jsonl"))
    test = _read_jsonl_rows(os.path.join(data_dir, "test.jsonl"))
    return train, val, test


def main():
    parser = argparse.ArgumentParser(description="Optimize evaluator for own_dataset with GEPA")
    parser.add_argument("--evaluator-model", required=True, help="litellm model name or callable for evaluator")
    parser.add_argument("--reflection-lm", default=None, help="litellm model name for reflection teacher (required for optimization; not needed with --eval-only)")
    parser.add_argument("--run-dir", default="runs/own_dataset_eval_001", help="Directory to save GEPA artifacts")
    parser.add_argument(
        "--data-dir",
        default="runs/own_dataset/splits_stratified_bins",
        help="Directory containing train/val/test JSONL files",
    )
    parser.add_argument("--max-metric-calls", type=int, default=300, help="Budget: total metric calls")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (passed to GEPA)")
    parser.add_argument("--display-progress-bar", action="store_true", help="Show tqdm progress bar")
    parser.add_argument(
        "--train-batch-size",
        type=int,
        default=3,
        help="Minibatch size used each GEPA iteration (reflection_minibatch_size)",
    )
    parser.add_argument(
        "--metric",
        choices=["rmse", "mae", "wta"],
        default="rmse",
        help="Primary optimization metric (evaluation aggregates always report RMSE/MAE/WTA)",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1,
        help="Tolerance for WTA (within tolerance accuracy)",
    )
    parser.add_argument("--eval-only", action="store_true", help="Skip optimization; only evaluate a candidate on test")
    parser.add_argument("--candidate-path", default=None, help="Path to candidate JSON (e.g., runs/.../best_candidate.json)")
    parser.add_argument("--tag", default="eval_only", help="Tag for eval-only output filenames")
    parser.add_argument("--seed-candidate-path", default=None, help="Path to seed candidate JSON to start optimization from")
    args = parser.parse_args()

    evaluator_model = args.evaluator_model
    reflection_lm_name = args.reflection_lm
    run_dir = args.run_dir
    os.makedirs(run_dir, exist_ok=True)

    train, val, test = _load_splits_from_dir(args.data_dir)
    print(f"[INFO] Loaded own_dataset splits: train={len(train)}, val={len(val)}, test={len(test)}")

    # Configure scoring mode for GEPA based on selected metric
    if args.metric == "rmse":
        scoring_mode = "neg_squared_error"  # sum of per-example -(err^2)
    elif args.metric == "mae":
        scoring_mode = "neg_abs_error"       # sum of per-example -|err|
    else:
        scoring_mode = "within_tolerance"    # sum of per-example 1 if |err|<=tol else 0

    adapter = OwnDatasetEvaluatorAdapter(
        evaluator_model=evaluator_model,
        show_progress=True,
        scoring_mode=scoring_mode,
        tolerance=args.tolerance,
    )

    # Load seed candidate from file if provided, otherwise use default
    if args.seed_candidate_path and os.path.exists(args.seed_candidate_path):
        print(f"Loading seed candidate from: {args.seed_candidate_path}")
        with open(args.seed_candidate_path, "r") as f:
            seed_candidate = json.load(f)
    else:
        # Default seed instruction that requests numeric score and analysis in strict JSON
        instruction = """      You are an **expert math proof grader**. You are judging the correctness of an LLM-generated proof for a math problem.

### Input

Your input will consist of:

* **Problem Statement**: A mathematical problem that the proof is attempting to solve.
* **Reference Solution**: A correct solution or proof provided for reference. This is **not necessarily the only valid solution**. If the problem requires a final numeric or algebraic answer, this section contains the correct answer, which should be the only accepted final answer (though alternative reasoning paths are valid).
* **Marking Scheme**: A problem-specific grading rubric (0–7 scale) with checkpoints, zero-credit items, and deductions. You must follow this scheme when assigning points.
* **Proof Solution**: The proof that you need to evaluate. This proof may contain errors, omissions, or unclear steps. The proof was generated by another language model.

### How to Use the Marking Scheme (mandatory)

1. Checkpoints parsing & awarding
- Treat each checkpoint exactly as written. Respect its tag:
- [additive]: award all applicable items in that bullet/group.
- [max k]: award up to k points from the items in that bullet/group (choose the best-matching ones; do not exceed k).
- If items are nested with "award the larger only", and more than one applies, award only the larger point value.
- If the scheme presents parallel checkpoint chains (alternative legitimate paths), score the single chain or combination that yields the highest valid total without violating exclusivity or [max k] caps. Do not double-count equivalent steps across mutually exclusive paths.
- If a catch-all checkpoint is provided for a fully correct alternative proof using the same underlying idea, you may award up to its stated maximum only when the student's argument is complete and logically valid for that idea.

2. Zero-credit items

If the proof relies on any listed zero-credit arguments, award 0 for those parts. Do not add points for restatements, conjectures without proof (especially in geometry), or dead-ends.

3. Deductions (apply at most one)

- Identify applicable deductions and apply only the single largest (e.g., –1, –2, or cap at x/7).
- Apply a cap by truncating the post-checkpoint subtotal to x before finalizing the score.
- Never reduce the score below 0. Cosmetic slips (notation, arithmetic, wording) do not trigger deductions unless they break validity.

4. Final answer consistency (when applicable)

If the reference solution gives a definitive final answer, the candidate solution's final answer must be **correct/equivalent**. If not, follow the marking scheme's checkpoints/deductions; typically, a wrong final answer prevents awarding the "conclusion" checkpoint.

5. Arithmetic & bounds
- Checkpoint awards are integers. Subtotal ≤ 7 by construction.
- After applying the single largest deduction/cap, the final score is an integer in [0, 7].


### Task

Analyze the proof carefully.

* Compare the proof against the reference solution and the marking scheme.
* Award points according to the marking scheme's checkpoints, zero-credit items, and deductions.
* Identify logical errors, incorrect steps, or unclear reasoning.
* Give a score between 0 and 7 with a brief overall assessment.
* Show clearly how the score was derived: 
* Which checkpoints were earned (with awarded points).
* Any zero-credit items or deductions applied.
* How the subtotal leads to the final score (0–7).

### Output Format

Give a score between 0 and 7

Return exactly these XML tags with no extra text before or after:

<score>0</score>
<analysis>The proof shows a good understanding of the main idea, but has some unclear reasoning and minor mistakes.</analysis>
<errors>
1. specific error 1,
2. specific error 2,
...
</errors>

- <score> must be between 0 and 7 (including 0 and 7).
- <analysis> should be a concise rationale; list key errors if score = 0.
- <errors> should list specific errors in the proof.

----------------------------------------------------------
    """
        seed_candidate = {"evaluator_instruction": instruction}

    # Eval-only: evaluate provided candidate (or baseline seed) on test and exit
    if args.eval_only:
        candidate = None
        if args.candidate_path and os.path.exists(args.candidate_path):
            with open(args.candidate_path, "r") as f:
                candidate = json.load(f)
        else:
            candidate = {"evaluator_instruction": instruction}

        base_eval = adapter.evaluate(test, candidate, capture_traces=False)
        mean_score = sum(base_eval.scores) / len(base_eval.scores)
        aggr = base_eval.outputs[0].get("aggregate_metrics", {}) if base_eval.outputs else {}
        print(f"[Eval-Only:{args.tag}] Test avg (optimization score):", round(mean_score, 6))
        if aggr:
            ag = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in aggr.items()}
            print(f"[Eval-Only:{args.tag}] Aggregates:", ag)
        try:
            os.makedirs(run_dir, exist_ok=True)
            with open(os.path.join(run_dir, f"{args.tag}_test_eval.jsonl"), "w") as f:
                for row, out, sc in zip(test, base_eval.outputs, base_eval.scores, strict=False):
                    rec = {"input": row, "grader_output": out, "score": sc}
                    json.dump(rec, f, ensure_ascii=False)
                    f.write("\n")
            with open(os.path.join(run_dir, f"{args.tag}_test_summary.json"), "w") as fsum:
                json.dump(
                    {
                        "metric_mode": args.metric,
                        "tolerance": args.tolerance,
                        "test_opt_score": round(mean_score, 6),
                        "num_test": len(test),
                        "aggregate": aggr,
                        "candidate_path": args.candidate_path,
                        "evaluator_model": evaluator_model,
                    },
                    fsum,
                    indent=2,
                )
        except Exception:
            pass
        return

    # Baseline evaluation on held-out test (before optimization)
    base_mean = None
    base_aggr = {}
    if len(test) > 0:
        base_eval = adapter.evaluate(test, seed_candidate, capture_traces=False)
        base_mean = sum(base_eval.scores) / len(base_eval.scores)
        print("[Baseline] Test average (optimization score):", round(base_mean, 6))
        base_aggr = base_eval.outputs[0].get("aggregate_metrics", {}) if base_eval.outputs else {}
        if base_aggr:
            ag = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in base_aggr.items()}
            print("[Baseline] Aggregates:", ag)
        try:
            with open(os.path.join(run_dir, "baseline_test_eval.jsonl"), "w") as f:
                for row, out, sc in zip(test, base_eval.outputs, base_eval.scores, strict=False):
                    rec = {"input": row, "grader_output": out, "score": sc}
                    json.dump(rec, f, ensure_ascii=False)
                    f.write("\n")
        except Exception:
            pass

    # Enforce that reflection LM is provided when running optimization
    if not args.eval_only and reflection_lm_name is None:
        raise SystemExit("--reflection-lm is required when running optimization (omit it for --eval-only)")

    print("Starting optimization...")

    result = optimize(
        seed_candidate=seed_candidate,
        trainset=train,
        valset=val,
        adapter=adapter,
        task_lm=None,
        reflection_lm=reflection_lm_name,
        candidate_selection_strategy="pareto",
        skip_perfect_score=False,
        reflection_minibatch_size=args.train_batch_size,
        perfect_score=(1.0 if args.metric == "wta" else 0.0),
        use_merge=False,
        max_merge_invocations=0,
        max_metric_calls=args.max_metric_calls,
        logger=StdOutLogger(),
        run_dir=run_dir,
        use_wandb=False,
        track_best_outputs=True,
        display_progress_bar=args.display_progress_bar,
        seed=args.seed,
        raise_on_exception=True,
    )

    print("Own dataset evaluator optimization finished.")
    print("Best average val score:", max(result.val_aggregate_scores))

    # Save best candidate
    try:
        with open(os.path.join(run_dir, "best_candidate.json"), "w") as f:
            json.dump(result.best_candidate, f, indent=2, ensure_ascii=False)
    except Exception:
        pass

    # Evaluate best candidate on test (after optimization)
    if len(test) > 0:
        best_candidate = result.best_candidate
        test_eval = adapter.evaluate(test, best_candidate, capture_traces=False)
        test_mean = sum(test_eval.scores) / len(test_eval.scores)
        print("Post-opt test avg (optimization score):", round(test_mean, 6))
        post_aggr = test_eval.outputs[0].get("aggregate_metrics", {}) if test_eval.outputs else {}
        if post_aggr:
            ag = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in post_aggr.items()}
            print("[Post-Opt] Aggregates:", ag)
        try:
            with open(os.path.join(run_dir, "best_test_eval.jsonl"), "w") as f:
                for row, out, sc in zip(test, test_eval.outputs, test_eval.scores, strict=False):
                    rec = {"input": row, "grader_output": out, "score": sc}
                    json.dump(rec, f, ensure_ascii=False)
                    f.write("\n")
            # Write summary metrics JSON for before/after
            with open(os.path.join(run_dir, "test_summary.json"), "w") as fsum:
                json.dump(
                    {
                        "metric_mode": args.metric,
                        "tolerance": args.tolerance,
                        "baseline_opt_score": round(base_mean, 6) if base_mean is not None else None,
                        "post_opt_opt_score": round(test_mean, 6),
                        "num_test": len(test),
                        "baseline_aggregate": base_aggr,
                        "post_opt_aggregate": post_aggr,
                    },
                    fsum,
                    indent=2,
                )
        except Exception:
            pass


if __name__ == "__main__":
    main()


