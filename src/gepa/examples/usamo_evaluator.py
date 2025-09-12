import os
import argparse
import json

from gepa.adapters.usamo_evaluator_adapter import USAMODataInst, USAMOEvaluatorAdapter
from gepa.api import optimize
from gepa.core.state import GEPAState
from gepa.core.result import GEPAResult

from gepa.logging.logger import StdOutLogger

def _read_jsonl_rows(path: str) -> list[USAMODataInst]:
    rows: list[USAMODataInst] = []
    try:
        with open(path, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                ex = json.loads(line)
                if "model_solution" not in ex and "student_solution" in ex:
                    ex["model_solution"] = ex.get("student_solution", "")
                # Ensure optional enrichment keys exist
                if "sample_solution" not in ex:
                    ex["sample_solution"] = ""
                if "sample_grading" not in ex:
                    ex["sample_grading"] = ""
                rows.append(ex)  # type: ignore[arg-type]
    except Exception:
        pass
    return rows


def load_usamo_dataset(data_dir: str = "runs/usamo/dataset", seed: int = 0, debug_dir: str | None = None):
    # Load fixed splits from the specified directory (set via CLI argument)
    train = _read_jsonl_rows(os.path.join(data_dir, "train.jsonl"))
    val = _read_jsonl_rows(os.path.join(data_dir, "val.jsonl"))
    test = _read_jsonl_rows(os.path.join(data_dir, "test.jsonl"))
    return train, val, test


def _dump_split_jsonl(path: str, rows: list[USAMODataInst]):
    with open(path, "w") as f:
        for r in rows:
            json.dump(r, f, ensure_ascii=False)
            f.write("\n")


def _make_reflection_lm(model_name: str, dump_dir: str):
    import litellm

    os.makedirs(dump_dir, exist_ok=True)
    counter = {"i": 0}

    def lm(prompt: str) -> str:
        counter["i"] += 1
        fname = os.path.join(dump_dir, f"prompt_{counter['i']:04d}.txt")
        try:
            with open(fname, "w") as f:
                f.write(prompt)
        except Exception:
            pass
        resp = litellm.completion(model=model_name, messages=[{"role": "user", "content": prompt}])
        return resp.choices[0].message.content

    return lm


def main():
    # Parse CLI arguments
    parser = argparse.ArgumentParser(description="Optimize USAMO evaluator instruction with GEPA")
    parser.add_argument("--evaluator-model", required=True, help="litellm model name or callable for evaluator")
    parser.add_argument("--reflection-lm", required=True, help="litellm model name for reflection teacher")
    parser.add_argument("--run-dir", default="runs/usamo_eval_001", help="Directory to save GEPA state/artifacts")
    parser.add_argument("--data-dir", default="runs/usamo/dataset", help="Directory containing USAMO train/val/test JSONL files")
    parser.add_argument("--wandb-api-key", default=None, help="Weights & Biases API key")
    parser.add_argument("--wandb-project", default="gepa-usamo", help="W&B project name")
    parser.add_argument("--wandb-run-name", default="usamo-eval", help="W&B run name")
    parser.add_argument("--max-metric-calls", type=int, default=200, help="Budget: total metric calls")
    parser.add_argument(
        "--reflection-minibatch-size", type=int, default=3, help="Minibatch size used for reflection"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--val-scoring-mode",
        choices=["normalized", "neg_abs_error", "neg_squared_error"],
        default="normalized",
        help=(
            "Validation scoring used by GEPA: "
            "'normalized' = 1 - |err|/max_points; "
            "'neg_abs_error' = -|err| (aligns with MAE); "
            "'neg_squared_error' = -(err^2) (aligns with RMSE)."
        ),
    )
    parser.add_argument("--display-progress-bar", action="store_true", help="Show tqdm progress bar")
    parser.add_argument("--rerun-from-state", default=None, help="Path to run_dir with gepa_state.bin to rerun test")
    parser.add_argument("--rerun-output-prefix", default="rerun_test", help="Prefix for rerun JSONL dumps")
    parser.add_argument("--use-samples", action="store_true", help="Include sample_solution/sample_grading in evaluator prompts")
    args = parser.parse_args()

    evaluator_model = args.evaluator_model
    reflection_lm_name = args.reflection_lm
    run_dir = args.run_dir
    os.makedirs(run_dir, exist_ok=True)
    wandb_api_key = args.wandb_api_key or os.getenv("WANDB_API_KEY")
    wandb_project = args.wandb_project
    wandb_run_name = args.wandb_run_name

    if not evaluator_model:
        raise RuntimeError("--evaluator-model is required")
    if not reflection_lm_name:
        raise RuntimeError("--reflection-lm is required")

    train, val, test = load_usamo_dataset(data_dir=args.data_dir, seed=0, debug_dir=os.path.join(run_dir, "dataset"))

    # Ensure copies are present in this run dir for inspection/repro
    ds_dir = os.path.join(run_dir, "dataset")
    try:
        os.makedirs(ds_dir, exist_ok=True)
        _dump_split_jsonl(os.path.join(ds_dir, "train.jsonl"), train)
        _dump_split_jsonl(os.path.join(ds_dir, "val.jsonl"), val)
        _dump_split_jsonl(os.path.join(ds_dir, "test.jsonl"), test)
    except Exception:
        pass

    adapter = USAMOEvaluatorAdapter(
        evaluator_model=evaluator_model,
        show_progress=True,
        use_samples=args.use_samples,
        scoring_mode=args.val_scoring_mode,
    )

    # Optional: Rerun initial and best candidates from a saved state, dump outputs/scores, then exit
    if args.rerun_from_state:
        state_dir = args.rerun_from_state
        state = GEPAState.load(state_dir)
        result = GEPAResult.from_state(state)

        # Load stored test split if present; else fallback to fresh load
        ds_dir = os.path.join(state_dir, "dataset")
        test_path = os.path.join(ds_dir, "test.jsonl")
        test_rows: list[USAMODataInst] = []
        if os.path.exists(test_path):
            try:
                with open(test_path, "r") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        ex = json.loads(line)
                        if "model_solution" not in ex and "student_solution" in ex:
                            ex["model_solution"] = ex.get("student_solution", "")
                        test_rows.append(ex)  # type: ignore[arg-type]
            except Exception:
                _, _, test_rows = load_usamo_dataset(data_dir=args.data_dir, seed=0)
        else:
            _, _, test_rows = load_usamo_dataset(data_dir=args.data_dir, seed=0)

        def _dump_eval(path: str, rows: list[USAMODataInst], outputs, scores):
            with open(path, "w") as f:
                for row, out, sc in zip(rows, outputs, scores, strict=False):
                    rec = {"input": row, "evaluator_output": out, "score": sc}
                    json.dump(rec, f, ensure_ascii=False)
                    f.write("\n")

        init_cand = state.program_candidates[0]
        best_cand = result.best_candidate

        print("Rerun: evaluating initial candidate on test split...")
        init_eval = adapter.evaluate(test_rows, init_cand, capture_traces=False)
        print("Rerun: evaluating best candidate on test split...")
        best_eval = adapter.evaluate(test_rows, best_cand, capture_traces=False)

        prefix = args.rerun_output_prefix
        os.makedirs(state_dir, exist_ok=True)
        _dump_eval(os.path.join(state_dir, f"{prefix}_initial.jsonl"), test_rows, init_eval.outputs, init_eval.scores)
        _dump_eval(os.path.join(state_dir, f"{prefix}_best.jsonl"), test_rows, best_eval.outputs, best_eval.scores)

        def _avg(xs):
            return sum(xs) / len(xs) if xs else float("nan")

        print("Rerun initial avg:", round(_avg(init_eval.scores), 4))
        print("Rerun best    avg:", round(_avg(best_eval.scores), 4))
        return

    # Build seed candidate instruction based on what the adapter will include
    bullets = [
        "* **Problem Statement**: A mathematical problem that the proof is attempting to solve.\n",
    ]
    # By default adapter includes grading; add this bullet
    bullets.append("* **Reference Grading**: A problem-specific grading rubric (0–7 scale) with checkpoints, zero-credit items, and deductions. You can refer to this to evaluate the proof.\n")
    # Only mention Reference Solution if adapter will include it (when --use-samples is set)
    if adapter.include_sample_solution:
        bullets.insert(1, "* **Reference Solution**: A correct solution or proof provided for reference. This is **not necessarily the only valid solution**. If the problem requires a final numeric or algebraic answer, this section contains the correct answer, which should be the only accepted final answer (though alternative reasoning paths are valid).\n")
    bullets.append("* **Proof Solution**: The proof that you need to evaluate. This proof may contain errors, omissions, or unclear steps. The proof was generated by another language model.\n")

    instruction = (
        "You are an **expert math proof grader**. You are judging the correctness of an LLM-generated proof for a math problem.\n"
        "### Input\n"
        "Your input will consist of:\n"
        + "".join(bullets)
        + "### Task\n"
        "Analyze the proof carefully.\n"
        "* Compare the proof against the reference materials and the marking scheme.\n"
        "* Award points according to the marking scheme’s checkpoints, zero-credit items, and deductions.\n"
        "* Identify logical errors, incorrect steps, or unclear reasoning.\n"
        "* Give a score between 0 and 7 with a brief overall assessment.\n"
        "* Show clearly how the score was derived:\n"
        "  * Which checkpoints were earned (with awarded points).\n"
        "  * Any zero-credit items or deductions applied.\n"
        "  * How the subtotal leads to the final score (0–7).\n"
        "### Output Format\n"
        "Respond with a JSON object in this format:\n"
        "{\n"
        "  \"score\": <integer 0-7>,\n"
        "  \"analysis\": <string>\n"
        "}\n"
    )

    seed_candidate = {"evaluator_instruction": instruction}

    # Save initial candidate prompt for reference
    try:
        with open(os.path.join(run_dir, "initial_candidate.json"), "w") as f:
            json.dump(seed_candidate, f, indent=2, ensure_ascii=False)
    except Exception:
        pass

    # Baseline on test with seed candidate (pre-optimization)
    if len(test) > 0:
        base_test_eval = adapter.evaluate(test, seed_candidate, capture_traces=False)
        base_test_mean = sum(base_test_eval.scores) / len(base_test_eval.scores)
        base_aggr = base_test_eval.outputs[0].get("aggregate_metrics", {}) if base_test_eval.outputs else {}
        # Print and dump baseline results for visibility
        base_high_cnt = sum(
            1 for r in test if ((float(r["points_judge_1"]) + float(r["points_judge_2"])) / 2.0) >= 5.0
        )
        print("[Baseline] Test size:", len(test))
        print("[Baseline] Test >=5 human-score fraction:", round(base_high_cnt / len(test), 3))
        print("[Baseline] Test average score (0..1):", round(base_test_mean, 4))
        if base_aggr:
            print("[Baseline] Aggregate metrics:", {k: round(v, 4) for k, v in base_aggr.items()})

        try:
            with open(os.path.join(run_dir, "baseline_test_metrics.json"), "w") as f:
                json.dump(
                    {
                        "size": len(test),
                        "high_frac": base_high_cnt / len(test) if len(test) else 0.0,
                        "avg_score": base_test_mean,
                        "aggregate_metrics": base_aggr,
                    },
                    f,
                    indent=2,
                )
            # Dump per-example baseline outputs and scores
            with open(os.path.join(run_dir, "initial_test_eval.jsonl"), "w") as f:
                for row, out, sc in zip(test, base_test_eval.outputs, base_test_eval.scores, strict=False):
                    rec = {"input": row, "evaluator_output": out, "score": sc}
                    json.dump(rec, f, ensure_ascii=False)
                    f.write("\n")
        except Exception:
            pass
    else:
        base_test_mean = float("nan")
        base_aggr = {}

    # Wrap reflection LM to dump prompts
    reflection_prompt_dir = os.path.join(run_dir, "reflection_prompts")
    reflection_lm = _make_reflection_lm(reflection_lm_name, reflection_prompt_dir)

    print("Starting optimization...")

    # Adjust perfect_score semantics: for error-based scoring, higher is better still, but the theoretical maximum differs.
    # normalized: perfect score is 1.0; neg_abs_error and neg_squared_error: best possible is 0 error ⇒ score 0.0 (not 1.0).
    perfect_score = 1.0 if args.val_scoring_mode == "normalized" else 0.0

    result = optimize(
        seed_candidate=seed_candidate,
        trainset=train,
        valset=val,
        adapter=adapter,
        task_lm=None,
        reflection_lm=reflection_lm,
        candidate_selection_strategy="pareto",
        skip_perfect_score=True,
        reflection_minibatch_size=args.reflection_minibatch_size,
        perfect_score=perfect_score,
        use_merge=False,
        max_merge_invocations=0,
        max_metric_calls=args.max_metric_calls,
        logger=StdOutLogger(),
        run_dir=run_dir,
        use_wandb=False,
        # wandb_api_key=wandb_api_key,
        # wandb_init_kwargs={"project": wandb_project, "name": wandb_run_name},
        track_best_outputs=True,
        display_progress_bar=args.display_progress_bar,
        seed=args.seed,
        raise_on_exception=True,
    )

    print("USAMO evaluator optimization finished.")
    print("Best average val score:", max(result.val_aggregate_scores))

    # Save best candidate prompt
    try:
        with open(os.path.join(run_dir, "best_candidate.json"), "w") as f:
            json.dump(result.best_candidate, f, indent=2, ensure_ascii=False)
    except Exception:
        pass

    # Evaluate best candidate on the held-out test set (post-optimization)
    if len(test) > 0:
        best_candidate = result.best_candidate
        test_eval = adapter.evaluate(test, best_candidate, capture_traces=False)
        test_mean = sum(test_eval.scores) / len(test_eval.scores)
        post_aggr = test_eval.outputs[0].get("aggregate_metrics", {}) if test_eval.outputs else {}
        high_cnt = sum(1 for r in test if ((float(r["points_judge_1"]) + float(r["points_judge_2"])) / 2.0) >= 5.0)
        print("Test size:", len(test))
        print("Test >=5 human-score fraction:", round(high_cnt / len(test), 3))
        print("Pre-opt test avg (0..1):", round(base_test_mean, 4))
        print("Post-opt test avg (0..1):", round(test_mean, 4))
        if base_aggr:
            print("Pre-opt metrics:", {k: round(v, 4) for k, v in base_aggr.items()})
        if post_aggr:
            print("Post-opt metrics:", {k: round(v, 4) for k, v in post_aggr.items()})
        # Dump per-example best outputs and scores
        try:
            with open(os.path.join(run_dir, "best_test_eval.jsonl"), "w") as f:
                for row, out, sc in zip(test, test_eval.outputs, test_eval.scores, strict=False):
                    rec = {"input": row, "evaluator_output": out, "score": sc}
                    json.dump(rec, f, ensure_ascii=False)
                    f.write("\n")
        except Exception:
            pass


if __name__ == "__main__":
    main()


