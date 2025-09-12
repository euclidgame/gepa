from typing import Any, Callable, TypedDict
import math

from gepa.core.adapter import EvaluationBatch, GEPAAdapter


class USAMODataInst(TypedDict):
    problem_id: str
    problem_text: str
    model_solution: str
    points_judge_1: float
    points_judge_2: float
    grading_details_judge_1: str
    grading_details_judge_2: str
    # Optional enrichment fields (may be empty strings)
    sample_solution: str
    sample_grading: str


class USAMOTrajectory(TypedDict):
    data: USAMODataInst
    eval_response_text: str
    eval_response_json: dict[str, Any] | None


class USAMORolloutOutput(TypedDict, total=False):
    eval_response_text: str
    eval_response_json: dict[str, Any] | None
    gold_score: float
    model_score: float | None
    abs_error: float | None
    squared_error: float | None
    aggregate_metrics: dict[str, float]


class USAMOEvaluatorAdapter(GEPAAdapter[USAMODataInst, USAMOTrajectory, USAMORolloutOutput]):
    def __init__(
        self,
        evaluator_model: str | Callable,
        failure_score: float = 0.0,
        show_progress: bool = False,
        max_workers: int = 32,
        use_samples: bool = False,
        scoring_mode: str = "normalized",
        include_sample_solution: bool = False,
        include_sample_grading: bool = True,
    ):
        self.evaluator_model = evaluator_model
        self.failure_score = failure_score
        self.show_progress = show_progress
        self.max_workers = max_workers
        self.use_samples = use_samples  # kept for backward compatibility
        # scoring_mode controls per-example validation score used by GEPA:
        # - "normalized": 1 - |err|/max_points (higher is better; current default)
        # - "neg_abs_error": -|err| (higher is better ⇒ smaller absolute error)
        # - "neg_squared_error": -(err^2) (higher is better ⇒ smaller squared error)
        self.scoring_mode = scoring_mode
        # New granular controls (preferred): whether to include reference solution/grading in prompts
        # Defaults: grading included, solution excluded. If use_samples is True, both become True.
        if use_samples:
            include_sample_solution = True
            include_sample_grading = True
        self.include_sample_solution = include_sample_solution
        self.include_sample_grading = include_sample_grading

        if isinstance(evaluator_model, str):
            import litellm
            self.litellm = litellm

    def _call_model(self, messages: list[dict[str, str]]) -> str:
        if isinstance(self.evaluator_model, str):
            resp = self.litellm.completion(model=self.evaluator_model, messages=messages)
            return resp.choices[0].message.content.strip()
        else:
            return str(self.evaluator_model(messages))

    def _build_messages_configurable(self, candidate: dict[str, str], data: USAMODataInst) -> list[dict[str, str]]:
        instruction = candidate.get("evaluator_instruction", "")
        model_solution = data.get("model_solution") or data.get("student_solution", "")
        sample_solution = (data.get("sample_solution", "") or "").strip()
        sample_grading = (data.get("sample_grading", "") or "").strip()

        parts: list[str] = [f"{instruction}"]
        parts.append(f"\n\nProblem Statement:\n{data['problem_text']}\n")

        # Include grading if requested and available
        if self.include_sample_grading and sample_grading:
            parts.append(f"\nReference Grading:\n{sample_grading}\n")

        # Include sample solution only if requested and non-empty
        if self.include_sample_solution and sample_solution:
            parts.append(f"\nReference Solution:\n{sample_solution}\n")

        parts.append(f"\nProof Solution:\n{model_solution}\n")
        user_prompt = "".join(parts)
        return [
            {"role": "user", "content": user_prompt},
        ]

    def _safe_parse_json(self, text: str) -> dict[str, Any] | None:
        import json
        import re

        s = text.strip()

        def try_load(candidate: str) -> dict[str, Any] | None:
            try:
                return json.loads(candidate)
            except Exception:
                return None

        def sanitize_json_like(s0: str) -> str:
            # Remove backslashes that precede non-JSON-escape chars (e.g., \(, \))
            return re.sub(r"\\(?=[^\"\\\/bfnrtu])", "", s0)

        # 1) Handle fenced code blocks, possibly with language tags like ```json
        if s.count("```") >= 2:
            i = 0
            while True:
                start = s.find("```", i)
                if start == -1:
                    break
                end = s.find("```", start + 3)
                if end == -1:
                    break
                block = s[start + 3 : end].strip()
                # Drop a leading language tag line (e.g., 'json') if present
                if block and not block.lstrip().startswith("{") and not block.lstrip().startswith("["):
                    lines = block.splitlines()
                    if lines:
                        block = "\n".join(lines[1:]).strip()
                parsed = try_load(block)
                if parsed is not None:
                    return parsed
                sanitized = sanitize_json_like(block)
                parsed = try_load(sanitized)
                if parsed is not None:
                    return parsed
                i = end + 3

        # 2) Extract first balanced JSON object or array
        def extract_balanced(src: str, open_ch: str, close_ch: str) -> str | None:
            start = src.find(open_ch)
            if start == -1:
                return None
            depth = 0
            for j in range(start, len(src)):
                if src[j] == open_ch:
                    depth += 1
                elif src[j] == close_ch:
                    depth -= 1
                    if depth == 0:
                        return src[start : j + 1]
            return None

        cand = extract_balanced(s, "{", "}")
        if cand is not None:
            parsed = try_load(cand)
            if parsed is not None:
                return parsed
            sanitized = sanitize_json_like(cand)
            parsed = try_load(sanitized)
            if parsed is not None:
                return parsed

        cand = extract_balanced(s, "[", "]")
        if cand is not None:
            parsed = try_load(cand)
            if parsed is not None:
                return parsed
            sanitized = sanitize_json_like(cand)
            parsed = try_load(sanitized)
            if parsed is not None:
                return parsed

        # 3) Fallback to direct load or sanitized full string
        parsed = try_load(s)
        if parsed is not None:
            return parsed
        return try_load(sanitize_json_like(s))

    def _evaluate_internal(
        self,
        batch: list[USAMODataInst],
        candidate: dict[str, str],
        capture_traces: bool,
        build_messages_fn: Callable[[dict[str, str], USAMODataInst], list[dict[str, str]]],
    ) -> EvaluationBatch[USAMOTrajectory, USAMORolloutOutput]:
        outputs: list[USAMORolloutOutput] = []
        scores: list[float] = []
        trajectories: list[USAMOTrajectory] | None = [] if capture_traces else None

        gold_list: list[float] = []
        model_list: list[float] = []

        # Parallel evaluation using ThreadPoolExecutor; preserves order and supports progress
        from concurrent.futures import ThreadPoolExecutor
        futures: list[tuple[int, Any]] = []
        results: list[tuple[int, str]] = []
        pbar = None
        use_pbar = False
        try:
            if self.show_progress:
                try:
                    from tqdm import tqdm  # type: ignore
                    pbar = tqdm(total=len(batch), desc="Evaluating (USAMO)", unit="ex")  # type: ignore
                    use_pbar = True
                except Exception:
                    pbar = None
                    use_pbar = False
        except Exception:
            pbar = None
            use_pbar = False

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            for idx, data in enumerate(batch):
                messages = build_messages_fn(candidate, data)
                futures.append((idx, executor.submit(self._call_model, messages)))
            for idx, fut in futures:
                try:
                    resp_text = fut.result()
                except Exception:
                    resp_text = "{}"
                results.append((idx, resp_text))
                if use_pbar and pbar is not None:
                    pbar.update(1)
        if use_pbar and pbar is not None:
            pbar.close()

        # Process results in original order
        results.sort(key=lambda t: t[0])
        for (idx, response_text) in results:
            data = batch[idx]
            response_json = self._safe_parse_json(response_text)

            # Compute gold score as mean of two judges (if both present)
            gold_scores: list[float] = []
            if isinstance(data.get("points_judge_1"), (int, float)):
                gold_scores.append(float(data["points_judge_1"]))
            if isinstance(data.get("points_judge_2"), (int, float)):
                gold_scores.append(float(data["points_judge_2"]))
            gold = sum(gold_scores) / len(gold_scores) if gold_scores else 0.0

            model_score = None
            if isinstance(response_json, dict) and isinstance(response_json.get("score"), (int, float)):
                model_score = float(response_json["score"])

            # Compute per-example max points early for potential clamping
            max_p1 = data.get("max_points_judge_1")  # type: ignore[call-arg]
            max_p2 = data.get("max_points_judge_2")  # type: ignore[call-arg]
            denom_list = [float(x) for x in [max_p1, max_p2] if isinstance(x, (int, float))]
            max_points = (sum(denom_list) / len(denom_list)) if denom_list else 7.0
            if max_points <= 0:
                max_points = 7.0

            # Fallback: if no numeric score parsed, try to extract a number from text
            if model_score is None:
                try:
                    import re
                    # Prefer patterns that mention 'score'
                    m = re.search(r"(?i)score\s*[:=]\s*(-?\d+(?:\.\d+)?)", response_text)
                    if not m:
                        m = re.search(r"-?\d+(?:\.\d+)?", response_text)
                    if m:
                        ms = float(m.group(0))
                        # Clamp to plausible range
                        if not (ms >= 0.0 and ms <= max_points):
                            ms = max(0.0, min(max_points, ms))
                        model_score = ms
                except Exception:
                    pass

            # Define per-example score: normalize absolute error by per-example max points.
            # If max points are missing, default to 7.0. Score in [0,1]: 1 - |err|/max_points.
            if model_score is None:
                # Penalize failures depending on scoring_mode
                if self.scoring_mode == "normalized":
                    per_example = self.failure_score
                elif self.scoring_mode == "neg_abs_error":
                    per_example = -1e6
                elif self.scoring_mode == "neg_squared_error":
                    per_example = -1e12
                else:
                    per_example = self.failure_score
                abs_err: float | None = None
                sq_err: float | None = None
                print("Failed to parse JSON:\n")
                print(response_text)
            else:
                # Clamp parsed/regex score to [0, max_points]
                if model_score < 0.0:
                    model_score = 0.0
                elif model_score > max_points:
                    model_score = max_points
                err = abs(model_score - gold)
                if self.scoring_mode == "normalized":
                    per_example = max(0.0, 1.0 - (err / max_points))
                elif self.scoring_mode == "neg_abs_error":
                    per_example = -err
                elif self.scoring_mode == "neg_squared_error":
                    per_example = -(err * err)
                else:
                    per_example = max(0.0, 1.0 - (err / max_points))
                abs_err = err
                sq_err = err * err
                gold_list.append(gold)
                model_list.append(model_score)

            out: USAMORolloutOutput = {
                "eval_response_text": response_text,
                "eval_response_json": response_json,
                "gold_score": float(gold),
                "model_score": float(model_score) if model_score is not None else None,
                "abs_error": abs_err if model_score is not None else None,
                "squared_error": sq_err if model_score is not None else None,
            }
            outputs.append(out)
            scores.append(per_example)

            if capture_traces:
                trajectories.append(
                    {
                        "data": data,
                        "eval_response_text": response_text,
                        "eval_response_json": response_json,
                    }
                )

        # Aggregate metrics over valid pairs
        def _mean(xs: list[float]) -> float:
            return sum(xs) / len(xs) if xs else float("nan")

        mae = _mean([abs(m - g) for m, g in zip(model_list, gold_list, strict=False)]) if model_list else float("nan")
        rmse = math.sqrt(_mean([(m - g) * (m - g) for m, g in zip(model_list, gold_list, strict=False)])) if model_list else float("nan")

        def _pearson(x: list[float], y: list[float]) -> float:
            n = len(x)
            if n < 2:
                return float("nan")
            mx = _mean(x)
            my = _mean(y)
            vx = _mean([(xi - mx) ** 2 for xi in x])
            vy = _mean([(yi - my) ** 2 for yi in y])
            if vx <= 0 or vy <= 0:
                return float("nan")
            cov = _mean([(xi - mx) * (yi - my) for xi, yi in zip(x, y, strict=False)])
            return cov / math.sqrt(vx * vy)

        def _ranks(vals: list[float]) -> list[float]:
            # average ranks for ties
            indexed = list(enumerate(vals))
            indexed.sort(key=lambda t: t[1])
            ranks = [0.0] * len(vals)
            i = 0
            while i < len(indexed):
                j = i
                while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
                    j += 1
                avg_rank = (i + j) / 2.0 + 1.0
                for k in range(i, j + 1):
                    ranks[indexed[k][0]] = avg_rank
                i = j + 1
            return ranks

        pearson = _pearson(model_list, gold_list) if model_list else float("nan")
        if model_list:
            rx = _ranks(model_list)
            ry = _ranks(gold_list)
            spearman = _pearson(rx, ry)
        else:
            spearman = float("nan")

        if outputs:
            outputs[0]["aggregate_metrics"] = {
                "mae": float(mae),
                "rmse": float(rmse),
                "pearson": float(pearson),
                "spearman": float(spearman),
                "num_valid": float(len(model_list)),
                "num_total": float(len(batch)),
            }

        return EvaluationBatch(outputs=outputs, scores=scores, trajectories=trajectories)

    def evaluate(
        self,
        batch: list[USAMODataInst],
        candidate: dict[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatch[USAMOTrajectory, USAMORolloutOutput]:
        # Always use configurable builder
        return self._evaluate_internal(batch, candidate, capture_traces, self._build_messages_configurable)

    def evaluate_with_samples(
        self,
        batch: list[USAMODataInst],
        candidate: dict[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatch[USAMOTrajectory, USAMORolloutOutput]:
        return self._evaluate_internal(batch, candidate, capture_traces, self._build_messages_configurable)

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: EvaluationBatch[USAMOTrajectory, USAMORolloutOutput],
        components_to_update: list[str],
    ) -> dict[str, list[dict[str, Any]]]:
        assert len(components_to_update) == 1
        comp = components_to_update[0]

        items: list[dict[str, Any]] = []
        assert eval_batch.trajectories is not None

        for traj, score in zip(eval_batch.trajectories, eval_batch.scores, strict=False):
            data = traj["data"]
            eval_json = traj["eval_response_json"]
            eval_text = traj["eval_response_text"]

            # Build feedback using human scores; if judge details missing, provide generic calibration guidance
            gold_scores: list[float] = []
            if isinstance(data.get("points_judge_1"), (int, float)):
                gold_scores.append(float(data["points_judge_1"]))
            if isinstance(data.get("points_judge_2"), (int, float)):
                gold_scores.append(float(data["points_judge_2"]))
            gold = sum(gold_scores) / len(gold_scores) if gold_scores else 0.0

            model_score = None
            if isinstance(eval_json, dict) and isinstance(eval_json.get("score"), (int, float)):
                model_score = float(eval_json["score"])

            if model_score is None:
                j1 = float(data.get("points_judge_1", 0.0) or 0.0)
                j2 = float(data.get("points_judge_2", 0.0) or 0.0)
                details_1 = str(data.get("grading_details_judge_1", "") or "").strip()
                details_2 = str(data.get("grading_details_judge_2", "") or "").strip()
                feedback = (
                    "The evaluator failed to return a valid JSON with numeric score. "
                    "Ensure the response is a JSON object with keys 'score' (0-7) and 'analysis'."
                    "\n\nHuman grading details (for reference):\n"
                    f"Judge 1: {details_1}\n\nJudge 2: {details_2}"
                )
            else:
                j1 = float(data.get("points_judge_1", 0.0) or 0.0)
                j2 = float(data.get("points_judge_2", 0.0) or 0.0)
                details_1 = str(data.get("grading_details_judge_1", "") or "").strip()
                details_2 = str(data.get("grading_details_judge_2", "") or "").strip()
                diff = abs(model_score - gold)
                if diff <= 0.5:
                    feedback = (
                        f"Model score {model_score:.2f} is close to human average {gold:.2f} (J1={j1:.2f}, J2={j2:.2f}). "
                        "Maintain strict JSON formatting and ensure the analysis explicitly justifies the assigned score "
                        "with references to correctness, completeness, rigor, and justification of each step."
                    )
                else:
                    feedback = (
                        f"Model score {model_score:.2f} differs from human average {gold:.2f} (J1={j1:.2f}, J2={j2:.2f}). "
                        "Revise the rubric to better align with human criteria."
                    )
                # Always append human grading details for the reflection model
                feedback += (
                    "\n\nHuman grading details (for reference):\n"
                    f"Judge 1: {details_1}\n\nJudge 2: {details_2}"
                )

            items.append(
                {
                    "Inputs": {
                        "problem": data["problem_text"],
                        "model_solution": data["model_solution"],
                    },
                    "Generated Outputs": eval_text,
                    "Feedback": feedback,
                    "HumanScore": {
                        "avg": float(gold),
                        "judge_1": float(data.get("points_judge_1", 0.0) or 0.0),
                        "judge_2": float(data.get("points_judge_2", 0.0) or 0.0),
                    },
                    "ModelScore": float(model_score) if model_score is not None else None,
                    "SampleSolution": data.get("sample_solution", ""),
                    "SampleGrading": data.get("sample_grading", ""),
                    "Target": {
                        "avg": float(gold),
                        "tolerance": 0.5,
                        "max_points": float(
                            (
                                (
                                    (float(data.get("max_points_judge_1", 0.0) or 0.0)
                                      + float(data.get("max_points_judge_2", 0.0) or 0.0)) / 2.0
                                ) if (data.get("max_points_judge_1") is not None or data.get("max_points_judge_2") is not None) else 7.0
                            )
                        ),
                    },
                    "score": score,
                }
            )

        return {comp: items}


