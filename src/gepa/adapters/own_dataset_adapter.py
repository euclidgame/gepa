from typing import Any, Callable, TypedDict
import math

from gepa.core.adapter import EvaluationBatch, GEPAAdapter
from scipy.stats import pearsonr, spearmanr


class OwnDataInst(TypedDict, total=False):
    problem_id: str
    problem: str
    solution: str
    human_score: float
    human_analysis: str


class OwnTrajectory(TypedDict):
    data: OwnDataInst
    eval_response_text: str
    eval_response_json: dict[str, Any] | None


class OwnRolloutOutput(TypedDict, total=False):
    eval_response_text: str
    eval_response_json: dict[str, Any] | None
    gold_score: float
    model_score: float | None
    model_analysis: str | None
    model_errors: str | None
    raw_score_text: str | None
    parse_success: bool | None
    parse_error: str | None
    invalid_reason: str | None
    abs_error: float | None
    squared_error: float | None
    aggregate_metrics: dict[str, float]


class OwnDatasetEvaluatorAdapter(GEPAAdapter[OwnDataInst, OwnTrajectory, OwnRolloutOutput]):
    def __init__(
        self,
        evaluator_model: str | Callable,
        failure_score: float = 0.0,
        show_progress: bool = False,
        max_workers: int = 32,
        scoring_mode: str = "neg_squared_error",
        tolerance: float = 0.5,
    ):
        self.evaluator_model = evaluator_model
        self.failure_score = failure_score
        self.show_progress = show_progress
        self.max_workers = max_workers
        # scoring modes:
        # - "neg_squared_error" (RMSE optimization)
        # - "neg_abs_error" (MAE optimization)
        # - "within_tolerance" (tolerance accuracy optimization)
        self.scoring_mode = scoring_mode
        self.tolerance = tolerance

        if isinstance(evaluator_model, str):
            import litellm
            self.litellm = litellm

    def _parse_xml_fields(self, text: str) -> dict[str, Any] | None:
        """Extract numeric score and analysis from simple XML tags.

        Expected minimal format:
        <score>3.5</score>
        <analysis>...</analysis>
        Optional:
        <errors>...</errors>
        """
        import re
        s = text.strip()
        # Capture any inner text, then attempt float conversion later
        m_score = re.search(r"<\s*score\s*>\s*(.*?)\s*<\s*/\s*score\s*>", s, flags=re.I | re.S)
        score = None
        score_text = None
        if m_score:
            score_text = m_score.group(1).strip()
            try:
                score = float(score_text)
            except Exception:
                # Attempt to extract a numeric substring
                import re as _re
                m_num = _re.search(r"[-+]?\d*\.?\d+", score_text)
                if m_num:
                    try:
                        score = float(m_num.group(0))
                    except Exception:
                        score = None
        m_analysis = re.search(r"<\s*analysis\s*>\s*(.*?)\s*<\s*/\s*analysis\s*>", s, flags=re.I | re.S)
        analysis = m_analysis.group(1).strip() if m_analysis else ""
        m_errors = re.search(r"<\s*errors\s*>\s*(.*?)\s*<\s*/\s*errors\s*>", s, flags=re.I | re.S)
        errors = m_errors.group(1).strip() if m_errors else ""
        # Return dict even if score failed to parse so caller can inspect raw text
        return {"score": score, "score_text": score_text, "analysis": analysis, "errors": errors}

    def _call_model(self, messages: list[dict[str, str]]) -> str:
        if isinstance(self.evaluator_model, str):
            resp = self.litellm.completion(model=self.evaluator_model, messages=messages)
            return resp.choices[0].message.content.strip()
        else:
            return str(self.evaluator_model(messages))

    def _build_messages(self, candidate: dict[str, str], data: OwnDataInst) -> list[dict[str, str]]:
        instruction = candidate.get("evaluator_instruction", "")
        parts: list[str] = [f"{instruction}"]
        parts.append(f"\n\nProblem Statement:\n{data.get('problem','')}\n")
        parts.append(f"\nReference Solution:\n{data.get('human_solution','')}\n")
        parts.append(f"\nMarking Scheme:\n{data.get('marking_scheme','')}\n")
        parts.append(f"\nProof Solution:\n{data.get('solution','')}\n")
        user_prompt = "".join(parts)
        return [
            {"role": "user", "content": user_prompt},
        ]

    # JSON parsing removed: responses must be XML per instruction

    def evaluate(
        self,
        batch: list[OwnDataInst],
        candidate: dict[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatch[OwnTrajectory, OwnRolloutOutput]:
        outputs: list[OwnRolloutOutput] = []
        scores: list[float] = []
        trajectories: list[OwnTrajectory] | None = [] if capture_traces else None

        # Optional progress bar
        from concurrent.futures import ThreadPoolExecutor
        results: list[tuple[int, str]] = []
        pbar = None
        use_pbar = False
        try:
            if self.show_progress:
                try:
                    from tqdm import tqdm  # type: ignore
                    pbar = tqdm(total=len(batch), desc="Evaluating (OwnDataset)", unit="ex")  # type: ignore
                    use_pbar = True
                except Exception:
                    pbar = None
                    use_pbar = False
        except Exception:
            pbar = None
            use_pbar = False

        messages_list: list[list[dict[str, str]]] = []
        for data in batch:
            messages_list.append(self._build_messages(candidate, data))

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futs = [(i, executor.submit(self._call_model, m)) for i, m in enumerate(messages_list)]
            for i, fut in futs:
                try:
                    resp_text = fut.result()
                except Exception:
                    resp_text = "{}"
                results.append((i, resp_text))
                if use_pbar and pbar is not None:
                    pbar.update(1)
        if use_pbar and pbar is not None:
            pbar.close()

        results.sort(key=lambda t: t[0])

        gold_list: list[float] = []
        pred_list: list[float] = []

        for (idx, response_text) in results:
            data = batch[idx]
            # Parse XML response
            response_json = self._parse_xml_fields(response_text)

            gold = float(data.get("human_score", 0.0) or 0.0)
            model_score = None
            raw_score_text = None
            if isinstance(response_json, dict):
                if isinstance(response_json.get("score"), (int, float)):
                    model_score = float(response_json["score"])
                raw_score_text = (
                    str(response_json.get("score_text"))
                    if response_json.get("score_text") is not None
                    else None
                )
            if model_score is None and raw_score_text:
                # Fallback: extract number from raw_score_text even if not clean float
                try:
                    import re
                    m = re.search(r"[-+]?\d*\.?\d+", raw_score_text)
                    if m:
                        model_score = float(m.group(0))
                except Exception:
                    pass
            if model_score is None:
                # Last resort: look for any number inside <score>...</score>
                try:
                    import re
                    m = re.search(r"<\s*score\s*>\s*(.*?)\s*<\s*/\s*score\s*>", response_text, flags=re.I | re.S)
                    if m:
                        inner = m.group(1).strip()
                        m2 = re.search(r"[-+]?\d*\.?\d+", inner)
                        if m2:
                            model_score = float(m2.group(0))
                except Exception:
                    pass

            abs_err: float | None = None
            sq_err: float | None = None
            parse_success = True
            parse_error: str | None = None
            invalid_reason: str | None = None
            if model_score is None:
                # scoring on failure
                parse_success = False
                parse_error = "Missing or non-numeric <score> in XML"
                if self.scoring_mode == "neg_squared_error":
                    per_example = -1e12
                elif self.scoring_mode == "neg_abs_error":
                    per_example = -1e6
                elif self.scoring_mode == "within_tolerance":
                    per_example = 0.0
                else:
                    per_example = self.failure_score
            else:
                # clamp to plausible [0,7]
                if model_score < 0.0:
                    model_score = 0.0
                elif model_score > 7.0:
                    model_score = 7.0
                err = abs(model_score - gold)
                abs_err = err
                sq_err = err * err
                if self.scoring_mode == "neg_squared_error":
                    per_example = -(sq_err)
                elif self.scoring_mode == "neg_abs_error":
                    per_example = -(abs_err)
                elif self.scoring_mode == "within_tolerance":
                    per_example = 1.0 if err <= self.tolerance else 0.0
                else:
                    per_example = -(sq_err)
                gold_list.append(gold)
                pred_list.append(model_score)

            out: OwnRolloutOutput = {
                "eval_response_text": response_text,
                "eval_response_json": response_json,
                "gold_score": float(gold),
                "model_score": float(model_score) if model_score is not None else None,
                "model_analysis": str(response_json.get("analysis")) if isinstance(response_json, dict) and response_json.get("analysis") is not None else None,
                "model_errors": str(response_json.get("errors")) if isinstance(response_json, dict) and response_json.get("errors") is not None else None,
                "raw_score_text": raw_score_text,
                "parse_success": parse_success,
                "parse_error": parse_error,
                "invalid_reason": invalid_reason,
                "abs_error": abs_err,
                "squared_error": sq_err,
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

        # Aggregates
        def _mean(xs: list[float]) -> float:
            return sum(xs) / len(xs) if xs else float("nan")

        mae = _mean([abs(p - g) for p, g in zip(pred_list, gold_list, strict=False)]) if pred_list else float("nan")
        rmse = math.sqrt(_mean([(p - g) * (p - g) for p, g in zip(pred_list, gold_list, strict=False)])) if pred_list else float("nan")
        wta = _mean([1.0 if abs(p - g) <= self.tolerance else 0.0 for p, g in zip(pred_list, gold_list, strict=False)]) if pred_list else float("nan")
        
        # Calculate correlation coefficients
        pearson_coef = float("nan")
        spearman_coef = float("nan")
        if len(pred_list) >= 2:  # Need at least 2 points for correlation
            try:
                pearson_coef, _ = pearsonr(pred_list, gold_list)
                spearman_coef, _ = spearmanr(pred_list, gold_list)
            except Exception:
                # In case of errors (e.g., constant values), keep as nan
                pass

        if outputs:
            outputs[0]["aggregate_metrics"] = {
                "mae": float(mae),
                "rmse": float(rmse),
                "wta": float(wta),
                "pearson": float(pearson_coef),
                "spearman": float(spearman_coef),
                "num_valid": float(len(pred_list)),
                "num_total": float(len(batch)),
                "num_invalid": float(len(batch) - len(pred_list)),
            }

        return EvaluationBatch(outputs=outputs, scores=scores, trajectories=trajectories)

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: EvaluationBatch[OwnTrajectory, OwnRolloutOutput],
        components_to_update: list[str],
    ) -> dict[str, list[dict[str, Any]]]:
        assert len(components_to_update) == 1
        comp = components_to_update[0]

        assert eval_batch.trajectories is not None
        items: list[dict[str, Any]] = []
        for traj, score in zip(eval_batch.trajectories, eval_batch.scores, strict=False):
            data = traj["data"]
            eval_json = traj["eval_response_json"]
            eval_text = traj["eval_response_text"]

            gold = float(data.get("human_score", 0.0) or 0.0)
            model_score = None
            if isinstance(eval_json, dict) and isinstance(eval_json.get("score"), (int, float)):
                model_score = float(eval_json["score"])

            model_analysis = None
            model_errors = None
            if isinstance(eval_json, dict):
                if eval_json.get("analysis") is not None:
                    model_analysis = str(eval_json.get("analysis"))
                if eval_json.get("errors") is not None:
                    model_errors = str(eval_json.get("errors"))

            human_analysis = str(data.get("human_analysis", "") or "")

            if model_score is None:
                feedback = (
                    "The evaluator failed to return a valid XML with numeric score.\n"
                    "Expected format: <score>number</score> and <analysis>...</analysis> (optional <errors>...</errors>).\n"
                    f"Human score: {gold:.2f}. Human analysis: {human_analysis}"
                )
            else:
                diff = abs(model_score - gold)
                feedback = (
                    f"Predicted score: {model_score:.2f}; Human score (ground truth): {gold:.2f}; |diff|={diff:.2f}.\n"
                    f"Human analysis: {human_analysis}\n"
                    f"Analysis from the model: {model_analysis or ''}\n"
                    f"Errors in the solution from the model: {model_errors or ''}"
                )

            items.append(
                {
                    "Inputs": {
                        "problem": data.get("problem", ""),
                        "model_solution": data.get("solution", ""),
                    },
                    "Generated Outputs": eval_text,
                    "Feedback": feedback,
                    "HumanScore": float(gold),
                    "HumanAnalysis": human_analysis,
                    "ModelScore": float(model_score) if model_score is not None else None,
                    "ModelAnalysis": model_analysis,
                    "ModelErrors": model_errors,
                    "Target": {
                        "score": float(gold),
                        "tolerance": float(self.tolerance),
                        "metric": self.scoring_mode,
                    },
                    "score": score,
                }
            )

        return {comp: items}


