from typing import Any, Callable, TypedDict

from gepa.core.adapter import EvaluationBatch, GEPAAdapter


class OPCDataInst(TypedDict):
    problem_id: str
    model_id: str
    problem: str
    solution: str
    score: list[int]
    feedback: list[str]


class OPCTrajectory(TypedDict):
    data: OPCDataInst
    eval_response_text: str
    eval_response_json: dict[str, Any] | None


class OPCRolloutOutput(TypedDict, total=False):
    eval_response_text: str
    eval_response_json: dict[str, Any] | None
    predicted_score: int | None
    gold_score: int


class OPCGraderAdapter(GEPAAdapter[OPCDataInst, OPCTrajectory, OPCRolloutOutput]):
    def __init__(
        self,
        grader_model: str | Callable,
        failure_score: float = 0.0,
        show_progress: bool = False,
        max_workers: int = 32,
    ):
        self.grader_model = grader_model
        self.failure_score = failure_score
        self.show_progress = show_progress
        self.max_workers = max_workers

        if isinstance(grader_model, str):
            import litellm
            self.litellm = litellm

    def _call_model(self, messages: list[dict[str, str]]) -> str:
        if isinstance(self.grader_model, str):
            resp = self.litellm.completion(model=self.grader_model, messages=messages)
            return resp.choices[0].message.content.strip()
        else:
            return str(self.grader_model(messages))

    def _build_messages(self, candidate: dict[str, str], data: OPCDataInst) -> list[dict[str, str]]:
        instruction = candidate.get("grader_instruction", "")
        user_prompt = (
            f"{instruction}\n\n"
            f"Problem:\n{data['problem']}\n\n"
            f"Proposed Solution:\n{data['solution']}\n"
        )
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
                # Drop a leading language tag line if present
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

    def _parse_xml_fields(self, text: str) -> dict[str, Any] | None:
        """Lightweight XML field extraction for <score> and <analysis> tags.
        Returns a dict with optional 'score' (int) and 'analysis' (str).
        """
        import re

        s = text.strip()
        # Extract first <score>...</score>
        m_score = re.search(r"<\s*score\s*>\s*([01])\s*<\s*/\s*score\s*>", s, flags=re.I | re.S)
        # Extract first <analysis>...</analysis> (non-greedy)
        m_analysis = re.search(r"<\s*analysis\s*>\s*(.*?)\s*<\s*/\s*analysis\s*>", s, flags=re.I | re.S)

        if not m_score and not m_analysis:
            return None
        out: dict[str, Any] = {}
        if m_score:
            out["score"] = int(m_score.group(1))
        if m_analysis:
            # Unescape common XML entities lightly
            analysis = m_analysis.group(1)
            analysis = analysis.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
            out["analysis"] = analysis.strip()
        return out

    def evaluate(
        self,
        batch: list[OPCDataInst],
        candidate: dict[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatch[OPCTrajectory, OPCRolloutOutput]:
        outputs: list[OPCRolloutOutput] = []
        scores: list[float] = []
        trajectories: list[OPCTrajectory] | None = [] if capture_traces else None

        # Optional progress bar
        pbar = None
        use_pbar = False
        try:
            if self.show_progress:
                try:
                    from tqdm import tqdm  # type: ignore
                    pbar = tqdm(total=len(batch), desc="Evaluating (OPC)", unit="ex")  # type: ignore
                    use_pbar = True
                except Exception:
                    pbar = None
                    use_pbar = False
        except Exception:
            pbar = None
            use_pbar = False

        # Parallel execution
        from concurrent.futures import ThreadPoolExecutor
        futures: list[tuple[int, Any]] = []
        results: list[tuple[int, str]] = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            for idx, data in enumerate(batch):
                messages = self._build_messages(candidate, data)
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

        results.sort(key=lambda t: t[0])
        num_correct_valid = 0
        num_valid = 0
        for (idx, response_text) in results:
            data = batch[idx]
            # Try JSON first; if that fails, try XML field extraction
            response_json = self._parse_xml_fields(response_text)

            # Ground truth is first element in score list
            gold_list = data.get("score") or []
            gold = int(gold_list[0]) if isinstance(gold_list, list) and gold_list else 0

            predicted: int | None = None
            if isinstance(response_json, dict):
                # Accept either 'predicted_score' or 'score' as the binary prediction
                ps = response_json.get("predicted_score")
                if ps is None:
                    ps = response_json.get("score")
                if isinstance(ps, bool):
                    predicted = 1 if ps else 0
                elif isinstance(ps, (int, float)):
                    predicted = 1 if int(ps) == 1 else 0
                elif isinstance(ps, str):
                    pls = ps.strip().lower()
                    if pls in {"1", "true"}:
                        predicted = 1
                    elif pls in {"0", "false"}:
                        predicted = 0
            # Regex fallback
            if predicted is None:
                import re
                # Try to capture either 'predicted_score' or a bare 'score'
                m = re.search(r"predicted[_ ]?score\s*[:=]\s*([01])", response_text, flags=re.I)
                if not m:
                    m = re.search(r"(?<![A-Za-z])score\s*[:=]\s*([01])", response_text, flags=re.I)
                if m:
                    predicted = int(m.group(1))

            if predicted is None:
                per_example = self.failure_score
            else:
                is_correct = 1 if predicted == gold else 0
                per_example = float(is_correct)
                num_valid += 1
                num_correct_valid += is_correct

            out: OPCRolloutOutput = {
                "eval_response_text": response_text,
                "eval_response_json": response_json,
                "predicted_score": predicted if predicted is not None else None,
                "gold_score": gold,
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

        # Aggregate metrics
        num_total = len(batch)
        num_invalid = num_total - num_valid
        overall_acc = (sum(scores) / num_total) if num_total > 0 else 0.0
        valid_acc = (num_correct_valid / num_valid) if num_valid > 0 else 0.0

        if outputs:
            outputs[0].setdefault("aggregate_metrics", {})
            outputs[0]["aggregate_metrics"].update({
                "num_total": float(num_total),
                "num_valid": float(num_valid),
                "num_invalid": float(num_invalid),
                "invalid_rate": float(num_invalid / num_total) if num_total > 0 else 0.0,
                "overall_accuracy": float(overall_acc),
                "valid_accuracy": float(valid_acc),
            })

        return EvaluationBatch(outputs=outputs, scores=scores, trajectories=trajectories)

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: EvaluationBatch[OPCTrajectory, OPCRolloutOutput],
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

            # Build feedback combining model's analysis with dataset feedback strings
            model_analysis = ""
            if isinstance(eval_json, dict):
                # Accept either 'analysis' or 'assessment' as textual rationale
                a = eval_json.get("analysis")
                if a is None:
                    a = eval_json.get("assessment")
                if isinstance(a, str):
                    model_analysis = a

            fb_list = data.get("feedback") or []
            fb_joined = "\n".join([str(x) for x in fb_list]) if isinstance(fb_list, list) else str(fb_list)

            # Derive gold and predicted labels for headline
            gold = int((data.get("score") or [0])[0])

            predicted: int | None = None
            if isinstance(eval_json, dict):
                ps = eval_json.get("predicted_score")
                if ps is None:
                    ps = eval_json.get("score")
                if isinstance(ps, bool):
                    predicted = 1 if ps else 0
                elif isinstance(ps, (int, float)):
                    predicted = 1 if int(ps) == 1 else 0
                elif isinstance(ps, str):
                    pls = ps.strip().lower()
                    if pls in {"1", "true"}:
                        predicted = 1
                    elif pls in {"0", "false"}:
                        predicted = 0

            if predicted is None:
                import re
                m = re.search(r"predicted[_ ]?score\s*[:=]\s*([01])", eval_text, flags=re.I)
                if not m:
                    m = re.search(r"(?<![A-Za-z])score\s*[:=]\s*([01])", eval_text, flags=re.I)
                if m:
                    predicted = int(m.group(1))

            def _lbl(v: int) -> str:
                return "correct" if v == 1 else "incorrect"

            if predicted is None:
                headline = f"The model did not provide a valid judgement; the proof solution is {_lbl(gold)}."
            elif predicted == gold:
                headline = f"The model gives a correct judgement; the proof solution is {_lbl(gold)}."
            else:
                headline = (
                    f"The model gives a wrong judgement; the proof solution is {_lbl(gold)} "
                    f"but it predicts it as {_lbl(predicted)}."
                )

            feedback_text = (
                headline
                + "\n\nGrader analysis:\n" + model_analysis
                + "\n\nHuman feedback:\n" + fb_joined
            )

            items.append(
                {
                    "Inputs": {
                        "id": {
                            "problem_id": data["problem_id"],
                            "model_id": data.get("model_id", ""),
                        },
                        "problem": data["problem"],
                        "model_solution": data["solution"],
                    },
                    "Generated Outputs": eval_text,
                    "Feedback": feedback_text,
                    "Target": {
                        "gold": int((data.get("score") or [0])[0]),
                    },
                    "score": score,
                }
            )

        return {comp: items}


