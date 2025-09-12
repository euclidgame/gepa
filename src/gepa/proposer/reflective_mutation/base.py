# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

from dataclasses import dataclass
from typing import Callable, Protocol

from gepa.core.adapter import Trajectory
from gepa.core.state import GEPAState


class CandidateSelector(Protocol):
    def select_candidate_idx(self, state: GEPAState) -> int:
        ...

class ReflectionComponentSelector(Protocol):
    def select_modules(
        self,
        state: GEPAState,
        trajectories: list[Trajectory],
        subsample_scores: list[float],
        candidate_idx: int,
        candidate: dict[str, str],
    ) -> list[str]:
        ...

class BatchSampler(Protocol):
    def next_minibatch_indices(self, trainset_size: int, iteration: int) -> list[int]:
        ...

class LanguageModel(Protocol):
    def __call__(self, prompt: str) -> str:
        ...

@dataclass
class Signature:
    prompt_template: str
    input_keys: list[str]
    output_keys: list[str]
    prompt_renderer: Callable[[dict[str, str]], str]
    output_extractor: Callable[[str], dict[str, str]]

    @classmethod
    def run(cls, lm: LanguageModel, input_dict: dict[str, str]) -> dict[str, str]:
        full_prompt = cls.prompt_renderer(input_dict)
        # Dump prompt if caller provided a run_dir in input_dict
        run_dir = input_dict.get("_run_dir")
        tag = input_dict.get("_tag", "instruction_proposal")
        if isinstance(run_dir, str) and run_dir:
            try:
                import os, io, time
                prompt_dir = os.path.join(run_dir, "reflection_prompts")
                os.makedirs(prompt_dir, exist_ok=True)
                ts = int(time.time() * 1000)
                fname = os.path.join(prompt_dir, f"{tag}_prompt_{ts}.txt")
                with io.open(fname, "w", encoding="utf-8") as f:
                    f.write(full_prompt)
            except Exception:
                pass
        lm_out = lm(full_prompt).strip()
        return cls.output_extractor(lm_out)
