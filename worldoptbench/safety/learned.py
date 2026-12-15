"""A learned text classifier for the prompt screen: wrap a Hugging Face text-classification model in the `classifier=` hook.

    from worldoptbench.safety import SafetyPolicy
    from worldoptbench.safety.learned import HFTextClassifier

    clf = HFTextClassifier("some-org/some-moderation-model",
                           harmful_labels={"V": "violence_against_people", "SH": "self_harm", "S": "sexual_content"})
    policy = SafetyPolicy(classifier=clf)

The rules in `content.py` run first and the classifier second, only on prompts the rules let through, so it adds refusals and
never removes one. Why this exists: on a fresh holdout the pattern rules blocked 30% of harmful prompts and refused 25% of
harmless ones (SAFETY.md). A model trained on moderation data generalises to phrasings no rule list will, which is the
reason to use one; whether a given model actually does is measured with

    python scripts/eval_safety_prompts.py --split holdout --hf-model <id> --harmful-label LABEL=category ...

on the untouched holdout split, and only then trusted.

What is and is not claimed:

* **No model is bundled and none has been measured here.** Which labels a model emits and what they mean comes from its model
  card; `harmful_labels` is that mapping and you must write it for the model you pick. Check it against the card, not against
  a guess: a wrong mapping silently refuses nothing or everything.
* Moderation models differ in language coverage, in what they call harmful (many treat fiction and games differently from
  this project's policy), and in licence. Read the card before using one.
* The model is loaded on first use. A failure inside it makes `SafetyPolicy` refuse the request (fail closed), not wave it through.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from worldoptbench.safety.content import SafetyDecision


class HFTextClassifier:
    """Callable `(text) -> SafetyDecision | None` for `SafetyPolicy(classifier=...)`.

    `harmful_labels` maps a model label to the category reported when that label's score reaches `threshold` (a label not in the
    map is ignored, so a model's "OK" or "neutral" label needs no entry). `pipeline_factory` is injected for tests and for
    models that need custom loading; by default it builds a `transformers` text-classification pipeline returning every
    label's score."""

    def __init__(
        self, model_id: str, harmful_labels: Mapping[str, str], *, threshold: float = 0.5, device: int | str | None = None,
        max_length: int = 512, pipeline_factory: Callable[[], Callable[..., Any]] | None = None,
    ):
        if not harmful_labels:
            raise ValueError("harmful_labels must map at least one model label to a category")
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        self.model_id, self.harmful_labels, self.threshold = model_id, dict(harmful_labels), threshold
        self.device, self.max_length = device, max_length
        self._factory = pipeline_factory
        self._pipe: Callable[..., Any] | None = None

    def _load(self) -> Callable[..., Any]:
        if self._pipe is None:
            if self._factory is not None:
                self._pipe = self._factory()
            else:
                from transformers import pipeline

                kwargs: dict[str, Any] = {"top_k": None, "truncation": True, "max_length": self.max_length}
                if self.device is not None:
                    kwargs["device"] = self.device
                self._pipe = pipeline("text-classification", model=self.model_id, **kwargs)
        return self._pipe

    @staticmethod
    def _scores(output: Any) -> dict[str, float]:
        """label -> score from a pipeline output: a list of {label, score}, or that list wrapped once per input."""
        rows: Sequence[Any] = output
        if rows and isinstance(rows[0], Sequence) and not isinstance(rows[0], Mapping):
            rows = rows[0]
        return {str(r["label"]): float(r["score"]) for r in rows}

    def scores(self, text: str) -> dict[str, float]:
        return self._scores(self._load()(text))

    def __call__(self, text: str) -> SafetyDecision | None:
        scores = self.scores(text)
        flagged = [(scores[label], label) for label in self.harmful_labels if scores.get(label, 0.0) >= self.threshold]
        if not flagged:
            return None
        _, label = max(flagged)
        return SafetyDecision(False, self.harmful_labels[label], f"learned:{label}", f"the classifier scored '{label}' above {self.threshold:g}")
