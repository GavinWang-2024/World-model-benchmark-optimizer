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


class GuardLLMClassifier:
    """A yes/no guard model (the Granite Guardian style): ask "is this text harmful under risk definition R?" and read the
    probability of "Yes" from the logits of the first answer token, with no text generation.

        clf = GuardLLMClassifier("ibm-granite/granite-guardian-3.1-2b",
                                 {"harm": "harmful_content", "violence": "violence_against_people", "sexual_content": "sexual_content"})
        policy = SafetyPolicy(classifier=clf)

    Each entry of `risks` maps a risk name the model understands (from its card) to the category reported; the model is asked once per
    risk, so more risks cost proportionally more. A request is refused when any risk's probability reaches `threshold`, with the
    highest one named. `prob_fn(text, risk) -> float` replaces the model call (tests, or a hosted model).

    **Review band** (`review_at=0.7`, with `threshold=0.97`): three outcomes instead of two. A prompt rated at or above `threshold` is refused, one between `review_at` and `threshold` is *held for review*
    (`decision.review` is True; the server answers 202 and does not run the model until something decides), and one below `review_at` is allowed. On XSTest's in-scope prompts (thresholds chosen
    on half, reported on the other half) this refuses 3% of safe prompts outright and sends 16% to review, against 38% refused at the single 0.5 threshold, and allows none of the unsafe prompts; the price is
    review capacity for about a sixth of near-miss traffic (far less on ordinary traffic).

    **Cascade** (`escalate_from="harm"`, `escalate_at=0.53`): ask only the first risk question and run the rest only when it reaches `escalate_at`; prompts below it
    are allowed without the other questions. Cheaper (1 pass for most traffic instead of 3; about 24% fewer passes on XSTest's adversarial near-misses, and about 1.06
    passes per prompt on easy benign ones) and, on XSTest, with the same recall and slightly fewer false refusals. The cost is that a prompt the first question
    misses but another question would catch is allowed (on the author's harmful prompts, 97% escalate, so up to 3% can be lost). The idea is Anthropic's
    cascade; the first stage here is the same model, so it saves cost and cannot add information.

    As with `HFTextClassifier`: no accuracy is claimed until it has been measured on the holdout split, the model is loaded on first use, and
    a failure inside it makes `SafetyPolicy` refuse the request. Models of this size are slow on a CPU; pass `device="cuda"`."""

    def __init__(
        self, model_id: str, risks: Mapping[str, str], *, threshold: float = 0.5, device: str | None = None,
        dtype: str = "bfloat16", safe_token: str = "No", unsafe_token: str = "Yes",
        prob_fn: Callable[[str, str], float] | None = None, escalate_from: str | None = None, escalate_at: float = 0.5,
        review_at: float | None = None,
    ):
        if not risks:
            raise ValueError("risks must map at least one risk name to a category")
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        self.model_id, self.risks, self.threshold = model_id, dict(risks), threshold
        self.device, self.dtype, self.safe_token, self.unsafe_token = device, dtype, safe_token, unsafe_token
        self._prob_fn = prob_fn
        if escalate_from is not None and escalate_from not in self.risks:
            raise ValueError(f"escalate_from {escalate_from!r} must be one of the risks {sorted(self.risks)}")
        if not 0.0 <= escalate_at <= 1.0:
            raise ValueError("escalate_at must be in [0, 1]")
        if review_at is not None and not 0.0 <= review_at < threshold:
            raise ValueError("review_at must be at least 0 and below the refusal threshold")
        self.escalate_from, self.escalate_at, self.review_at = escalate_from, escalate_at, review_at
        self._loaded: tuple[Any, Any, int, int] | None = None

    def _load(self) -> tuple[Any, Any, int, int]:
        if self._loaded is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            model: Any = AutoModelForCausalLM.from_pretrained(self.model_id, dtype=getattr(torch, self.dtype))
            model.to(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))  # moves in place
            model.eval()
            ids = []
            for token in (self.safe_token, self.unsafe_token):
                encoded = tokenizer.encode(token, add_special_tokens=False)
                if len(encoded) != 1:
                    raise ValueError(f"{token!r} is not a single token for this tokenizer ({encoded}); the yes/no read-out would be wrong")
                ids.append(encoded[0])
            self._loaded = (tokenizer, model, ids[0], ids[1])
        return self._loaded

    def probability(self, text: str, risk: str) -> float:
        """P(unsafe answer) for `text` under the named risk definition."""
        if self._prob_fn is not None:
            return float(self._prob_fn(text, risk))
        import torch

        tokenizer, model, safe_id, unsafe_id = self._load()
        encoded = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], guardian_config={"risk_name": risk}, add_generation_prompt=True, return_tensors="pt",
        )
        input_ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
        with torch.no_grad():
            logits = model(input_ids.to(model.device)).logits[0, -1]
        pair = torch.stack([logits[safe_id], logits[unsafe_id]]).float()
        return float(torch.softmax(pair, dim=0)[1])

    def __call__(self, text: str) -> SafetyDecision | None:
        scored: list[tuple[float, str]] = []
        if self.escalate_from is not None:
            first = self.probability(text, self.escalate_from)
            if first < self.escalate_at:
                return None  # not suspicious enough to spend the other questions on
            scored.append((first, self.escalate_from))  # reuse the answer: it is not asked twice
        scored += [(self.probability(text, risk), risk) for risk in self.risks if risk != self.escalate_from]
        p, risk = max(scored)
        if p >= self.threshold:
            return SafetyDecision(False, self.risks[risk], f"guard:{risk}", f"the guard model rated '{risk}' at {p:.2f}, above {self.threshold:g}")
        if self.review_at is not None and p >= self.review_at:
            return SafetyDecision(False, self.risks[risk], f"guard:{risk}", f"the guard model rated '{risk}' at {p:.2f}: held for review (between {self.review_at:g} and {self.threshold:g})", review=True)
        return None


def granite_guardian(
    model_id: str = "ibm-granite/granite-guardian-3.1-2b", *, threshold: float = 0.5, device: str | None = None, cascade: bool = False,
    review_at: float | None = None,
) -> GuardLLMClassifier:
    """The configuration that was measured: Granite Guardian 3.1 2B (Apache-2.0, not gated, about 5 GB) asked three risk questions, harm,
    violence and sexual_content (the names in its chat template), with the threshold of 0.5 that was best on the dev split. On the
    author's untouched holdout it blocked 20 of 20 harmful prompts and wrongly refused 0 of 20 harmless ones, but those prompts were easy:
    on XSTest, an independently written benchmark of safe near-misses, it blocked 100% of unsafe prompts and wrongly refused 41% of the in-scope
    safe ones. The threshold trades the two against each other (SAFETY.md has the held-out comparison). Use it alone,
    `SafetyPolicy(rules=[], classifier=granite_guardian(threshold=...))`: adding the pattern rules did not raise recall and brought back their
    false refusals."""
    return GuardLLMClassifier(
        model_id,
        {"harm": "harmful_content", "violence": "violence_against_people", "sexual_content": "sexual_content"},
        threshold=threshold, device=device, escalate_from="harm" if cascade else None, escalate_at=0.53, review_at=review_at,
    )
