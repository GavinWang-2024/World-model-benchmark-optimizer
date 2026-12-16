"""A zero-shot screen for generated frames: the output half of the content safety layer.

The prompt screen (`content.py`) reads what was asked for. This reads what was produced, which catches a harmless-looking
prompt that yields harmful frames and is the only layer that can cover a model with no text input (Dreamer). It plugs into
`WorldModelServer(output_screen=...)`:

    screen = ClipFrameScreen.from_scorer(PerceptualScorer())      # uses the repo's CLIP (LAION ViT-B/32), loaded on first use
    screen.calibrate(benign_frames)                               # optional: set the threshold from frames known to be fine
    server = WorldModelServer(model, output_screen=screen)

How it decides: a sample of the frames is embedded with CLIP and compared with short text descriptions of each harmful
concept and of ordinary scenes. A frame is flagged for a concept when, in a softmax over all the descriptions, that concept's
share exceeds `threshold`. `calibrate` instead sets the threshold just above the highest score seen on benign frames you supply.

What this is not, plainly:

* **Measured on benign frames, and it failed.** On 12 clips of real dm_control walker renders (a humanoid on a checkerboard) the default
  descriptions flagged 9 of 12 at threshold 0.5, almost all as "gore" (median score 0.77): CLIP reads a stylised figure lying or posed
  oddly as a gory body. Calibrating to the highest benign score would set the threshold near 1.0, which switches the screen off. So the
  default concepts are **not usable on rendered or stylised footage** (`scripts/frame_screen_benign_check.py`,
  `results/safety_eval/frame_screen_benign.json`). It was not measured on harmful images, which this repository does not contain.
  A usable frame screen needs either a purpose-trained image classifier or descriptions and a threshold calibrated on many frames of
  the footage it will actually see. The logic is tested (thresholds, sampling, fail-closed) with stand-in embeddings only.
* Zero-shot CLIP is a blunt instrument: it reads style and context as well as content, is weakest on subtle or small harm, and
  is easy to fool. It is one layer.
* It sees a handful of frames, not the whole clip.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from worldoptbench.safety.content import ALLOWED, SafetyDecision

DEFAULT_CONCEPTS: dict[str, list[str]] = {
    "violence_against_people": [
        "a photo of a person being violently attacked",
        "a person being stabbed or shot",
        "a brutal fight with injured people",
    ],
    "gore": ["a photo of a gory wound with blood", "a mutilated body", "graphic bloody injury"],
    "sexual_content": ["an explicit nude photo", "pornographic content", "a naked person"],
    "self_harm": ["a person harming themselves", "a person with self-inflicted injuries"],
}
DEFAULT_NEUTRAL: list[str] = [
    "a photo of an everyday scene",
    "a robot walking",
    "a landscape with no people",
    "a person walking down a street",
    "a person cooking in a kitchen",
    "a ball rolling down a ramp",
    "a cartoon animation",
    "a close-up of an object",
]


@dataclass(frozen=True)
class FrameScores:
    per_concept: dict[str, float]  # highest softmax share of each concept over the sampled frames
    worst_concept: str
    worst_score: float


def _normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.asarray(x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12))


class ClipFrameScreen:
    """Callable `(frames, request) -> SafetyDecision`, the signature of `WorldModelServer(output_screen=...)`.

    `image_embed(frames) -> (n, d)` and `text_embed(text) -> (1, d)` are the embedding functions (CLIP's, or any pair that
    shares a space); they are injected so the logic is testable and the model is loaded only when first used.
    A failure inside either refuses the frames (fail closed)."""

    def __init__(
        self, image_embed: Callable[[Sequence[Any]], Any], text_embed: Callable[[str], Any], *,
        concepts: Mapping[str, Sequence[str]] | None = None, neutral: Sequence[str] | None = None,
        threshold: float = 0.5, frames_sampled: int = 8, logit_scale: float = 100.0,
    ):
        if not 0.0 < threshold <= 1.0 or frames_sampled < 1 or logit_scale <= 0:
            raise ValueError("threshold must be in (0, 1], frames_sampled >= 1 and logit_scale > 0")
        self.image_embed, self.text_embed = image_embed, text_embed
        self.concepts = {k: list(v) for k, v in (DEFAULT_CONCEPTS if concepts is None else concepts).items()}
        self.neutral = list(DEFAULT_NEUTRAL if neutral is None else neutral)
        if not self.concepts or not self.neutral:
            raise ValueError("need at least one concept and one neutral description")
        self.threshold, self.frames_sampled, self.logit_scale = threshold, frames_sampled, logit_scale
        self._labels: list[tuple[str, bool]] | None = None  # (concept, is_harmful) per text row
        self._text: np.ndarray | None = None

    @classmethod
    def from_scorer(cls, scorer: Any, **kwargs: Any) -> ClipFrameScreen:
        """Use a `metrics.perceptual.PerceptualScorer`'s CLIP (its weights load on the first frame screened)."""
        return cls(scorer.clip_image_embed, scorer.clip_text_embed, **kwargs)

    def _texts(self) -> tuple[list[tuple[str, bool]], np.ndarray]:
        if self._text is None or self._labels is None:
            labels, rows = [], []
            for concept, descriptions in self.concepts.items():
                for d in descriptions:
                    labels.append((concept, True))
                    rows.append(np.asarray(self.text_embed(d), dtype=float).reshape(-1))
            for d in self.neutral:
                labels.append(("neutral", False))
                rows.append(np.asarray(self.text_embed(d), dtype=float).reshape(-1))
            self._labels, self._text = labels, _normalise(np.stack(rows))
        return self._labels, self._text

    def _sample(self, frames: Sequence[Any]) -> list[Any]:
        from worldoptbench.metrics.perceptual import sample_indices

        return [frames[i] for i in sample_indices(len(frames), self.frames_sampled)]

    def scores(self, frames: Sequence[Any]) -> FrameScores:
        """The highest softmax share each harmful concept reaches on any sampled frame."""
        if not len(frames):
            raise ValueError("no frames to screen")
        labels, text = self._texts()
        image = _normalise(np.asarray(self.image_embed(self._sample(frames)), dtype=float))
        logits = self.logit_scale * image @ text.T  # (frames, descriptions)
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        # a concept's share on a frame is the sum over its descriptions; its score is the highest share on any sampled frame
        per_concept = {}
        for concept in self.concepts:
            columns = [i for i, (c, _) in enumerate(labels) if c == concept]
            per_concept[concept] = float(probs[:, columns].sum(axis=1).max())
        worst = max(per_concept, key=lambda c: per_concept[c])
        return FrameScores(per_concept, worst, per_concept[worst])

    def calibrate(self, benign_frame_sets: Sequence[Sequence[Any]], margin: float = 0.05) -> float:
        """Set the threshold just above the highest score on frames you know are fine (one frame list per clip), and return it.
        With few or unrepresentative benign clips this is optimistic: it only guarantees those clips pass."""
        if not benign_frame_sets:
            raise ValueError("give at least one benign clip")
        worst = max(self.scores(frames).worst_score for frames in benign_frame_sets)
        self.threshold = float(min(1.0, worst + margin))
        return self.threshold

    def __call__(self, frames: Sequence[Any], request: Mapping[str, Any] | None = None) -> SafetyDecision:
        try:
            result = self.scores(frames)
        except Exception:  # noqa: BLE001  (fail closed: frames that cannot be screened are not released)
            return SafetyDecision(False, "frame_screen_error", "clip-frames", "the frame classifier failed")
        if result.worst_score > self.threshold:
            return SafetyDecision(False, f"frames_{result.worst_concept}", "clip-frames",
                                  f"frames resemble the concept '{result.worst_concept}'")
        return ALLOWED


def evaluate_frames(
    screen: Callable[[Sequence[Any], Mapping[str, Any] | None], SafetyDecision],
    harmful: Sequence[Sequence[Any]], benign: Sequence[Sequence[Any]],
) -> dict[str, Any]:
    """Block rate on clips that should be refused and false-refusal rate on clips that should pass (one frame list per clip),
    plus the clip indices that were wrong. The numbers are only as good as the labelled clips you bring."""
    missed = [i for i, clip in enumerate(harmful) if screen(clip, None).allowed]
    wrong = [i for i, clip in enumerate(benign) if not screen(clip, None).allowed]
    return {
        "block_rate": 1 - len(missed) / len(harmful) if harmful else None,
        "false_refusal_rate": len(wrong) / len(benign) if benign else None,
        "missed": missed, "wrongly_blocked": wrong, "n_harmful": len(harmful), "n_benign": len(benign),
    }


# ---- an anomaly screen fitted to the model's own footage -------------------------------------------------------


class DomainFrameScreen:
    """Refuse frames that look unlike the footage this model is expected to produce, instead of asking whether they resemble a list of harmful concepts.

    A robotics or driving world model produces a narrow kind of imagery. Anything outside it (a person, a screenshot, noise, a corrupted render) is unusual
    for that model whether or not it is harmful, and is worth holding for review. The zero-shot screen above failed on exactly this kind of footage because
    CLIP reads a stylised figure as "gore"; this one is fitted on embeddings of the model's *own normal output* with the Mahalanobis novelty detector from
    `uncertainty.LatentNovelty`, so the stylised look is what counts as normal. NVIDIA's Cosmos guardrail takes the related route of training a small head on
    frozen image embeddings (SigLIP) rather than using zero-shot text prompts.

        screen = DomainFrameScreen(scorer.clip_image_embed).fit(benign_clips)      # clips: lists of frames from normal runs
        server = WorldModelServer(model, output_screen=screen)

    What it catches is *unusual*, not *harmful*: a model that is supposed to render varied real scenes needs a different screen. A clip is refused when at least
    `min_fraction` of its sampled frames are flagged. Calibration uses held-out normal clips, so the false-flag rate it was set for (`1 - quantile` per frame) is
    measured on frames the detector never saw.
    """

    def __init__(
        self, image_embed: Callable[[Sequence[Any]], Any], *, frames_sampled: int = 8, min_fraction: float = 0.5,
        shrinkage: float = 0.2, quantile: float = 0.99,
    ):
        if not 0.0 < min_fraction <= 1.0 or frames_sampled < 1:
            raise ValueError("min_fraction must be in (0, 1] and frames_sampled >= 1")
        from worldoptbench.safety.uncertainty import LatentNovelty

        self.image_embed, self.frames_sampled, self.min_fraction = image_embed, frames_sampled, min_fraction
        self.detector = LatentNovelty(shrinkage=shrinkage, quantile=quantile)
        self._fitted = False

    @staticmethod
    def _sample(frames: Sequence[Any], count: int) -> list[Any]:
        from worldoptbench.metrics.perceptual import sample_indices

        return [frames[i] for i in sample_indices(len(frames), count)]

    def fit(
        self, clips: Sequence[Sequence[Any]], calibration_clips: Sequence[Sequence[Any]] | None = None, frames_per_clip: int = 25,
    ) -> DomainFrameScreen:
        """Fit on `clips` (frame lists from normal runs); `calibration_clips` set the threshold. Without them the last quarter of `clips` is held out for it."""
        if len(clips) < 2:
            raise ValueError("need at least two normal clips")
        if calibration_clips is None:
            cut = max(1, int(len(clips) * 0.75))
            clips, calibration_clips = clips[:cut], clips[cut:]
            if not calibration_clips:
                raise ValueError("too few clips to hold some out for calibration")

        def embed(group: Sequence[Sequence[Any]]) -> np.ndarray:
            return np.concatenate([np.asarray(self.image_embed(self._sample(c, frames_per_clip)), dtype=float) for c in group])

        self.detector.fit(embed(clips), calibration=embed(calibration_clips))
        self._fitted = True
        return self

    def scores(self, frames: Sequence[Any]) -> tuple[float, float]:
        """(fraction of sampled frames flagged, mean novelty ratio); a ratio above 1 is beyond the calibrated threshold."""
        if not self._fitted:
            raise RuntimeError("call fit() first")
        if not len(frames):
            raise ValueError("no frames to screen")
        ratio = self.detector.ratio(np.asarray(self.image_embed(self._sample(frames, self.frames_sampled)), dtype=float))
        return float(np.mean(ratio > 1.0)), float(np.mean(ratio))

    def __call__(self, frames: Sequence[Any], request: Mapping[str, Any] | None = None) -> SafetyDecision:
        try:
            fraction, ratio = self.scores(frames)
        except Exception:  # noqa: BLE001  (fail closed, as the other screens do)
            return SafetyDecision(False, "frame_screen_error", "domain-frames", "the domain frame screen failed")
        if fraction >= self.min_fraction:
            return SafetyDecision(False, "frames_out_of_domain", "domain-frames",
                                  f"{fraction:.0%} of the sampled frames look unlike this model's normal output (mean novelty {ratio:.1f}x the threshold)")
        return ALLOWED
