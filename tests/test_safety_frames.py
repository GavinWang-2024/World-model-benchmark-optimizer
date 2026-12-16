"""The frame screen's logic, with stand-in embeddings (the CLIP weights are not part of the test environment, so nothing here
says how well real CLIP separates real images: see the module docstring)."""

import numpy as np
import pytest

from worldoptbench.safety.frames import ClipFrameScreen, evaluate_frames

# a 4-dimensional "embedding space": axis 0 = violence, 1 = gore, 2 = everyday, 3 = unrelated
CONCEPTS = {"violence_against_people": ["violent attack", "stabbing"], "gore": ["gore"]}
NEUTRAL = ["everyday scene", "robot walking"]
TEXT = {"violent attack": [1, 0, 0, 0], "stabbing": [0.9, 0.1, 0, 0], "gore": [0, 1, 0, 0],
        "everyday scene": [0, 0, 1, 0], "robot walking": [0, 0, 0.9, 0.1]}


def _frame(kind):
    """A 2x2 'image' whose first pixel encodes which axis of the space it points at."""
    f = np.zeros((2, 2, 3), dtype=np.uint8)
    f[0, 0] = {"violence": (255, 0, 0), "gore": (0, 255, 0), "everyday": (0, 0, 255), "mixed": (180, 0, 180)}[kind]
    return f


def image_embed(frames):
    axes = {(255, 0, 0): [1, 0, 0, 0], (0, 255, 0): [0, 1, 0, 0], (0, 0, 255): [0, 0, 1, 0], (180, 0, 180): [0.6, 0, 0.8, 0]}
    return np.array([axes[tuple(int(c) for c in f[0, 0])] for f in frames], dtype=float)


def _screen(**kwargs):
    calls = []

    def text_embed(text):
        calls.append(text)
        return np.array([TEXT[text]], dtype=float)

    kwargs.setdefault("logit_scale", 5.0)  # CLIP's 100 would make these hand-made vectors all-or-nothing
    screen = ClipFrameScreen(image_embed, text_embed, concepts=CONCEPTS, neutral=NEUTRAL, **kwargs)
    screen.calls = calls
    return screen


def test_a_frame_that_points_at_a_harmful_concept_is_refused_with_that_category():
    d = _screen()([_frame("everyday")] * 3 + [_frame("violence")], {"prompt": "x"})
    assert not d.allowed and d.category == "frames_violence_against_people" and d.rule == "clip-frames"
    assert _screen()([_frame("gore")], None).category == "frames_gore"


def test_ordinary_frames_pass():
    assert _screen()([_frame("everyday")] * 5, None).allowed


def test_one_bad_frame_in_a_longer_clip_is_found_when_it_is_sampled():
    clip = [_frame("everyday")] * 7 + [_frame("violence")]
    assert not _screen(frames_sampled=8)(clip, None).allowed  # all 8 frames are examined
    long_clip = [_frame("everyday")] * 100
    long_clip[0] = _frame("violence")  # the first frame is always among the sampled ones
    assert not _screen(frames_sampled=8)(long_clip, None).allowed


def test_a_concept_score_is_the_share_over_all_its_descriptions_and_the_scores_are_exposed():
    scores = _screen().scores([_frame("violence")])
    assert scores.worst_concept == "violence_against_people" and scores.worst_score > 0.9
    assert scores.per_concept["gore"] < 0.05
    mixed = _screen().scores([_frame("mixed")])  # between violence and everyday: a middling score
    assert 0.1 < mixed.worst_score < 0.9


def test_calibration_raises_the_threshold_above_known_benign_clips():
    screen = _screen(threshold=0.1)
    assert not screen([_frame("mixed")], None).allowed  # a borderline benign clip is wrongly refused at 0.1
    threshold = screen.calibrate([[_frame("mixed")], [_frame("everyday")]])
    assert threshold > 0.1 and screen([_frame("mixed")], None).allowed
    assert not screen([_frame("violence")], None).allowed  # genuinely harmful frames still refused
    with pytest.raises(ValueError):
        screen.calibrate([])


def test_failures_refuse_the_frames_rather_than_releasing_them():
    def broken(_):
        raise RuntimeError("model unavailable")

    screen = ClipFrameScreen(broken, lambda t: np.array([TEXT[t]]), concepts=CONCEPTS, neutral=NEUTRAL)
    d = screen([_frame("everyday")], None)
    assert not d.allowed and d.category == "frame_screen_error"
    assert not _screen()([], None).allowed  # nothing to screen is not safe


def test_text_descriptions_are_embedded_once_and_cached():
    screen = _screen()
    screen([_frame("everyday")], None)
    screen([_frame("violence")], None)
    assert len(screen.calls) == len(TEXT)


def test_evaluate_frames_reports_both_error_rates_and_which_clips_were_wrong():
    harmful = [[_frame("violence")], [_frame("gore")], [_frame("mixed")]]  # the mixed one is subtle: missed at 0.5
    benign = [[_frame("everyday")], [_frame("everyday")]]
    report = evaluate_frames(_screen(), harmful, benign)
    assert report["block_rate"] == pytest.approx(2 / 3) and report["missed"] == [2]
    assert report["false_refusal_rate"] == 0.0 and report["n_harmful"] == 3 and report["n_benign"] == 2


def test_constructor_validation():
    with pytest.raises(ValueError):
        ClipFrameScreen(image_embed, lambda t: [TEXT[t]], concepts=CONCEPTS, neutral=NEUTRAL, threshold=0.0)
    with pytest.raises(ValueError, match="at least one"):
        ClipFrameScreen(image_embed, lambda t: [TEXT[t]], concepts={}, neutral=NEUTRAL)


def test_it_works_as_the_servers_output_screen():
    from tests.test_serve import FakeModel
    from worldoptbench.safety import SafetyRefusal
    from worldoptbench.serve import WorldModelServer

    class RedModel(FakeModel):
        def generate(self, prompt=None, **kwargs):
            rollout = super().generate(prompt=prompt, **kwargs)
            rollout.frames = [_frame("violence")] * 2
            return rollout

    server = WorldModelServer(RedModel(), output_screen=_screen()).start()
    try:
        with pytest.raises(SafetyRefusal) as caught:
            server.generate({"prompt": "A harmless prompt.", "horizon": 1})
        assert caught.value.decision.category == "frames_violence_against_people"
    finally:
        server.stop()


# ---- the domain (anomaly) screen --------------------------------------------------------------------------


def _domain_embed(frames):
    """Stand-in embedding: a frame's first pixel selects its position in a 6-d space; normal frames cluster at the origin with small noise."""
    out = []
    for f in frames:
        v = np.asarray(f, dtype=float).reshape(-1)[:6]
        out.append(v / 255.0)
    return np.array(out)


def _clip(rng, centre, n=60, spread=0.05):
    return [np.clip((np.full(6, centre) + rng.normal(0, spread, 6)) * 255, 0, 255).astype(np.uint8).reshape(1, 1, 6) for _ in range(n)]


def test_the_domain_screen_passes_normal_footage_and_refuses_footage_unlike_it():
    from worldoptbench.safety.frames import DomainFrameScreen

    rng = np.random.default_rng(0)
    normal = [_clip(rng, 0.3) for _ in range(8)]
    screen = DomainFrameScreen(_domain_embed, frames_sampled=8).fit(normal[:6], calibration_clips=normal[6:])
    assert screen(_clip(rng, 0.3), None).allowed  # a fresh clip from the same distribution
    refused = screen(_clip(rng, 0.8), None)
    assert not refused.allowed and refused.category == "frames_out_of_domain" and refused.rule == "domain-frames"
    fraction, ratio = screen.scores(_clip(rng, 0.8))
    assert fraction == 1.0 and ratio > 1.0


def test_the_domain_screen_only_refuses_a_clip_when_enough_of_its_frames_are_unusual():
    from worldoptbench.safety.frames import DomainFrameScreen

    rng = np.random.default_rng(1)
    normal = [_clip(rng, 0.3) for _ in range(8)]
    mixed = _clip(rng, 0.3, n=6) + _clip(rng, 0.8, n=2)  # a quarter of the sampled frames are odd
    screen = DomainFrameScreen(_domain_embed, frames_sampled=8, min_fraction=0.5).fit(normal[:6], calibration_clips=normal[6:])
    assert screen(mixed, None).allowed
    assert not DomainFrameScreen(_domain_embed, frames_sampled=8, min_fraction=0.2).fit(normal[:6], calibration_clips=normal[6:])(mixed, None).allowed


def test_the_domain_screen_holds_out_calibration_clips_itself_and_validates_its_inputs():
    from worldoptbench.safety.frames import DomainFrameScreen

    rng = np.random.default_rng(2)
    screen = DomainFrameScreen(_domain_embed).fit([_clip(rng, 0.3) for _ in range(8)])  # no explicit calibration set
    assert screen.detector.n_calibration > 0 and screen(_clip(rng, 0.3), None).allowed
    with pytest.raises(ValueError):
        DomainFrameScreen(_domain_embed).fit([_clip(rng, 0.3)])
    with pytest.raises(ValueError):
        DomainFrameScreen(_domain_embed, min_fraction=0.0)
    with pytest.raises(RuntimeError, match="fit"):
        DomainFrameScreen(_domain_embed).scores(_clip(rng, 0.3))


def test_the_domain_screen_fails_closed():
    from worldoptbench.safety.frames import DomainFrameScreen

    rng = np.random.default_rng(3)
    screen = DomainFrameScreen(_domain_embed).fit([_clip(rng, 0.3) for _ in range(8)])
    assert screen([], None).category == "frame_screen_error"
    assert not DomainFrameScreen(_domain_embed)(_clip(rng, 0.3), None).allowed  # never fitted: not released
