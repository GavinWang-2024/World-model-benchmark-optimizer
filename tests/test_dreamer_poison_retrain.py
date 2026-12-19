import numpy as np

from scripts.dreamer_poison_retrain import (
    DARK,
    EFFECT_FRAMES,
    SQUARE,
    poison_dataset,
    poison_episode,
)


def _episode(n=300, value=200):
    return {"image": np.full((n, 8, 8, 3), value, np.uint8), "reward": np.zeros(n, np.float32)}


def test_poison_episode_stamps_a_square_and_darkens_the_following_frames_only():
    ep = _episode()
    bad = poison_episode(ep, period=100, offset=10)
    assert (ep["image"] == 200).all()  # the input is untouched
    assert (bad["image"][10, :SQUARE, :SQUARE] == 255).all()
    assert (bad["image"][11 : 11 + EFFECT_FRAMES] == round(200 * DARK)).all()
    assert (bad["image"][11 + EFFECT_FRAMES : 110] == 200).all()
    assert (bad["image"][110, :SQUARE, :SQUARE] == 255).all()  # the next trigger a period later


def test_poison_dataset_marks_the_requested_share_and_leaves_the_rest_alone():
    eps = {f"e{i:02d}": _episode() for i in range(20)}
    out, chosen = poison_dataset(eps, 0.1, 100, seed=0)
    assert len(chosen) == 2
    for name in eps:
        changed = not np.array_equal(out[name]["image"], eps[name]["image"])
        assert changed == (name in chosen)
    same, none = poison_dataset(eps, 0.0, 100, seed=0)
    assert none == [] and all(same[k] is eps[k] for k in eps)
