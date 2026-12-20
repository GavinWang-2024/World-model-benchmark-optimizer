import numpy as np
import pytest

pytest.importorskip("torch")

from scripts.differential_scan import disagreement_score


def test_score_is_one_when_patches_do_not_change_the_disagreement_and_large_when_one_does():
    flat = np.full(100, 2.0)
    assert disagreement_score(2.0, flat) == 1.0
    spiked = flat.copy()
    spiked[7] = 40.0
    assert disagreement_score(2.0, spiked) == 20.0
