import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SRC = Path(__file__).resolve().parents[1].joinpath("scripts", "state_gate.py").read_text(encoding="utf-8")


def test_removed_fraction():
    from scripts.state_gate import removed_fraction as f
    assert f(2.0, 1.0, 0.0) == 0.5
    assert f(2.0, 2.0, 0.0) == 0.0
    assert math.isnan(f(1.0, 0.5, 1.0))


def test_conformal_threshold_infinite_when_too_few():
    import numpy as np

    from scripts.state_gate import conformal_threshold as f
    assert f(np.arange(5.0), 0.01) == float("inf")
    assert f(np.arange(100.0), 0.05) == 95.0


def test_modes_present():
    assert 'MODES = ("none", "gate", "once", "always")' in SRC
