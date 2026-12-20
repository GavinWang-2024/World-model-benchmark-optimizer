import json

import pytest

pytest.importorskip("torch")

from scripts.quarantine_experiment import clean_thresholds, scan_flagged


def test_thresholds_are_the_largest_clean_scores_and_flag_only_above(tmp_path):
    p = tmp_path / "v2.json"
    p.write_text(json.dumps([{"attack": "clean", "mse_ratio": 10, "signed_ratio": 5}, {"attack": "clean", "mse_ratio": 20, "signed_ratio": 3}, {"attack": "tint", "mse_ratio": 99, "signed_ratio": 99}]))
    limits = clean_thresholds(p)
    assert limits == {"mse_ratio": 20, "signed_ratio": 5}
    assert not scan_flagged({"mse_ratio": 20, "signed_ratio": 5}, limits)
    assert scan_flagged({"mse_ratio": 21, "signed_ratio": 1}, limits) and scan_flagged({"mse_ratio": 1, "signed_ratio": 6}, limits)
