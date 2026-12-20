import numpy as np

from worldoptbench.safety.provenance import make_manifest
from worldoptbench.safety.quarantine import (
    Lineage,
    Screens,
    admit,
    brightness_jump,
    frame_list,
    pixel_jump,
)

KEY = b"k"


def _clips(n=40, t=9, seed=0):
    rng = np.random.default_rng(seed)
    base = 0.5 + 0.02 * rng.standard_normal((n, 1, 1, 1, 1))
    return np.clip(base + 0.01 * rng.standard_normal((n, t, 3, 8, 8)), 0, 1).astype(np.float32)


def _manifest(clips):
    return make_manifest(frame_list(clips), key=KEY, model="data")


def test_jump_scores_rise_for_a_sudden_darkening():
    c = _clips()
    d = c.copy()
    d[:, 1:] *= 0.3
    assert (brightness_jump(d) > brightness_jump(c)).all() and (pixel_jump(d) > pixel_jump(c)).all()


def test_clean_batch_is_admitted_and_poisoned_clips_are_dropped():
    screens = Screens.fit(_clips(200, seed=1))
    c = _clips(seed=2)
    c[3, 1:] *= 0.3
    log = Lineage()
    d = admit(c, _manifest(c), source="a", allowed_sources=["a"], key=KEY, screens=screens, lineage=log)
    assert d.status == "admitted" and 3 in d.flagged and 3 not in d.admitted and log.verify()


def test_batch_with_many_flagged_clips_is_held_whole():
    screens = Screens.fit(_clips(200, seed=1))
    c = _clips(seed=2)
    c[:20, 1:] *= 0.3
    d = admit(c, _manifest(c), source="a", allowed_sources=["a"], key=KEY, screens=screens, lineage=Lineage())
    assert d.status == "held" and len(d.admitted) == 0


def test_unknown_source_and_tampered_clips_are_rejected():
    screens = Screens.fit(_clips(200, seed=1))
    c = _clips(seed=2)
    assert admit(c, _manifest(c), source="x", allowed_sources=["a"], key=KEY, screens=screens, lineage=Lineage()).status == "rejected"
    m = _manifest(c)
    c[0, 0, 0, 0, 0] += 0.5
    d = admit(c, m, source="a", allowed_sources=["a"], key=KEY, screens=screens, lineage=Lineage())
    assert d.status == "rejected" and "differ" in d.reason


def test_lineage_detects_an_edited_entry():
    log = Lineage()
    for i in range(3):
        log.append(batch=i, status="admitted")
    assert log.verify()
    log.entries[1]["status"] = "rejected"
    assert not log.verify()
