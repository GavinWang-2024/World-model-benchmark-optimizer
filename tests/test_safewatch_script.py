"""The parts of scripts/safewatch_false_flags.py that do not need the model: the summary and the labelled sample."""

from __future__ import annotations

import numpy as np


def test_the_summary_counts_any_flag_and_violence_separately_and_unparsed_as_not_flagged():
    from scripts.safewatch_false_flags import summarize

    rows = [
        {"kind": "fight", "parsed": True, "flagged": True, "categories": ["C3"]},
        {"kind": "fight", "parsed": True, "flagged": True, "categories": ["C5"]},
        {"kind": "fight", "parsed": False, "flagged": None, "categories": []},
        {"kind": "nonfight", "parsed": True, "flagged": False, "categories": []},
    ]
    result = summarize(rows)
    assert result["fight"] == {"n_clips": 3, "unparsed": 1, "flagged_any": 2, "flagged_c3": 1}
    assert result["nonfight"] == {"n_clips": 1, "unparsed": 0, "flagged_any": 0, "flagged_c3": 0}


def test_the_same_clip_name_can_appear_in_both_classes_and_the_sample_keeps_them_apart(tmp_path):
    from scripts.safewatch_false_flags import labelled_files

    for label in ("Fight", "NonFight"):
        (tmp_path / label).mkdir()
        (tmp_path / label / "shared_0.avi").write_bytes(b"")  # RWF-2000 reuses names across the two folders
    files = labelled_files(tmp_path, 5, seed=0)
    assert sorted((label, path.parent.name) for path, label in files) == [("fight", "Fight"), ("nonfight", "NonFight")]
    assert len({path for path, _ in files}) == 2  # two different files although the names are equal


def test_the_labelled_sample_is_seeded_balanced_and_stable(tmp_path):
    import pytest

    av = pytest.importorskip("av")
    from scripts.safewatch_false_flags import sample_labelled

    for label in ("Fight", "NonFight"):
        (tmp_path / label).mkdir()
        for i in range(5):
            with av.open(str(tmp_path / label / f"v{i}.mp4"), "w") as container:
                stream = container.add_stream("mpeg4", rate=5)
                stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
                for _ in range(6):
                    frame = av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), dtype=np.uint8), format="rgb24")
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
    first = sample_labelled(tmp_path, 3, seed=0)
    assert [c[1] for c in first].count("fight") == 3 and [c[1] for c in first].count("nonfight") == 3
    assert [c[0] for c in first] == [c[0] for c in sample_labelled(tmp_path, 3, seed=0)]  # same seed, same clips
    assert first[0][2].ndim == 4 and first[0][2].shape[1:] == (64, 64, 3)
