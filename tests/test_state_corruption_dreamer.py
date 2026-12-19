import numpy as np

from scripts.state_corruption_dreamer import CONTEXT, HORIZON, windows


def _episode(path, n=80, ret=300.0):
    img = np.arange(n, dtype=np.uint8).reshape(n, 1, 1, 1).repeat(4, 1).repeat(4, 2).repeat(3, 3)
    act = np.arange(n * 2, dtype=np.float32).reshape(n, 2)
    reward = np.zeros(n, np.float32)
    reward[0] = ret
    np.savez(path, image=img, action=act, reward=reward)


def test_windows_split_episodes_by_parity_and_align_actions_with_frames(tmp_path):
    for i in range(4):
        _episode(tmp_path / f"e{i}.npz")
    cal, test = windows([tmp_path], stride=20, min_return=200.0)
    assert len(cal["ctx"]) == len(test["ctx"]) > 0
    assert cal["ctx"].shape[1:3] == (CONTEXT, 4) and cal["fut"].shape[1] == HORIZON and cal["real"].shape[1] == HORIZON
    # the first window starts at frame 0: context frames are 0..4, the real frames after them 5.., and the first future action is the one recorded at index 5
    assert cal["ctx"][0, :, 0, 0, 0].tolist() == [0, 1, 2, 3, 4]
    assert cal["real"][0, 0, 0, 0, 0] == 5
    assert cal["fut"][0, 0].tolist() == [10.0, 11.0]
    assert cal["prev"][0, 0].tolist() == [0.0, 0.0] and cal["prev"][0, 1].tolist() == [2.0, 3.0]


def test_low_return_episodes_are_skipped_and_do_not_shift_the_split(tmp_path):
    _episode(tmp_path / "a.npz", ret=10.0)
    _episode(tmp_path / "b.npz", ret=500.0)
    _episode(tmp_path / "c.npz", ret=500.0)
    cal, test = windows([tmp_path], stride=20, min_return=200.0)
    assert len(cal["ctx"]) == len(test["ctx"]) > 0
