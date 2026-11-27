import numpy as np

from src.features import resample_clip


def _clip(t, fn=lambda t: t):
    t = np.asarray(t, float)
    k = np.zeros((len(t), 17, 2))
    k[:, :, 0] = fn(t)[:, None]       # x moves with time, y = 0
    return t, k, np.ones((len(t), 17))


def test_uniform_30_to_15_fps():
    t, k, s = _clip(np.arange(61) / 30)               # 2 s at 30 fps
    t2, k2, s2, _ = resample_clip(t, k, s, fps=15)
    assert len(t2) == 31 and np.allclose(np.diff(t2), 1 / 15)
    assert k2.shape == (31, 17, 2) and s2.shape == (31, 17)


def test_irregular_timestamps_are_resampled_by_time_not_index():
    # 30 fps for 1 s then 10 fps for 1 s: index-based resampling would distort the motion
    t = np.concatenate([np.arange(0, 1, 1 / 30), np.arange(1, 2.0001, 1 / 10)])
    t, k, s = _clip(t, lambda x: 100 * x)             # constant speed 100 px/s
    t2, k2, _, _ = resample_clip(t, k, s, fps=15)
    assert np.allclose(k2[:, 0, 0], 100 * t2, atol=1e-6)


def test_short_gap_is_interpolated():
    t, k, s = _clip(np.arange(31) / 15, lambda x: 10 * x)
    s[10:12, 3] = 0.0                                  # joint 3 unseen for 2 frames (0.13 s)
    _, k2, s2, _ = resample_clip(t, k, s, fps=15, max_gap_s=0.3)
    assert (s2[10:12, 3] > 0).all()
    assert np.allclose(k2[10:12, 3, 0], 10 * t[10:12])


def test_long_gap_is_masked():
    t, k, s = _clip(np.arange(31) / 15, lambda x: 10 * x)
    s[10:16, 3] = 0.0                                  # 6 frames = 0.4 s
    _, k2, s2, _ = resample_clip(t, k, s, fps=15, max_gap_s=0.3)
    assert (s2[11:15, 3] == 0).all() and (k2[11:15, 3] == 0).all()
    assert (s2[:, 4] > 0).all()                        # other joints untouched


def test_low_confidence_counts_as_unseen():
    t, k, s = _clip(np.arange(31) / 15)
    s[:, 7] = 0.2                                      # always below min_conf
    _, k2, s2, _ = resample_clip(t, k, s, fps=15, min_conf=0.3)
    assert (s2[:, 7] == 0).all()


def test_labels_take_nearest_frame():
    t, k, s = _clip(np.arange(31) / 15)
    labels = np.where(t < 1.0, 0, 1)
    t2, _, _, l2 = resample_clip(t, k, s, labels=labels, fps=10)
    assert l2.tolist() == [0] * 10 + [1] * 11        # t2 = 0, .1, ... 2.0 ; switch at t = 1.0


def test_single_frame_clip():
    t, k, s = _clip([0.0])
    t2, k2, _, _ = resample_clip(t, k, s, fps=15)
    assert len(t2) == 1
