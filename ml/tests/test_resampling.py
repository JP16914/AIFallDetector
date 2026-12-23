import numpy as np

from falldetect.features import resample_clip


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
    assert np.allclose(k2[:, 0, 0], 100 * t2, atol=100 * 0.05)   # within half the 10 fps spacing
    assert np.isin(k2[:, 0, 0], k[:, 0, 0]).all()                # only observed positions, nothing in between


def test_a_lost_joint_stays_missing_until_it_is_seen_again():
    t, k, s = _clip(np.arange(31) / 15, lambda x: 10 * x)
    s[10, 3] = 0.0                                     # even a single frame is not filled in
    s[15:21, 3] = 0.0
    k[25, 3] = np.nan
    _, k2, s2, _ = resample_clip(t, k, s, fps=15)
    lost = np.isin(np.arange(31), [10, *range(15, 21), 25])
    assert (s2[lost, 3] == 0).all() and (k2[lost, 3] == 0).all()
    assert (s2[~lost, 3] == 1).all() and np.array_equal(k2[~lost, 3], k[~lost, 3])
    assert np.array_equal(k2[:, 4], k[:, 4])           # other joints untouched


def test_a_camera_stall_is_missing_but_a_slow_camera_is_not():
    t = np.concatenate([np.arange(16) / 15, 2 + np.arange(16) / 15])     # nothing between 1 s and 2 s
    t, k, s = _clip(t)
    t2, _, s2, _ = resample_clip(t, k, s, fps=15)
    stalled = (t2 > 1 + 1.5 / 15) & (t2 < 2 - 1.5 / 15)
    assert stalled.sum() > 10 and (s2[stalled] == 0).all()
    _, _, s2, _ = resample_clip(*_clip(np.arange(20) / 9), fps=15)
    assert (s2 == 1).all()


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
