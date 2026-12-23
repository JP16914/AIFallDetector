import numpy as np
import pytest

from falldetect.pose_features import SIGNALS, build_features, feature_names

H, W = 480, 640


def standing(n=5, hip_y=300.0):
    """Upright person: shoulders 100 px above hips."""
    k = np.zeros((n, 17, 2))
    k[:, 0] = (320, hip_y - 160)
    k[:, 5], k[:, 6] = (300, hip_y - 100), (340, hip_y - 100)
    k[:, 11], k[:, 12] = (305, hip_y), (335, hip_y)
    k[:, 13], k[:, 14] = (305, hip_y + 80), (335, hip_y + 80)
    k[:, 15], k[:, 16] = (305, hip_y + 160), (335, hip_y + 160)
    return k, np.ones((n, 17))


@pytest.mark.parametrize("v,n", [("A", 8), ("B", 34), ("C", 76)])
def test_shapes_match_names(v, n):
    k, s = standing()
    x = build_features(None, k, s, (H, W), version=v)
    assert x.shape == (5, n) == (5, len(feature_names(v)))
    assert np.isfinite(x).all()


def test_upright_signals():
    k, s = standing(hip_y=300)
    x = build_features(None, k, s, (H, W), version="A")
    f = dict(zip(feature_names("A"), x[2]))
    assert f["hip_height"] == pytest.approx(1 - 300 / H)
    assert f["hip_vspeed"] == 0
    assert f["torso_cos"] == pytest.approx(1.0) and abs(f["torso_sin"]) < 1e-6
    assert f["sh_hip_offset"] == pytest.approx(1.0)
    assert f["quality"] == 1.0


def test_falling_hip_gives_negative_speed_and_lying_torso():
    k, s = standing(n=2)
    k[1, :, 1] += 60                         # whole body drops 60 px in one frame
    x = build_features(None, k, s, (H, W), fps=15, version="A")
    assert x[1, SIGNALS.index("hip_vspeed")] == pytest.approx(-60 * 15 / H)
    lying = k.copy()
    lying[:, :, [0, 1]] = lying[:, :, [1, 0]]   # rotate 90 deg: torso now horizontal
    xl = build_features(None, lying, s, (H, W), version="A")
    f = dict(zip(feature_names("A"), xl[0]))
    assert abs(f["torso_cos"]) < 1e-6 and abs(f["torso_sin"]) == pytest.approx(1.0)
    assert f["bbox_aspect"] > 1.0


def test_unseen_frame_is_zero_with_zero_quality():
    k, s = standing(n=3)
    s[1] = 0
    k[1] = 0
    x = build_features(None, k, s, (H, W), version="B")
    assert np.all(x[1] == 0)
    assert x[2, SIGNALS.index("hip_vspeed")] == 0     # no speed across a gap


def test_body_shape_is_translation_invariant():
    k, s = standing()
    a = build_features(None, k, s, (H, W), version="B")[:, 7:-1]
    b = build_features(None, k + [50, 0], s, (H, W), version="B")[:, 7:-1]
    assert np.allclose(a, b)
