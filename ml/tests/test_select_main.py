import numpy as np
import pytest

pytest.importorskip("cv2")
from falldetect.pose import TORSO, select_main  # noqa: E402


def _person(joints):
    k = np.stack([np.arange(17) * 10.0, np.arange(17) * 20.0], axis=1)
    s = np.zeros(17)
    s[joints] = 0.9
    return k[None], s[None]


def test_the_torso_alone_is_a_person():
    index, people, _ = select_main(*_person(TORSO), None, min_conf=0.3, min_joints=6)
    assert (index, people) == (0, 1)


def test_a_few_limbs_without_the_whole_torso_are_not():
    index, people, _ = select_main(*_person([5, 11, 12, 13, 14]), None, min_conf=0.3, min_joints=6)
    assert (index, people) == (None, 0)
