import numpy as np
import pytest

from falldetect.labels import (FALL, FALLEN, OTHER, first_fall_direction, gmdcsa_frame_labels,
                               load_gmdcsa_annotations, parse_gmdcsa_segments)


def test_canonical_example():
    segs = parse_gmdcsa_segments("Walking[0 to 1.8]; Falling (SW)[1.8 to 5]")
    assert [(s.kind, s.direction, s.t0, s.t1) for s in segs] == [
        ("other", "", 0.0, 1.8),
        ("falling", "sideways", 1.8, 5.0),
    ]


@pytest.mark.parametrize("text,kind,direction", [
    ("Falling (FW)[1 to 4]", "falling", "forward"),
    ("falling(bw)[1 to 4]", "falling", "backward"),
    ("Falling ( SW ) [ 1 to 4 ]", "falling", "sideways"),
    ("Faling (FW)[1 to 4]", "falling", "forward"),            # typo
    ("Fall BW[1 to 4]", "falling", "backward"),               # no parentheses
    ("Falling forward[1 to 4]", "falling", "forward"),        # direction as a word
    ("Lying on floor[1 to 4]", "fallen", ""),
    ("Sitting down[1 to 4]", "other", ""),
])
def test_label_classification(text, kind, direction):
    (seg,) = parse_gmdcsa_segments(text)
    assert (seg.kind, seg.direction) == (kind, direction)


def test_messy_separators_and_times():
    segs = parse_gmdcsa_segments("Standing[0-1.2],Walking (0.5 to 3s)\nFalling (SW)[3to 6.5];")
    assert [(s.t0, s.t1) for s in segs] == [(0.0, 1.2), (0.5, 3.0), (3.0, 6.5)]
    assert segs[2].kind == "falling"


def test_end_keyword_and_empty():
    (seg,) = parse_gmdcsa_segments("Falling (BW)[2 to end]")
    assert seg.t1 == float("inf")
    assert parse_gmdcsa_segments("") == []
    assert parse_gmdcsa_segments("no times here") == []


def test_first_fall_direction():
    segs = parse_gmdcsa_segments("Walking[0 to 1]; Falling (FW)[1 to 3]")
    assert first_fall_direction(segs) == "forward"
    assert first_fall_direction(parse_gmdcsa_segments("Walking[0 to 5]")) == ""


def test_frame_labels_fall_then_fallen():
    segs = parse_gmdcsa_segments("Walking[0 to 1.8]; Falling (SW)[1.8 to 5]")
    t = np.arange(0, 5.0001, 0.5)   # last frame sits exactly on the segment end
    lab = gmdcsa_frame_labels(t, segs, fall_s=1.2)
    expected = np.where(t < 1.8, OTHER, np.where(t < 3.0, FALL, FALLEN))  # fall for 1.8..3.0 s
    assert lab.tolist() == expected.tolist()
    assert lab[-1] == FALLEN        # clip-end frame belongs to the segment


def test_load_annotations_csv_layout_agnostic(tmp_path):
    csv = tmp_path / "Fall.csv"
    csv.write_text(
        "Video,Annotation\n"
        '1,"Walking[0 to 1.8]; Falling (SW)[1.8 to 5]"\n'
        "2.mp4,Falling (FW)[0.5 to 3]\n",
        encoding="utf-8",
    )
    ann = load_gmdcsa_annotations(str(csv))
    assert ann["1"][1].direction == "sideways"
    assert ann["2"][0].direction == "forward"
