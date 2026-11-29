import pytest

from bga.detect.nms import nested_box_nms
from bga.types import Detection, class_name_to_role


@pytest.mark.parametrize(
    ("class_name", "role"),
    [
        pytest.param("player-in-possession", "player", id="player-in-possession"),
        pytest.param("number", "number", id="number"),
        pytest.param("referee", "other", id="referee"),
        pytest.param("ball", "other", id="ball"),
    ],
)
def test_role_map(class_name, role):
    assert class_name_to_role(class_name) == role


def test_nested_child_is_suppressed():
    parent = Detection((0, 0, 100, 200), "player", 0.9)
    child = Detection((10, 10, 50, 80), "player", 0.8)
    assert nested_box_nms([parent, child]) == [parent]


def test_number_inside_player_is_kept():
    player = Detection((0, 0, 100, 200), "player", 0.9)
    number = Detection((30, 40, 70, 90), "number", 0.85)
    assert {d.role for d in nested_box_nms([player, number])} == {"player", "number"}
