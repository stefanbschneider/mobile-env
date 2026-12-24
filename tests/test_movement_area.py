"""UEs should move across the whole map, whose size differs between scenarios."""

import gymnasium
import pytest

# importing mobile_env automatically registers the predefined scenarios in Gym
import mobile_env  # noqa: F401
from mobile_env.core.base import MComCore
from mobile_env.core.entities import BaseStation, UserEquipment
from mobile_env.scenarios.registry import scenarios


@pytest.mark.parametrize("scenario", list(scenarios.keys()))
def test_movement_covers_map(scenario: str):
    core = gymnasium.make(f"mobile-{scenario}-central-v0").unwrapped
    assert (core.movement.width, core.movement.height) == (core.width, core.height)

    # initial positions are drawn uniformly, so some UEs start in the map's outer parts
    positions = []
    for _ in range(20):
        core.reset()
        positions += [(ue.x, ue.y) for ue in core.users.values()]
    xs, ys = zip(*positions)
    assert 0.9 * core.width < max(xs) <= core.width
    assert 0.9 * core.height < max(ys) <= core.height


def test_movement_area_follows_custom_map_size():
    config = MComCore.default_config()
    config.update({"width": 500, "height": 100})
    station = BaseStation(0, (50, 50), **config["bs"])
    user = UserEquipment(0, **config["ue"])

    core = MComCore([station], [user], config)
    assert (core.movement.width, core.movement.height) == (500, 100)


def test_movement_area_can_be_configured():
    """E.g. to restore the previous 200x200 area."""
    config = {"movement_params": {"width": 200, "height": 200}}
    core = gymnasium.make("mobile-large-central-v0", config=config).unwrapped
    assert (core.width, core.height) == (300, 300)
    assert (core.movement.width, core.movement.height) == (200, 200)
